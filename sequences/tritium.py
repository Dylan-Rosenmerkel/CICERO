"""Tritium (3H, allowed beta, Q = 18.591 keV, T1/2 12.32 y) in the low-energy cluster spectrum of a Store.

Not a pair search: a binned Poisson likelihood fit of the 1.5-25 keV cluster spectrum (all good images, live time
from every image including those without clusters) with
    a + b (E - 10)            flat Compton + slope (slope free unless flat=True)
  + Gaussian lines             near 5.8 and 7.8 keV (free mean and amplitude, sigma 0.15 keV)
  + N_T x tritium shape        allowed beta with the 3He Fermi function, Gaussian resolution 0.1 keV.
Efficiency: point-like deposits of 1.5-18 keV hold 400-4800 e-, far above any pixel threshold used (1.5-27 e-):
taken as 1 above 1.5 keV. Profile-likelihood 95 % upper limit (one-sided, 2 dlnL = 2.71).

inject_test: known numbers of tritium decays added to the data's own spectrum and fitted again -> bias and coverage
of the fit on the real background shape.

Validation (2026-12-04, ~/data/Si32_search/tritium/closure): 200 toy spectra per case built from the LBC 100x1
background fit plus simulated 32Si+32P and 210Pb-series spectra. Linear background: median bias < 5 /kg-day, 95 %
coverage 0.96-0.99, median UL 80 /kg-day at LBC exposure. flat=True on a sloped background: +25 /kg-day, coverage
0.64, false 3 sigma in ~half the cases -> use the linear background. Surface 210Pb at 56-125 nBq/cm^2 biases the
linear fit by +4-12 /kg-day -> known backgrounds (run(..., known=...)): the 32Si+32P, surface and bulk 210Pb-series
spectra from our simulation (templates(), per readout mode, cached) enter the fit with their sizes constrained by the
pair-search rates (Gaussian, >= 0).
"""
import os, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

Q = 18.591; ME = 510.999; LO, HI, W = 1.5, 25.0, 0.25; RES = 0.1


def _beta(T):
    Wt = T/ME+1; p = np.sqrt(Wt**2-1); eta = 2*Wt/(137.036*p); F = 2*np.pi*eta/(1-np.exp(-2*np.pi*eta))
    return np.where(T < Q, p*Wt*(Q-T)**2*F, 0)


_TT = np.linspace(0.001, Q, 20000); _PT = _beta(_TT); _PT /= np.trapezoid(_PT, _TT)
EDGES = np.arange(LO, HI+1e-9, W); X = 0.5*(EDGES[1:]+EDGES[:-1])


def _shape():
    """expected fraction of all tritium decays per fit bin (resolution folded)"""
    cdf = np.cumsum(_PT)*(_TT[1]-_TT[0])
    sm = np.array([np.sum(np.diff(np.r_[0, cdf]) * (norm.cdf(b, _TT, RES)-norm.cdf(a, _TT, RES))) for a, b in zip(EDGES[:-1], EDGES[1:])])
    return sm


SHAPE = _shape(); F_WINDOW = float(SHAPE.sum())


def sample(n, rng):
    """n tritium decay energies (keV) with the resolution"""
    cdf = np.cumsum(_PT); cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, _TT)+rng.normal(0, RES, n)


def _gauss(mu, s=0.15):
    return norm.cdf(EDGES[1:], mu, s)-norm.cdf(EDGES[:-1], mu, s)


def fit(E, flat=False, nt_max=None, known=None):
    """E: cluster energies (keV). known: list of (counts per bin per unit, expected units, sd) -- background spectra whose
    size (units, e.g. parent decays) is constrained by an external measurement. Returns best N_T (decays, all
    energies), 95 % UL, 2 dlnL at 0, background fit."""
    n, _ = np.histogram(E, EDGES)
    K = [(np.asarray(t, float), float(m), max(float(sd), 1e-6*max(float(m), 1.0))) for t, m, sd in (known or [])]
    def mu(p, NT):
        a, b, A1, m1, A2, m2 = p[:6]
        m = a*W+b*W*(X-10)+A1*_gauss(m1)+A2*_gauss(m2)+NT*SHAPE
        for (t, _, _), th in zip(K, p[6:]):
            m = m+th*t
        return np.clip(m, 1e-9, None)
    def nll(p, NT):
        m = mu(p, NT); return np.sum(m-n*np.log(m))+sum(0.5*((th-mk)/sk)**2 for (_, mk, sk), th in zip(K, p[6:]))
    p0 = [max(n.mean()/W, 1e-3), 0.0, 10, 5.8, 10, 7.8]+[max(mk, 0.0) for _, mk, _ in K]
    bnds = [(0, None), (0.0, 0.0) if flat else (None, None), (0, None), (5.3, 6.3), (0, None), (7.3, 8.3)]+[(0, None)]*len(K)
    state = {"p": list(p0)}
    def prof(NT):                                   # warm start from the previous grid point
        r = minimize(nll, state["p"], args=(NT,), bounds=bnds, method="L-BFGS-B"); state["p"] = list(r.x); return r.fun, r.x
    nt_max = nt_max or max(400.0, 1.5*n.sum())
    NTs = np.linspace(0, nt_max, 161); L = np.array([prof(t)[0] for t in NTs])
    ib = int(np.argmin(L)); d = 2*(L-L[ib])
    ul = float(NTs[ib:][np.argmax(d[ib:] > 2.71)]) if (d[ib:] > 2.71).any() else np.inf
    lo = float(NTs[:ib+1][d[:ib+1] <= 3.84].min()); hi = float(NTs[ib:][d[ib:] <= 3.84].max())
    return dict(N_T=float(NTs[ib]), ul95=ul, ci95=(lo, hi), d0=float(d[0]), n_window=int(n.sum()), bkg=prof(NTs[ib])[1].tolist(),
                grid=NTs, nll=L)


def energies(store):
    """{readout mode: (cluster energies keV, live CCD-days)}; every image counts toward the live time"""
    im = store.images.set_index("iid"); mode = im.npbin.astype(int).astype(str)+"x"+im.nsbin.astype(int).astype(str)
    cm = store.cl.iid.map(mode).values; out = {}
    for m in sorted(mode.unique()):
        g = store.images[mode.loc[store.images.iid].values == m]
        out[m] = (store.cl.E.values[cm == m].astype(float), float(((g.re-g.rs)/86400).sum()))
    return out


def combine(fits, lives, mass_kg):
    """shared activity A [decays/kg-day] over readout modes, each with its own background: sum of profile curves"""
    amax = max(f["grid"][-1]/(lv*mass_kg) for f, lv in zip(fits, lives))
    A = np.linspace(0, amax, 40001); tot = np.zeros_like(A)
    for f, lv in zip(fits, lives):
        nt = A*lv*mass_kg; tot += np.interp(nt, f["grid"], f["nll"], right=np.inf)
    ok = np.isfinite(tot); A, tot = A[ok], tot[ok]
    ib = int(np.argmin(tot)); d = 2*(tot-tot[ib])
    ul = float(A[ib:][np.argmax(d[ib:] > 2.71)]) if (d[ib:] > 2.71).any() else np.inf
    return dict(activity=float(A[ib]), activity_ul95=ul, d0=float(d[0]),
                activity_ci95=(float(A[:ib+1][d[:ib+1] <= 3.84].min()), float(A[ib:][d[ib:] <= 3.84].max())))


TPL_CACHE = os.path.expanduser("~/.cache/cicero_sequences")


def templates(npbin=1, nsbin=1, plateau_keV=None, lib=None, thr_e=1.5, seed=11, log=print):
    """Cluster-energy spectra in the fit window per parent decay for 32Si+32P (bulk), the 210Pb series on the surfaces
    (per decay on one face, both faces simulated) and in the bulk, from our simulation in this readout mode. Cached."""
    from . import simulate as SIM
    lib = lib or SIM.build_library(log=lambda *a: None)
    tag = f"tritium_tpl_{lib.geo.tag()}_{npbin}x{nsbin}_p{plateau_keV or 0:g}_t{thr_e:g}_s{seed}_e{LO:g}-{HI:g}-{W:g}.json"
    path = os.path.join(TPL_CACHE, tag)
    if os.path.exists(path):
        return json.load(open(path))
    out = {}
    cfg = dict(n_ccd=8, days=365, npbin=npbin, nsbin=nsbin, plateau_keV=plateau_keV, thr_e=thr_e, bkg_rate=0.0, lib=lib,
               log=lambda *a: None)
    for name, kw in [("si32", dict(si32=3000.0, pb210_surface=0.0)), ("pb210_surface", dict(si32=0.0, pb210_surface=3000.0)),
                     ("pb210_bulk", dict(si32=0.0, pb210_surface=0.0, pb210_bulk=3000.0))]:
        st, tr = SIM.simulate_dataset(seed=seed, **cfg, **kw)
        first = tr[(tr.step == 0) & tr.live.astype(bool)]
        h, _ = np.histogram(st.cl.E.values, EDGES)
        out[name] = dict(per_decay=(h/max(len(first), 1)).tolist(), n_parent=int(len(first)), n_window=int(h.sum()))
        log(f"[tritium] template {name} {npbin}x{nsbin}: {len(first)} decays, {h.sum()} clusters in {LO}-{HI} keV")
    os.makedirs(TPL_CACHE, exist_ok=True); json.dump(out, open(path, "w"))
    return out


def _known_for_mode(known, tpl, live, geo):
    """known: {chain: (rate, sd)} in the pair-search units -> fit() list. Exposure in parent decays."""
    from .pipeline import NBQ
    expo = {"si32": live*geo.mass_kg, "pb210_bulk": live*geo.mass_kg, "pb210_surface": live*2*geo.area_cm2*NBQ}
    return [(tpl[k]["per_decay"], r*expo[k], sd*expo[k]) for k, (r, sd) in known.items() if k in tpl and sd is not None]


def known_from_results(res):
    """pair-search summaries -> {chain: (rate, sd)}; sd from the 95 % interval (limits: rate at its best fit, often 0)."""
    out = {}
    for k, ch in (("si32", "si32_comb"), ("si32", "si32"), ("pb210_surface", "pb210_surface"), ("pb210_bulk", "pb210")):
        s = res.get(ch)
        if k in out or not isinstance(s, dict) or s.get("rate") is None or not s.get("rate_ci95"):
            continue
        lo, hi = s["rate_ci95"]; out[k] = (float(s["rate"]), max((hi-lo)/3.92, 1e-6))
    return out


def run(store, mass_kg=3.34e-3, flat=False, extra=None, known=None, lib=None, log=print):
    """extra: {mode: array of energies} added to the data (injection tests). known: {chain: (rate, sd)} from the pair
    search (si32 /kg-day, pb210_surface nBq/cm^2 per face, pb210_bulk /kg-day): their spectra enter the fit."""
    per = {}; fits = []; lives = []
    if known:
        from . import simulate as SIM
        lib = lib or SIM.build_library(log=lambda *a: None)
        mass_kg = lib.geo.mass_kg
    for m, (E, live) in energies(store).items():
        if extra and m in extra:
            E = np.r_[E, extra[m]]
        kn = None
        if known:
            npb, nsb = (int(v) for v in m.split("x"))
            g = store.images[(store.images.npbin.astype(int) == npb) & (store.images.nsbin.astype(int) == nsb)]
            plat = None
            try:
                from . import search as SR
                pl = [v for c, v in SR.plateau_per_ccd(store).items() if v and c in set(g.ccd)]
                plat = float(10*round(np.median(pl)/10)) if pl else None      # 10 keV steps: one cached template per mode
            except Exception:
                plat = None
            kn = _known_for_mode(known, templates(npb, nsb, plat, lib, log=log), live, lib.geo)
        f = fit(E, flat=flat, known=kn); fits.append(f); lives.append(live)
        per[m] = dict(live_ccd_days=live, n_window=f["n_window"], N_T=f["N_T"], ul95=f["ul95"], d0=f["d0"],
                      activity_ul95=f["ul95"]/(live*mass_kg))
    c = combine(fits, lives, mass_kg)
    out = dict(per_mode=per, f_window=F_WINDOW, unit="decays per kg-day", background="flat" if flat else "linear",
               known={k: list(v) for k, v in (known or {}).items()}, **c)
    log(f"[tritium] modes {list(per)}: activity {c['activity']:.3g} (95% {c['activity_ci95'][0]:.3g}-{c['activity_ci95'][1]:.3g}), "
        f"UL {c['activity_ul95']:.3g} /kg-day, 2dlnL(0) = {c['d0']:.2f}")
    return out


def inject_test(store, a_list=(0, 100, 200, 400, 800), K=20, seed=1, mass_kg=3.34e-3, flat=False, log=print):
    """Tritium decays at known activities a [decays/kg-day] added to every readout mode's spectrum (Poisson numbers
    from its live time) and fitted: recovered activity - activity of the data alone vs injected."""
    rng = np.random.default_rng([int(seed), 0x3]); en = energies(store)
    base = run(store, mass_kg, flat, log=lambda *a: None)["activity"]
    rows = []
    for a in a_list:
        for k in range(K):
            extra = {}; tot = 0.0
            for m, (E, live) in en.items():
                n = rng.poisson(a*live*mass_kg) if a else 0; extra[m] = sample(n, rng); tot += n
            r = run(store, mass_kg, flat, extra=extra, log=lambda *a: None)
            real = tot/(sum(lv for _, lv in en.values())*mass_kg)
            rows.append(dict(a_injected=a, realized=real, fitted=r["activity"], fitted_minus_base=r["activity"]-base,
                             ci95=r["activity_ci95"], ul95=r["activity_ul95"],
                             covered=bool(r["activity_ci95"][0] <= real+base <= r["activity_ci95"][1])))
        rr = [x for x in rows if x["a_injected"] == a]
        log(f"[tritium inject] {a} /kg-day: fitted - base {np.mean([x['fitted_minus_base'] for x in rr]):.1f} "
            f"(realized {np.mean([x['realized'] for x in rr]):.1f}), coverage {np.mean([x['covered'] for x in rr]):.2f}")
    return rows, base
