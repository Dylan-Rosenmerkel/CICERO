"""Alpha analyses of DAMIC 2015 (JINST 10 P08014, sec. 3) for any binning.

  select      alphas: E > 1 MeV and saturated (>= 11 pixels at the plateau) or compact (physical extent <= 80 px)
  classify    plasma (bulk / back surface; round, sigma_x/sigma_y ~ 1) vs bloomed (front surface; vertical,
              sigma_x/sigma_y < 0.5). Needs unbinned rows (npbin <= 2); otherwise 'unknown'.
  energies    measured energies are lower bounds when the CCD saturates (plateau found): spectroscopy is then not
              possible and only counting limits are given (flag 'saturated').
  analyses    U238 : plasma alphas in 4.5-5.0 MeV (234U, 230Th, 226Ra; 3 alphas per 238U decay in equilibrium)
              Th232: clusters > 16 MeV (224Ra-220Rn-216Po pile-up, 18.8 MeV, ~1 min)
              Po210 bulk: plasma alphas in 5.1-5.5 MeV;  surface 210Po rate per face (bloomed = front,
              plasma below 5.1 MeV = back; all alphas when faces cannot be told apart)
              alpha-alpha sequences at the same place (e.g. 228Th -> 224Ra/220Rn/216Po -> 212Po): pairs within
              tmax days and dmax pixels, background by randomisation (search.background)
Efficiencies come from injection (inject.inject_series with alpha isotopes) into the same data set.
"""
import numpy as np
import pandas as pd

from . import search as SR
from .chains import Chain

NBQ = 86400e-9
ALPHA_E = {"U238": 4.198, "U234": 4.775, "Th230": 4.687, "Ra226": 4.784, "Rn222": 5.490, "Po218": 6.002,
           "Po214": 7.687, "Po210": 5.304, "Th228": 5.423, "RaRnPo": 18.76, "Po212": 8.785, "Bi212a": 6.051}


def sigma_xy(store, i):
    py, px, pe = store.pixels(i)
    g = pe >= 1.0*3.74e-3                            # drop the ~empty halo ring
    if g.any():
        py, px, pe = py[g], px[g], pe[g]
    if len(pe) == 0 or pe.sum() <= 0:
        return np.nan, np.nan
    w = pe/pe.sum(); mx = np.sum(w*px); my = np.sum(w*py)
    return float(np.sqrt(np.sum(w*(px-mx)**2))), float(np.sqrt(np.sum(w*(py-my)**2)))


def table(store):
    """One row per alpha candidate: E, saturated flag, sigma_x/sigma_y, class, CCD, time, position."""
    idx = np.where(store.cl.E.values > 1000)[0]
    if not len(idx):
        return pd.DataFrame(columns=["i", "ccd", "t", "E", "x", "y", "saturated", "sx", "sy", "cls"])
    P = SR.prepare(store, idx); m = SR.alpha_mask(P)
    rows = []
    for i in P.index[m]:
        sx, sy = sigma_xy(store, i); npb = int(P.npbin.at[i])
        sat = P.nsat.at[i] >= 11
        if npb > 2 or sat:
            c = "unknown"
        else:
            c = "bloomed" if (sy > 0 and sx/sy < 0.5) else "plasma"
        rows.append(dict(i=i, ccd=P.ccd.at[i], t=P.t.at[i], E=P.E.at[i], x=P.x.at[i], y=P.y.at[i], saturated=bool(sat),
                         npbin=npb, sx=sx, sy=sy, cls=c))
    return pd.DataFrame(rows)


def counts(at):
    """Counts in the DAMIC 2015 windows (energies in keV)."""
    pl = at.cls == "plasma"; unsat = ~at.saturated
    return dict(n_alpha=len(at), n_saturated=int(at.saturated.sum()),
                n_plasma=int(pl.sum()), n_bloomed=int((at.cls == "bloomed").sum()), n_unknown=int((at.cls == "unknown").sum()),
                n_U238_window=int((pl & unsat & (at.E > 4500) & (at.E < 5000)).sum()),
                n_Po210_bulk_window=int((pl & unsat & (at.E > 5100) & (at.E < 5500)).sum()),
                n_Th232_pileup=int(((at.E > 16000)).sum()),
                n_back_lowE=int((pl & unsat & (at.E < 5100)).sum()))


def alpha_alpha_chain(tmax_d=20.0, dmax=3.0):
    return Chain("alpha_alpha", "alpha", "alpha", 3.66, E1=(1000, 1e5), E2=(1000, 1e5), tmax_d=tmax_d,
                 first_kind="alpha", second_kind="alpha", dmax=dmax, overlap=False, wmax=1e9,
                 notes="alpha -> alpha at the same place (e.g. 228Th -> 224Ra pile-up -> 212Po)")


def sequences(store, R=200, seed=1, tmax_d=20.0):
    """alpha-alpha same-place pairs and their chance expectation."""
    ch = alpha_alpha_chain(tmax_d)
    idx = np.where(store.cl.E.values > 1000)[0]
    if len(idx) < 2:
        sequences.pooled = pd.DataFrame(columns=["E1", "E2"]); sequences.R = R
        return dict(n=0, B=0.0), pd.DataFrame()
    P = SR.prepare(store, idx); A = P.index[SR.alpha_mask(P)].values
    # alpha 'end points' are their box: use the alpha-footprint distance for both
    fwd = SR.apply_cuts(SR.find_pairs(P, A, A, ch), ch)
    bkg = SR.background(P, A, A, ch, R=R, seed=seed)
    sequences.pooled = bkg["pooled"]; sequences.R = R
    return dict(n=len(fwd), B=bkg["B"], B_sd=bkg["B_sd"]), fwd


TH_STEPS = [("Th228", None), ("RaRnPo", 3.66), ("Po212", 0.4417)]
# 238U below 226Ra: 226Ra alpha -> (3.82 d) 222Rn alpha -> (3.1 min) 218Po alpha (mostly piled up with 222Rn in one image)
# -> 214Pb (26.8 min) -> 214Bi (19.9 min) -> 214Po alpha (164 us): the two beta delays as one exponential with the same
# mean (half-life 46.7 min). The 214Pb/214Bi betas are not simulated (a few hundred keV on an MeV alpha cluster).
U_STEPS = [("Ra226", None), ("Rn222", 3.8235), ("Po218", 0.002151), ("Po214", 0.03243)]
AA_CHAINS = {"th232": TH_STEPS, "u238": U_STEPS}


def aa_class(E1, E2, spectro):
    """class of a same-place alpha pair from its two cluster energies (keV): 232Th if it holds the 18.8 MeV
    224Ra-220Rn-216Po pile-up or the 8.78 MeV 212Po, else 238U (4.78 226Ra, 5.49 / 11.5 MeV 222Rn(+218Po), 7.69 MeV 214Po).
    Saturated readout: no energies -> one class 'any'."""
    E1 = np.asarray(E1, float); E2 = np.asarray(E2, float)
    if not spectro:
        return np.full(len(E1), "any", dtype=object)
    mx = np.maximum(E1, E2); th = (mx > 15000) | ((E1 > 8400) & (E1 < 9200)) | ((E2 > 8400) & (E2 < 9200))
    return np.where(th, "th232", "u238").astype(object)


def aa_eff(store, lib, rng, steps, spectro, n_inject=600, plateau=None, tmax_d=20.0):
    """True same-place alpha pairs found per injected series, by pair class; and the variance factor E[k^2]/E[k] of
    the pairs per series (pair counts are clustered)."""
    from .inject import inject_series, recovered
    inj, tr = inject_series(store, steps, n_inject, lib, rng, mode="bulk", live_only=True, plateau=plateau)
    _, pairs = sequences(inj, R=1, seed=1, tmax_d=tmax_d)
    cls = ["any"] if not spectro else ["th232", "u238"]
    if not len(pairs):
        return {c: 0.0 for c in cls}, 1.0
    hit = np.zeros(len(pairs), bool)
    for k2 in range(1, len(steps)):
        h, _ = recovered(pairs, tr, k_first=0, k_second=k2, any_earlier=True); hit |= h.values
    pc = aa_class(pairs.E1.values, pairs.E2.values, spectro)
    ser = tr[tr.row >= 0].drop_duplicates("row").set_index("row").series
    k = pd.Series(pairs.ib.values[hit]).map(ser).value_counts() if hit.any() else pd.Series(dtype=float)
    vf = float((k**2).sum()/k.sum()) if len(k) else 1.0
    return {c: float((hit & (pc == c)).sum())/n_inject for c in cls}, vf


def aa_rates(n, B, eps, kexp, vf):
    """n, B: {class: observed, chance}; eps: {chain: {class: pairs per decay}}; kexp: kg-days. Poisson likelihood in
    the chain rates; per chain: best fit and 95 % profile interval (other chain profiled), widened by sqrt(vf).
    Also each chain 'alone' (the other set to 0): with saturated readout the chains cannot be separated, and these
    are the limits."""
    from scipy.optimize import minimize_scalar
    cls = list(n); ch = list(eps)
    def nll(A):
        tot = 0.0
        for c in cls:
            m = B[c]+kexp*sum(eps[x][c]*a for x, a in zip(ch, A)); m = max(m, 1e-12)
            tot += m-n[c]*np.log(m)
        return tot
    out = {}
    for i, x in enumerate(ch):
        kx = kexp*sum(eps[x].values())
        if kx <= 0:
            continue
        top = (sum(n.values())+10*np.sqrt(sum(n.values())+1)+10)/kx; grid = np.linspace(0, top, 401)
        def prof(a, alone):
            if alone or len(ch) == 1 or len(cls) == 1:
                A = [0.0]*len(ch); A[i] = a; return nll(A)
            j = 1-i
            kj = kexp*sum(eps[ch[j]].values()); tj = (sum(n.values())+10*np.sqrt(sum(n.values())+1)+10)/max(kj, 1e-12)
            def f(b):
                A = [0.0, 0.0]; A[i] = a; A[j] = b; return nll(A)
            return minimize_scalar(f, bounds=(0, tj), method="bounded").fun
        for alone in (False, True):
            if not alone and len(cls) == 1:
                continue                                   # not separable: only the 'alone' reading exists
            L = np.array([prof(a, alone) for a in grid]); ib = int(np.argmin(L)); d = 2*(L-L[ib]); a0 = grid[ib]
            lo = float(grid[:ib+1][d[:ib+1] <= 3.84].min()); hi = float(grid[ib:][d[ib:] <= 3.84].max())
            sv = np.sqrt(vf.get(x, 1.0)); lo, hi = max(a0-(a0-lo)*sv, 0.0), a0+(hi-a0)*sv
            ul = float(grid[ib:][d[ib:] <= 2.71].max()); ul = a0+(ul-a0)*sv
            out[x+("_alone" if alone else "")] = dict(rate=float(a0), rate_ci95=[lo, hi], rate_ul95=ul, eps=eps[x], unit="per kg-day")
    return out


def alpha_alpha_eff(store, lib, rng, n_inject=600, plateau=None, tmax_d=20.0):
    """Same-place alpha pairs found per injected 228Th series (true pairs only: steps 0-1, 0-2, 1-2)."""
    from .inject import inject_series, recovered
    inj, tr = inject_series(store, TH_STEPS, n_inject, lib, rng, mode="bulk", live_only=True, plateau=plateau)
    _, pairs = sequences(inj, R=1, seed=1, tmax_d=tmax_d)
    if not len(pairs):
        return 0.0
    h1, _ = recovered(pairs, tr, k_first=0, k_second=1)
    h2, _ = recovered(pairs, tr, k_first=0, k_second=2, any_earlier=True)
    hit = h1.values | h2.values
    # pairs per found series (1-3): pair counts are not Poisson; variance factor E[k^2]/E[k] widens the interval
    ser = tr[tr.row >= 0].drop_duplicates("row").set_index("row").series
    k = pd.Series(pairs.ib.values[hit]).map(ser).value_counts() if hit.any() else pd.Series(dtype=float)
    alpha_alpha_eff.var_factor = float((k**2).sum()/k.sum()) if len(k) else 1.0
    return float(hit.sum())/n_inject


def run_alpha(store, lib, n_inject=600, R=100, seed=1, plateau=None, truth=None, log=print):
    """Alpha analyses with efficiencies from injection into this data set. Returns a summary dict."""
    from .inject import inject_series
    from .pipeline import fc_interval
    rng = np.random.default_rng([int(seed), 0xa1f]); geo = lib.geo   # salted: never the stream of a simulation seeded with `seed`
    if plateau is None:
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    live = float(((store.images.re-store.images.rs)/86400).sum())
    at = table(store); c = counts(at)
    saturated = bool(plateau)
    unbinned = bool((store.images.npbin <= 2).all())
    spectro = unbinned and not saturated
    out = dict(live_ccd_days=live, saturated=saturated, unbinned_rows=unbinned, spectroscopy=spectro, counts=c)
    def eff(steps, mode, test):
        inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau)
        ati = table(inj); rows = set(tr[(tr.step == len(steps)-1) & (tr.row >= 0)].row)
        sel = ati[ati.i.isin(rows)]
        return float(test(sel).sum())/n_inject
    def eff_step(steps, mode, k, test):                  # clusters of step k of a series passing test, per series
        inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau)
        ati = table(inj); rows = set(tr[(tr.step == k) & (tr.row >= 0)].row)
        return float(test(ati[ati.i.isin(rows)]).sum())/n_inject
    w = {}
    if spectro:
        # 238U window 4.5-5.0 MeV (234U, 230Th, 226Ra). Background: back-surface 210Po alphas that lose energy in the
        # dead layer look like bulk plasma alphas in the window. The front face is measured by its bloomed alphas; the
        # back face is assumed to carry the same 210Po activity (50 % systematic on that assumption).
        eps_front_bloom = eff([("Po210", None)], "front", lambda a: a.cls == "bloomed")
        eps_back_leak = eff([("Po210", None)], "back", lambda a: (a.cls == "plasma") & (a.E > 4500) & (a.E < 5000))
        n_face = c["n_bloomed"]/eps_front_bloom if eps_front_bloom > 0 else 0.0
        leak = n_face*eps_back_leak; leak_err = np.hypot(np.sqrt(max(c["n_bloomed"], 1))/max(eps_front_bloom, 1e-9)*eps_back_leak, 0.5*leak)
        w["U238"] = dict(n=c["n_U238_window"], b=leak, b_err=leak_err, eps=eff([("U234", None)], "bulk",
                         lambda a: (a.cls == "plasma") & (a.E > 4500) & (a.E < 5000)), mult=3, unit="per kg-day",
                         note=f"background from back-surface 210Po: {leak:.1f} +- {leak_err:.1f} (front face {c['n_bloomed']} bloomed alphas)")
    w["Th232_pileup"] = dict(n=c["n_Th232_pileup"], b=0.0, eps=eff([("RaRnPo", None)], "bulk", lambda a: a.E > 16000), mult=1,
                             unit="per kg-day", valid=not saturated)
    if spectro:
        # 5.1-5.5 MeV holds 210Po (5.30), 222Rn (5.49, 238U chain) and 228Th (5.42, 232Th chain): the window total is an
        # upper limit on bulk 210Po (DAMIC 2015); the net bulk 210Po subtracts the U and Th contributions measured above
        win = lambda a: (a.cls == "plasma") & (a.E > 5100) & (a.E < 5500)
        w["Po210_bulk"] = dict(n=c["n_Po210_bulk_window"], b=0.0, eps=eff([("Po210", None)], "bulk", win), mult=1, unit="per kg-day",
                               note="window total (210Po + 222Rn + 228Th): upper limit on bulk 210Po")
        w["_eps_rn"] = eff_step(U_STEPS, "bulk", 1, win)   # 222Rn mostly piles up with 218Po (11.5 MeV)
        w["_eps_th228"] = eff([("Th228", None)], "bulk", win)
    w["Po210_surface_all"] = dict(n=c["n_alpha"], b=0.0, eps=eff([("Po210", None)], "surface", lambda a: a.E > 1000), mult=1,
                                  unit="nBq/cm^2 per face")
    eps_rn = w.pop("_eps_rn", None); eps_th = w.pop("_eps_th228", None)
    for k, v in w.items():
        lo, hi = fc_interval(v["n"], v.get("b", 0.0), smax=max(3*v["n"]+20, 30))
        if v.get("b_err"):                                        # widen for the background uncertainty
            lo = max(lo-1.96*v["b_err"], 0.0); hi = hi+1.96*v["b_err"]
        kk = v["eps"]*v["mult"]*live*(geo.mass_kg if v["unit"] == "per kg-day" else 2*geo.area_cm2*NBQ)
        v["kk"] = kk
        v.update(rate=max(v["n"]-v.get("b", 0.0), 0.0)/kk if kk else np.nan, rate_ci95=[lo/kk, hi/kk] if kk else None)
    if spectro and eps_rn is not None:
        kU = w["U238"]["kk"]/3; kT = w["Th232_pileup"]["kk"]                  # expected counts per (1 /kg-day) of 238U, 232Th
        bU = w["U238"]["rate"]*kU/w["U238"]["eps"]*eps_rn if w["U238"]["eps"] else 0.0
        bT = (w["Th232_pileup"]["rate"]*kT/w["Th232_pileup"]["eps"]*eps_th) if w["Th232_pileup"]["eps"] else 0.0
        eU = (w["U238"]["rate_ci95"][1]-w["U238"]["rate_ci95"][0])/3.92*kU/w["U238"]["eps"]*eps_rn if w["U238"]["eps"] else 0.0
        eT = (w["Th232_pileup"]["rate_ci95"][1]-w["Th232_pileup"]["rate_ci95"][0])/3.92*kT/w["Th232_pileup"]["eps"]*eps_th if w["Th232_pileup"]["eps"] else 0.0
        v = dict(n=w["Po210_bulk"]["n"], b=bU+bT, b_err=float(np.hypot(eU, eT)), eps=w["Po210_bulk"]["eps"], mult=1, unit="per kg-day",
                 note=f"window minus 222Rn ({bU:.1f}) and 228Th ({bT:.1f}) expected from the measured 238U and 232Th rates")
        lo, hi = fc_interval(v["n"], v["b"], smax=max(3*v["n"]+20, 30)); lo = max(lo-1.96*v["b_err"], 0.0); hi = hi+1.96*v["b_err"]
        kk = v["eps"]*live*geo.mass_kg; v.update(kk=kk, rate=max(v["n"]-v["b"], 0.0)/kk if kk else np.nan, rate_ci95=[lo/kk, hi/kk] if kk else None)
        w["Po210_bulk_net"] = v
    for k, v in w.items():
        ci = v["rate_ci95"]
        log(f"[alpha] {k}: n = {v['n']}, b = {v.get('b', 0):.1f}, eps = {v['eps']:.3f} -> " +
            (f"{v['rate']:.3g} {v['unit']} (95% {ci[0]:.3g}-{ci[1]:.3g})" if ci else "no efficiency (not measurable here)") +
            ("" if v.get("valid", True) else "  [not valid: saturated readout]"))
    out["windows"] = w
    seq, pairs = sequences(store, R=R, seed=seed)
    pooled_data, R_data = getattr(sequences, "pooled", pd.DataFrame()), getattr(sequences, "R", R)   # before injections overwrite it
    if len(pairs):
        seq["n_unique_second"] = int(pairs.ib.nunique())
    # 232Th and 238U from alpha -> alpha at the same place (bulk):
    #   232Th: 228Th -> (3.66 d) 224Ra+220Rn+216Po pile-up -> (10.6 h) 212Po
    #   238U : 226Ra -> (3.82 d) 222Rn(+218Po) -> (~47 min) 214Po
    # Efficiency = true same-place pairs found per injected series, per pair class, by injection into this data set.
    # Unsaturated readout: pairs classed by energy and both rates fitted; saturated: one class, each chain 'alone'.
    sat_any = saturated
    try:
        eps = {}; vf = {}
        for x, st_ in AA_CHAINS.items():
            eps[x], vf[x] = aa_eff(store, lib, rng, st_, not sat_any, n_inject, plateau)
        pooled = pooled_data; Rr = R_data
        pc = aa_class(pairs.E1.values, pairs.E2.values, not sat_any) if len(pairs) else np.array([], dtype=object)
        bc = aa_class(pooled.E1.values, pooled.E2.values, not sat_any) if len(pooled) else np.array([], dtype=object)
        cls = list(next(iter(eps.values())))
        n_c = {c: int((pc == c).sum()) for c in cls}; B_c = {c: float((bc == c).sum())/max(Rr, 1) for c in cls}
        kexp = live*geo.mass_kg
        rr = aa_rates(n_c, B_c, eps, kexp, vf)
        seq.update(classes=cls, n_by_class=n_c, B_by_class=B_c, eps_by_chain=eps, pairs_var_factor=vf, separable=not sat_any,
                   rates=rr)
        # backward-compatible 232Th fields: separated value if possible, else 'alone' (assumes no 238U pairs)
        th = rr.get("th232") or rr.get("th232_alone")
        if th:
            seq.update(eps_th232=sum(eps["th232"].values()), th232_rate=th["rate"], th232_rate_ci95=th["rate_ci95"],
                       th232_unit="per kg-day", th232_assumes_no_u238=sat_any)
        u = rr.get("u238") or rr.get("u238_alone")
        if u:
            seq.update(eps_u238=sum(eps["u238"].values()), u238_rate=u["rate"], u238_rate_ci95=u["rate_ci95"],
                       u238_assumes_no_th232=sat_any)
        for k, v in rr.items():
            log(f"[alpha] alpha-alpha {k}: {v['rate']:.3g} /kg-day (95% {v['rate_ci95'][0]:.3g}-{v['rate_ci95'][1]:.3g})")
    except Exception as ex:                                     # pragma: no cover
        log(f"[alpha] alpha-alpha rates failed: {ex}")
    out["alpha_alpha"] = seq; log(f"[alpha] alpha-alpha same-place pairs: n = {seq['n']}, chance B = {seq.get('B', 0):.2f}")
    if truth is not None and "kind" in truth:
        th = truth[(truth.kind == "th232") & (truth.row >= 0)]
        out["truth"] = dict(alpha_clusters=int(truth[(truth.row >= 0) & truth.iso.isin(list(ALPHA_E))].shape[0]),
                            th_series_with_2plus_alphas=int((th.groupby("series").size() >= 2).sum()))
    return out
