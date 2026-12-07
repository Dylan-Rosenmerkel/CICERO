"""One chain end to end on a Store: candidates, background, injection efficiency + signal templates, fit, rate."""
import json
import os
import numpy as np
import pandas as pd

from . import search as SR
from .inject import inject_series, recovered

NBQ = 86400e-9
STEPS = {"si32": ([("Si32", None), ("P32", 14.268)], "bulk"), "si32_late": ([("Si32", None), ("P32", 14.268)], "bulk"), "si32_lowdepth": ([("Si32", None), ("P32", 14.268)], "bulk"), "si32_wide": ([("Si32", None), ("P32", 14.268)], "bulk"),
         "pb210": ([("Pb210", None), ("Bi210", 5.012)], "bulk"),
         "pb210_surface": ([("Pb210", None), ("Bi210", 5.012)], "surface"),
         "bipo210": ([("Pb210", None), ("Bi210", 5.012), ("Po210", 138.376)], "surface")}
UNIQ_PT = os.environ.get("SEQUENCES_UNIQ_PT", "1") == "1"   # per-alpha counting: chance probability of the tagged alphas (see run_chain)
FIXED_SHAPE = os.environ.get("SEQUENCES_FIXED_SHAPE", "signal")   # shape of a subtracted (fixed) component: "signal" = this chain's signal shape (default: per-CCD templates from ~30 injected pairs are smoothed unequally, and an own-shape fixed component took ~3% of the 210Pb pairs, surface-210Pb closure 0.969 -> 1.011), "own" = its own injection
PAIR = {"bipo210": dict(k_first=0, k_second=2, any_earlier=True)}          # which truth steps make a found pair


TRUTH = {"si32": (["si32"], 0), "si32_late": (["si32"], 0), "si32_lowdepth": (["si32"], 0), "si32_wide": (["si32"], 0), "pb210": (["pb210_bulk"], 0), "pb210_surface": (["pb210_surface"], 0),
         "bipo210": (["pb210_bulk", "pb210_surface"], 0)}


def fc_interval(n, b, cl=0.95, smax=None, ds=0.02):
    from scipy.stats import poisson
    smax = smax or max(3*n+20, 30); ss = np.arange(0, smax, ds); acc = []
    for s in ss:
        ns = np.arange(0, int(s+b+20*np.sqrt(s+b+1))+20)
        p = poisson.pmf(ns, s+b); r = p/poisson.pmf(ns, np.maximum(ns-b, 0)+b)
        o = np.argsort(-r); c = np.cumsum(p[o]); acc.append(n in set(ns[o[:np.searchsorted(c, cl)+1]]))
    acc = np.array(acc); return (float(ss[acc].min()), float(ss[acc].max())) if acc.any() else (0.0, 0.0)


def quality(store, block_days=7.0, max_med_clusters=50, min_frac=0.3, log=print):
    """Drop CCD-weeks that are noisy (median clusters per image > max_med_clusters) or dead (rate of > 10 keV clusters
    below min_frac of the median over all CCD-weeks). Returns a new Store and the dropped blocks."""
    from .store import Store
    im = store.images.copy(); im["blk"] = ((im.rs-im.rs.min())/86400//block_days).astype(int)
    n = store.cl.groupby("iid").size().reindex(im.iid, fill_value=0).values; im["n"] = n
    hi = store.cl[store.cl.E > 10].groupby("iid").size().reindex(im.iid, fill_value=0).values; im["hi"] = hi
    im["live"] = (im.re-im.rs)/86400
    g = im.groupby(["ccd", "blk"]).agg(med=("n", "median"), hi=("hi", "sum"), live=("live", "sum"))
    rate = g.hi/g.live; ref = rate[g.med <= max_med_clusters].median()
    bad = g[(g.med > max_med_clusters) | (rate < min_frac*ref)].index
    keep = ~im.set_index(["ccd", "blk"]).index.isin(bad)
    iids = set(im.iid[keep])
    log(f"  quality: dropped {len(bad)} of {len(g)} CCD-weeks ({(~keep).sum()} images): {sorted(set(b[0] for b in bad))}")
    cl = store.cl[store.cl.iid.isin(iids)]
    pix = [store.pixels(i) for i in np.where(store.cl.iid.isin(iids).values)[0]]
    return Store.from_frames(store.images[store.images.iid.isin(iids)].reset_index(drop=True),
                             cl.drop(columns=["poff", "plen"]).reset_index(drop=True), pix, store.meta), list(bad)


def candidates_pool(store, chain):
    cl = store.cl
    lo = min(chain.E1[0], chain.E2[0]); hi = max(chain.E1[1], chain.E2[1])
    return np.where((cl.E.values > lo) & (cl.E.values < hi))[0]


def eff_correction(path, chain_name):
    """Raw-level efficiency correction eps_raw / eps_model for a chain (rawpairs.py compare output, or a JSON
    {chain: factor}); 1.0 when not given. Measured by injecting pairs into a sample of the data set's own images and
    reconstructing them with CICERO (the catalogue-level shortcut misses CICERO's track splitting / merging)."""
    if not path:
        return 1.0, None
    import pandas as pd
    if path.endswith(".json"):
        d = json.load(open(path)); f = d.get(chain_name); return (float(f), None) if f else (1.0, None)
    d = pd.read_csv(path); g = d[d.chain == chain_name]
    if not len(g):
        return 1.0, None
    r, m = g[g.kind == "raw"].iloc[0], g[g.kind == "model"].iloc[0]
    if not m.eps_pair:
        return 1.0, None
    f = r.eps_pair/m.eps_pair; err = f*np.sqrt((1-r.eps_pair)/max(r.found, 1)+(1-m.eps_pair)/max(m.found, 1))
    return float(f), float(err)


def run_chain(store, chain, lib, R=100, n_inject=1500, mode=None, seed=1, plateau=None, out=None, log=print, truth=None,
              eff_corr=None, subtract=None, alt=None):
    """Returns (summary dict, candidate DataFrame). truth: optional simulation truth to score the result.
    subtract: {other_chain: (rate, rate_err)} measured rates of chains whose correlated pairs also pass this chain's cuts
    (e.g. 32Si inside the 210Pb selection): their expected number and shape (by injection at that rate) enter the fit
    as a fixed component; the rate error is propagated into the intervals.
    alt: other decay hypotheses (STEPS names, e.g. ["pb210"] for the surface 210Pb chain) whose pairs pass the same
    cuts: the same excess S is also converted to their rate ("as_if": what the rate would be if all of S were that
    process), with their own efficiency in these cuts measured by injection."""
    steps, mode0 = STEPS[chain.name]; mode = mode or mode0
    if plateau is None:                                  # saturation levels seen in the data, used by the injection
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    rng = np.random.default_rng([int(seed), 0x91be])   # salted: never the stream of a simulation seeded with `seed`
    live = float(((store.images.re-store.images.rs)/86400).sum())
    log(f"[{chain.name}] {len(store.cl)} clusters, {store.images.ccd.nunique()} CCDs, {live:.1f} CCD-days live")
    P = SR.prepare(store, candidates_pool(store, chain))
    A, B = SR.select(P, chain)
    fwd = SR.apply_cuts(SR.find_pairs(P, A, B, chain), chain)
    rev = SR.apply_cuts(SR.find_pairs(P, A, B, chain, sign=-1), chain)
    bkg = SR.background(P, A, B, chain, R=R, seed=seed)
    log(f"[{chain.name}] first {len(A)}, second {len(B)} clusters; candidates {len(fwd)}, time-reversed {len(rev)}, "
        f"randomised B = {bkg['B']:.2f} +- {bkg['B_sd']:.2f}")
    # efficiency + signal templates by injection into this data set
    inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau)
    Pi = SR.prepare(inj, candidates_pool(inj, chain)); Ai, Bi = SR.select(Pi, chain)
    # unique_second chains: the efficiency is measured BEFORE the one-candidate-per-alpha step (a true pair whose alpha
    # also has a closer chance beta is still a found decay); the dedupe loss in the data is undone by the 1/(1-p) factor
    uniq = getattr(chain, "unique_second", False)
    ci = SR.apply_cuts(SR.find_pairs(Pi, Ai, Bi, chain), chain, unique=not uniq)
    hit, n_rec = recovered(ci, tr, **PAIR.get(chain.name, {}))
    if uniq and len(ci):                                            # count each injected alpha once
        keep = ci[hit.values].sort_values(["d", "dt"], kind="stable").drop_duplicates("ib").index   # same rule as SR.apply_cuts
        hit = pd.Series(ci.index.isin(keep), index=ci.index)
    eps = float(hit.sum())/n_inject if n_inject else np.nan
    eps_rel = np.sqrt(max(1-eps, 0)/max(hit.sum(), 1))              # binomial relative error of the efficiency
    eps_rel = float(np.hypot(eps_rel, getattr(chain, "eps_model_sys", 0.0)))   # + detector-response model systematic
    fc, fc_err = eff_correction(eff_corr, chain.name); eff_fac = fc
    rbs = getattr(chain, "rowbinned_eps_scale", None)
    if rbs and float(store.images.npbin.median()) >= 50 and os.environ.get("SEQUENCES_NO_ROWBIN_CAL", "0") != "1":            # closure calibration for row-binned data
        eps *= rbs[0]; eps_rel = float(np.hypot(eps_rel, rbs[1]/rbs[0]))
        log(f"[{chain.name}] row-binned data: efficiency x{rbs[0]} +- {rbs[1]} (closure calibration, see chain notes)")
    if fc != 1.0:
        eps *= fc; eps_rel = np.hypot(eps_rel, (fc_err or 0)/fc)
        log(f"[{chain.name}] raw-level efficiency correction x{fc:.3f} +- {fc_err or 0:.3f} -> eps_total = {eps:.3f}")
    sig = ci[hit.values] if len(ci) else ci
    log(f"[{chain.name}] injected {n_inject} series: both steps reconstructed {n_rec}, found {int(hit.sum())} -> "
        f"eps_total = {eps:.3f} (includes live time and the daughter's delay)")
    model = SR.Model(chain, bkg["pooled"], sig)
    fixed = None; X = Xe = 0.0; sub_info = {}
    if subtract:
        kk_mode = {"bulk": live*lib.geo.mass_kg, "surface": live*2*lib.geo.area_cm2*NBQ}
        dens = np.zeros(len(fwd))
        for other, (r_o, re_o) in subtract.items():
            st_o, md_o = STEPS[other]
            inj_o, tr_o = inject_series(store, st_o, n_inject, lib, rng, mode=md_o, live_only=True, plateau=plateau)
            Po = SR.prepare(inj_o, candidates_pool(inj_o, chain)); Ao, Bo = SR.select(Po, chain)
            co = SR.apply_cuts(SR.find_pairs(Po, Ao, Bo, chain), chain, unique=not getattr(chain, "unique_second", False))
            ho, _ = recovered(co, tr_o, **PAIR.get(other, {}))
            eps_o = float(ho.sum())/n_inject
            k_o = kk_mode["bulk" if md_o == "bulk" else "surface"]
            x_o = max(r_o, 0.0)*eps_o*k_o; xe_o = re_o*eps_o*k_o
            if x_o > 0 and len(fwd):
                if FIXED_SHAPE == "signal":                         # same shape as this chain's signal: only the count is fixed
                    dens += x_o*model.dens(fwd)[0]
                else:
                    mo = SR.Model(chain, bkg["pooled"], co[ho.values]); dens += x_o*mo.dens(fwd)[0]
            X += x_o; Xe = float(np.hypot(Xe, xe_o)); sub_info[other] = dict(rate=r_o, rate_err=re_o, eps_in_this_chain=eps_o, expected_pairs=x_o)
            log(f"[{chain.name}] {other} at {r_o:.3g} +- {re_o:.3g}: {eps_o:.3f} of its decays pass these cuts -> {x_o:.1f} +- {xe_o:.1f} pairs (fixed)")
        if X > 0:
            fixed = (X, dens/X)
    res = SR.fit(fwd, model, bkg["B"], bkg["B_sd"], R, fixed=fixed)
    S_shape = None
    if uniq and len(fwd):                                           # rate from counting, P_related from the shapes
        rc = SR.fit(fwd, SR.CountModel(model), bkg["B"], bkg["B_sd"], R, fixed=fixed)
        S_shape = res["S"]; res = dict(rc, P_related=res["P_related"], LR=res["LR"])
        log(f"[{chain.name}] counting fit S = {rc['S']:.1f} (shape fit {S_shape:.1f}, used only for P_related)")
    if fixed is not None and Xe > 0:                                # propagate the subtracted rate's error
        rp = SR.fit(fwd, model, bkg["B"], bkg["B_sd"], R, fixed=(X+Xe, fixed[1]))
        rm = SR.fit(fwd, model, bkg["B"], bkg["B_sd"], R, fixed=(max(X-Xe, 0.0), fixed[1]))
        dS = 0.5*abs(rm["S"]-rp["S"])
        def _w(ci, z):
            return (max(ci[0]-z*dS, 0.0), ci[1]+z*dS)
        res = dict(res, ci68=_w(res["ci68"], 1.0), ci95=_w(res["ci95"], 1.96), ul95=res["ul95"]+1.64*dS, subtract_dS=dS)
    if getattr(chain, "unique_second", False) and len(B):
        # each second cluster (alpha) counts once: one with a true partner AND a chance partner is one candidate, but
        # B counts chance tags as if they added -> the excess underestimates the true tags by (1 - p_chance)
        p_ch = min(bkg["B"]/len(B), 0.9); p_avg = p_ch
        if UNIQ_PT and len(sig):
            # the chance-tag probability that matters is that of the TRULY tagged alphas: chance grows with the number of
            # earlier betas, so alphas whose own 210Pb/210Bi was recorded (later in the run) carry more of it than the
            # average alpha (100x1: 0.35-0.45 vs 0.32 -> the average under-corrected by ~9%). Measured on the injected
            # found alphas, at their own times, against the data's betas only (rows of the original store).
            aT = np.unique(sig.ib.values); A_dat = Ai[Ai < len(store.cl)]
            bt = SR.background(Pi, A_dat, aT, chain, R=max(R//2, 20), seed=seed+11)
            p_ch = min(bt["B"]/len(aT), 0.9)
        fcorr = 1.0/(1.0-p_ch)
        res = dict(res, S=res["S"]*fcorr, ci68=tuple(x*fcorr for x in res["ci68"]), ci95=tuple(x*fcorr for x in res["ci95"]),
                   ul95=res["ul95"]*fcorr, unique_corr=fcorr)
        res["p_chance_avg"] = p_avg; res["p_chance_tagged"] = p_ch
        log(f"[{chain.name}] per-alpha counting: chance-tag probability of tagged alphas {p_ch:.3f} (all alphas {p_avg:.3f}) -> signal x{fcorr:.3f}")
    fc = fc_interval(len(fwd), bkg["B"])
    kk_mode = {"bulk": live*lib.geo.mass_kg, "surface": live*2*lib.geo.area_cm2*NBQ}
    as_if = {}
    for other in (alt or []):
        st_a, md_a = STEPS[other]
        inj_a, tr_a = inject_series(store, st_a, n_inject, lib, rng, mode=md_a, live_only=True, plateau=plateau)
        Pa = SR.prepare(inj_a, candidates_pool(inj_a, chain)); Aa, Ba = SR.select(Pa, chain)
        ca = SR.apply_cuts(SR.find_pairs(Pa, Aa, Ba, chain), chain, unique=not uniq)
        ha, _ = recovered(ca, tr_a, **PAIR.get(other, {}))
        if uniq and len(ca):
            keep_a = ca[ha.values].sort_values(["d", "dt"], kind="stable").drop_duplicates("ib").index; ha = pd.Series(ca.index.isin(keep_a), index=ca.index)
        eps_a = float(ha.sum())/n_inject*eff_fac
        er_a = np.hypot(np.sqrt(max(1-eps_a, 0)/max(ha.sum(), 1)), eps_rel)
        k_a = eps_a*kk_mode["bulk" if md_a == "bulk" else "surface"]
        u_a = "per kg-day" if md_a == "bulk" else "nBq/cm^2 per face"
        cv = (lambda x: x/k_a) if k_a > 0 else (lambda x: np.nan)
        as_if[other] = dict(eps_in_this_chain=eps_a, rate=cv(res["S"]), rate_ci95=[cv(x) for x in res["ci95"]],
                            rate_ul95=cv(res["ul95"]*(1+1.64*er_a)), rate_unit=u_a)
        log(f"[{chain.name}] same excess read as {other}: eps {eps_a:.3f} in these cuts -> rate {as_if[other]['rate']:.3g} "
            f"(95% UL {as_if[other]['rate_ul95']:.3g}) {u_a}")
    unit, k = ("per kg-day", eps*live*lib.geo.mass_kg) if mode == "bulk" else ("nBq/cm^2 per face", eps*live*2*lib.geo.area_cm2*NBQ)
    conv = (lambda s: s/k) if k > 0 else (lambda s: np.nan)
    def widen(ci, z):                                               # add the efficiency error in quadrature
        c = res["S"]; lo, hi = ci
        el = np.hypot(c-lo, z*eps_rel*c); eh = np.hypot(hi-c, z*eps_rel*c)
        return (max(c-el, 0.0), c+eh)
    ci68, ci95 = widen(res["ci68"], 1.0), widen(res["ci95"], 1.96)
    summary = dict(chain=chain.name, notes=chain.notes, cuts=json.loads(chain.to_json()), live_ccd_days=live,
                   n_first=len(A), n_second=len(B), n_candidates=len(fwd), n_time_reversed=len(rev), B=bkg["B"],
                   B_sd=bkg["B_sd"], B_fit=res["B_fit"], sigma_B=res["sigma_B"], eps_total=eps, S=res["S"], S_ci68=res["ci68"], S_ci95=res["ci95"], S_ul95=res["ul95"],
                   Z=res["Z"], FC95_counting=fc, rate_unit=unit, rate=conv(res["S"]), rate_ci68=[conv(x) for x in ci68],
                   rate_ci95=[conv(x) for x in ci95], rate_ul95=conv(res["ul95"]*(1+1.64*eps_rel)), eps_rel_err=eps_rel,
                   eff_correction=eff_fac, subtracted=sub_info or None, subtracted_pairs=X,
                   as_if=as_if or None, S_shape_fit=S_shape, k_rate=k, p_chance_tagged=res.get("p_chance_tagged"), p_chance_avg=res.get("p_chance_avg"),
                   S_grid=[float(x) for x in res["S_grid"]] if "S_grid" in res else None,
                   nll_grid=[float(x) for x in res["nll_grid"]] if "nll_grid" in res else None)
    cand = fwd.copy()
    if len(cand):
        cand["P_related"] = res["P_related"]; cand["LR"] = res["LR"]
        cand["mu_local"] = bkg["mu"].reindex(cand.ia).fillna(0).values
        cand["p_chance_local"] = 1-np.exp(-cand.mu_local)
        cand["t1"] = P.t.loc[cand.ia].values; cand["x1"] = P.x.loc[cand.ia].values; cand["y1"] = P.y.loc[cand.ia].values
    if truth is not None and len(cand):
        kinds, kf = TRUTH.get(chain.name, ([chain.name], 0))
        hs = []; ntrue = 0
        for kd in kinds:
            tk = truth[truth.kind == kd]
            if len(tk):
                h_, n_ = recovered(cand, tk, kf, **{k: v for k, v in PAIR.get(chain.name, {}).items() if k != "k_first"})
                hs.append(h_.values); ntrue += n_
        h = pd.Series(np.any(hs, axis=0) if hs else np.zeros(len(cand), bool), index=cand.index)
        cand["true_pair"] = h.values
        # realized truth: first-step decays that happened in live time (removes the Poisson fluctuation of the sample)
        kinds_r, _ = TRUTH.get(chain.name, ([chain.name], 0))
        tp = truth[truth.kind.isin(kinds_r) & (truth.step == 0)]
        n_live = int(tp.live.sum()) if "live" in tp else None
        kk_r = live*(lib.geo.mass_kg if mode == "bulk" else 2*lib.geo.area_cm2*NBQ)
        summary["realized_rate"] = (n_live/kk_r) if (n_live is not None and kk_r) else None
        summary["truth"] = dict(true_pairs_found=int(h.sum()), true_pairs_reconstructed=int(ntrue), n_first_live=n_live,
                                mean_P_true=float(cand.P_related[h.values].mean()) if h.any() else None,
                                mean_P_false=float(cand.P_related[~h.values].mean()) if (~h).any() else None)
    log(f"[{chain.name}] fit: S = {res['S']:.1f} (68% {res['ci68'][0]:.1f}-{res['ci68'][1]:.1f}), Z = {res['Z']:.1f}; "
        f"rate = {summary['rate']:.3g} {unit} (95% {summary['rate_ci95'][0]:.3g}-{summary['rate_ci95'][1]:.3g})")
    if out:
        os.makedirs(out, exist_ok=True)
        cand.to_csv(os.path.join(out, f"{chain.name}_candidates.csv"), index=False)
        json.dump(summary, open(os.path.join(out, f"{chain.name}_summary.json"), "w"), indent=1, default=float)
        _plot(out, chain, fwd, bkg, model, res)
    return summary, cand


def _plot(out, chain, fwd, bkg, model, res):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    e = model.edges["dt"]; c = 0.5*(e[1:]+e[:-1]); w = np.diff(e)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(fwd.dt, e, histtype="step", color="k", label=f"candidates ({len(fwd)})")
    ax[0].step(c, res["B"]*model.fb["dt"]*w, where="mid", color="C0", label=f"background ({res['B']:.1f})")
    ax[0].step(c, res["B"]*model.fb["dt"]*w+res["S"]*model.fs["dt"]*w, where="mid", color="C3", label=f"bkg + signal ({res['S']:.1f})")
    ax[0].set_xlabel("delay dt [d]"); ax[0].set_ylabel("pairs"); ax[0].legend(fontsize=8); ax[0].set_title(chain.name)
    if len(fwd):
        ax[1].hist(res["P_related"], np.linspace(0, 1, 21), color="C2")
    ax[1].set_xlabel("P(related) per candidate"); ax[1].set_ylabel("candidates")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{chain.name}_fit.png"), dpi=90); plt.close(fig)


def sequential(store, names, lib, log=print, full_si32=True, late_si32=True, depth=True, **kw):
    """Run chains in order: 32Si first (its 65-230 keV window is free of 210Pb), then the 210Pb chains with the measured
    32Si rate as a fixed component (subtract). Bulk and surface 210Pb share their pairs (the bulk selection is inside the
    surface one): they are two interpretations of one 210Pb excess, not independent results.
    full_si32: afterwards 32Si again in the full 5-230 keV window (twice the efficiency) with the measured 210Pb fixed,
    once as surface 210Pb and once as bulk 210Pb (the two readings of the same excess); result "si32_full" = surface
    reading, interval widened by the difference of the two readings.
    late_si32: 32Si also in the long-delay window (si32_late, DAMIC 2021: 5-65 keV, 25-70 d) with the measured surface
    210Pb fixed, then "si32_comb" = joint profile likelihood of si32 + si32_late (disjoint candidates; combine_rates).
    Closures (72 data sets, v15f): si32_late 0.89-1.12, si32_comb 0.97-1.04.
    depth (column-unbinned data only): bulk vs surface 210Pb from the first cluster's width (depth.split, "pb210_depth"),
    then 32Si below 65 keV with a bulk-like width (si32_lowdepth; surface and bulk 210Pb subtracted at the depth-fit
    rates) and "si32_comb2" = si32 + si32_lowdepth."""
    from .chains import CHAINS
    res = {}; cands = {}
    order = [n for n in ("si32", "si32_wide") if n in names] + [n for n in names if n not in ("si32", "si32_wide")]
    si = None
    for n in order:
        sub = None
        if n in ("pb210", "pb210_surface") and si is not None:
            c68 = si["rate_ci68"]; r = max(si["rate"], 0.0); err = max(c68[1]-r, r-c68[0], 0.0)
            sub = {"si32": (r, err)}
        alt = ["pb210"] if n == "pb210_surface" else None
        s, c = run_chain(store, CHAINS[n], lib, log=log, subtract=sub, alt=alt, **kw); res[n] = s; cands[n] = c
        if n == "si32":
            si = s
    ps = res.get("pb210_surface")
    if full_si32 and si is not None and ps is not None:
        def _re(rate, ci95):
            return max(rate, 0.0), max((ci95[1]-max(rate, 0.0))/1.96, 0.0)
        hyp = {"pb210_surface": _re(ps["rate"], ps["rate_ci95"])}
        ai = (ps.get("as_if") or {}).get("pb210")
        reads = {}
        s_s, c_s = run_chain(store, CHAINS["si32_wide"], lib, log=log, subtract=hyp, **kw); reads["surface"] = s_s
        if ai:
            s_b, _ = run_chain(store, CHAINS["si32_wide"], lib, log=lambda *a: None, subtract={"pb210": _re(ai["rate"], ai["rate_ci95"])},
                               **dict(kw, out=None))
            reads["bulk"] = s_b
        d = abs(reads["surface"]["rate"]-reads["bulk"]["rate"]) if "bulk" in reads else 0.0
        f = dict(reads["surface"]); f["chain"] = "si32_full"
        f["rate_ci68"] = [max(f["rate_ci68"][0]-d, 0.0), f["rate_ci68"][1]+d]
        f["rate_ci95"] = [max(f["rate_ci95"][0]-d, 0.0), f["rate_ci95"][1]+d]; f["rate_ul95"] = f["rate_ul95"]+d
        f["pb_hypothesis_spread"] = d; f["rate_if_pb_bulk"] = reads["bulk"]["rate"] if "bulk" in reads else None
        log(f"[si32_full] 5-230 keV with 210Pb fixed: rate {f['rate']:.3g} (95% {f['rate_ci95'][0]:.3g}-{f['rate_ci95'][1]:.3g}); "
            f"bulk-210Pb reading {f['rate_if_pb_bulk']}, spread {d:.3g}")
        res["si32_full"] = f; cands["si32_full"] = c_s
    if late_si32 and si is not None and ps is not None:
        hyp = {"pb210_surface": (max(ps["rate"], 0.0), max((ps["rate_ci95"][1]-max(ps["rate"], 0.0))/1.96, 0.0))}
        s_l, c_l = run_chain(store, CHAINS["si32_late"], lib, log=log, subtract=hyp, **kw)
        res["si32_late"] = s_l; cands["si32_late"] = c_l
        cmb = combine_rates([si, s_l], name="si32_comb")
        if cmb:
            res["si32_comb"] = cmb
            log(f"[si32_comb] si32 + si32_late: rate {cmb['rate']:.3g} (95% {cmb['rate_ci95'][0]:.3g}-{cmb['rate_ci95'][1]:.3g}, "
                f"UL {cmb['rate_ul95']:.3g}) {cmb['rate_unit']}")
    if depth and si is not None and ps is not None and float(store.images.nsbin.max()) <= 2:
        from . import depth as DP
        c68 = si["rate_ci68"]; r = max(si["rate"], 0.0); err = max(c68[1]-r, r-c68[0], 0.0)
        dp = DP.split(store, lib, R=kw.get("R", 40), n_inject=kw.get("n_inject", 1500), seed=kw.get("seed", 1),
                      plateau=kw.get("plateau"), si32=(r, err), truth=kw.get("truth"), log=log)
        if dp:
            res["pb210_depth"] = dp
        if dp and not dp.get("rowbinned"):        # si32_lowdepth subtracts the depth bulk rate: unbinned only (v18)
            def _re2(d):
                return max(d["rate"], 0.0), max((d["rate_ci95"][1]-max(d["rate"], 0.0))/1.96, 0.0)
            sub = {"pb210_surface": _re2(dp["surface"]), "pb210": _re2(dp["bulk"])}
            s_d, c_d = run_chain(store, CHAINS["si32_lowdepth"], lib, log=log, subtract=sub, **kw)
            res["si32_lowdepth"] = s_d; cands["si32_lowdepth"] = c_d
            cmb = combine_rates([si, s_d], name="si32_comb2")
            if cmb:
                res["si32_comb2"] = cmb
                log(f"[si32_comb2] si32 + si32_lowdepth: rate {cmb['rate']:.3g} (95% {cmb['rate_ci95'][0]:.3g}-{cmb['rate_ci95'][1]:.3g}, "
                    f"UL {cmb['rate_ul95']:.3g}) {cmb['rate_unit']}")
    return res, cands


def combine_rates(sums, name="comb", n=801):
    """Joint profile likelihood of one rate from chains with disjoint candidate sets (e.g. 32Si in 65-230 keV and in
    5-65 keV with a long delay): -lnL(r) = sum_i nll_i(S_i = r k_i), k_i = eps_i x exposure. The efficiency errors are
    treated as fully correlated (same response model): the interval is widened by the efficiency-weighted eps_rel."""
    use = [s for s in sums if s.get("S_grid") and s.get("k_rate") and s["k_rate"] > 0]
    if not use:
        return None
    rmax = min(max(s["S_grid"])/s["k_rate"] for s in use)
    r = np.linspace(0, rmax, n)
    L = sum(np.interp(r*s["k_rate"], s["S_grid"], s["nll_grid"]) for s in use); L = L-L.min()
    kk = int(np.argmin(L)); rh = float(r[kk]); d2 = 2*L
    def iv(lvl):
        return float(r[:kk+1][d2[:kk+1] <= lvl].min()), float(r[kk:][d2[kk:] <= lvl].max())
    ksum = sum(s["k_rate"] for s in use)
    er = float(sum(s["k_rate"]*s["eps_rel_err"] for s in use)/ksum)
    def widen(ci, z):
        el = np.hypot(rh-ci[0], z*er*rh); eh = np.hypot(ci[1]-rh, z*er*rh); return [max(rh-el, 0.0), rh+eh]
    ul = float(r[kk:][d2[kk:] <= 2.71].max())*(1+1.64*er)
    return dict(chain=name, parts=[s["chain"] for s in use], rate=rh, rate_ci68=widen(iv(1.0), 1.0), rate_ci95=widen(iv(3.84), 1.96),
                rate_ul95=ul, rate_unit=use[0]["rate_unit"], eps_total=float(sum(s["eps_total"] for s in use)), eps_rel_err=er,
                Z=float(np.sqrt(max(d2[0], 0))), live_ccd_days=use[0]["live_ccd_days"],
                realized_rate=use[0].get("realized_rate"), rate_at_edge=bool(kk == n-1))
