"""Joint fit of several beta -> beta chains that share candidates (32Si->32P, bulk and surface 210Pb->210Bi).

One candidate set under the union of the chains' cuts, one chance-coincidence background (randomisation), and per chain
an injection into the same data set giving its efficiency and its signal shape in the same variables. The extended
likelihood  L = exp(-(B + sum_k S_k)) prod_i (B f_b(i) + sum_k S_k f_k(i))  is maximised over S_k >= 0 (B fixed from
the randomisations); f_k(dt) = exp(-lam_k dt) f_b(dt) (own delay law, same live-time structure), f_k(d, E1, E2) from
the injected pairs. Each S_k gets a profile-likelihood interval (other S free) and is turned into a rate; every
candidate gets its probability to belong to each chain or to the background.
"""
import json
import os
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import chains as CH
from . import search as SR
from .inject import inject_series, recovered
from .pipeline import STEPS, TRUTH, NBQ, candidates_pool

VARS = ("dt", "d", "lE1", "lE2")


def union_chain(chains):
    c0 = chains[0]
    return replace(c0, name="joint", E1=(min(c.E1[0] for c in chains), max(c.E1[1] for c in chains)),
                   E2=(min(c.E2[0] for c in chains), max(c.E2[1] for c in chains)),
                   tmin_d=min(c.tmin_d for c in chains), tmax_d=max(c.tmax_d for c in chains),
                   dmax=max(c.dmax for c in chains), overlap=all(c.overlap for c in chains),
                   wmax=max(c.wmax for c in chains), half_life_d=c0.half_life_d, unique_second=False)


def _hist(x, e):
    h, _ = np.histogram(x, e); h = h+0.5; return h/(h.sum()*np.diff(e))


def _idx(x, e):
    return np.clip(np.searchsorted(e, x)-1, 0, len(e)-2)


def _feat(df):
    return dict(dt=df.dt.values, d=np.minimum(df.d.values, 30), lE1=np.log10(df.E1.values), lE2=np.log10(df.E2.values))


def run_joint(store, names=("si32", "pb210_surface"), lib=None, R=100, n_inject=1500, plateau=None, seed=1,
              truth=None, out=None, log=print, eff_corr=None, allow_negative=True, b_rel_sys=None):
    """allow_negative: signal counts may go below 0 (total density kept positive), which removes the upward bias of
    small components near 0 that otherwise takes pairs from correlated components (closure: 32Si -25 %, bulk 210Pb
    +20 % with S >= 0). Limits are read from the profile above max(S_hat, 0)."""
    chains = [CH.CHAINS[n] for n in names]; U = union_chain(chains)
    rng = np.random.default_rng([int(seed), 0x101])   # salted: never the stream of a simulation seeded with `seed`
    if plateau is None:
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    live = float(((store.images.re-store.images.rs)/86400).sum())
    P = SR.prepare(store, candidates_pool(store, U)); A, B = SR.select(P, U)
    fwd = SR.apply_cuts(SR.find_pairs(P, A, B, U), U)
    bkg = SR.background(P, A, B, U, R=R, seed=seed)
    log(f"[joint {'+'.join(names)}] union cuts E1 {U.E1} E2 {U.E2} dt<{U.tmax_d} d<= {U.dmax}: candidates {len(fwd)}, "
        f"B = {bkg['B']:.2f} +- {bkg['B_sd']:.2f}")
    e = dict(dt=np.linspace(U.tmin_d, U.tmax_d, 25), d=np.linspace(0, U.dmax+1e-6, 8),
             lE1=np.linspace(np.log10(U.E1[0]), np.log10(U.E1[1]), 12), lE2=np.linspace(np.log10(U.E2[0]), np.log10(U.E2[1]), 12))
    fb = {v: _hist(_feat(bkg["pooled"])[v], e[v]) if len(bkg["pooled"]) else np.ones(len(e[v])-1)/(e[v][-1]-e[v][0]) for v in VARS}
    comps = []
    for c in chains:
        steps, mode = STEPS[c.name]
        inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau)
        Pi = SR.prepare(inj, candidates_pool(inj, U)); Ai, Bi = SR.select(Pi, U)
        ci = SR.apply_cuts(SR.find_pairs(Pi, Ai, Bi, U), U)
        hit, _ = recovered(ci, tr)
        eps = float(hit.sum())/n_inject; sig = ci[hit.values]
        from .pipeline import eff_correction
        fc, fc_err = eff_correction(eff_corr, c.name); eps *= fc
        fs = _feat(sig)
        if len(sig) >= 50:                              # delay shape from the injected pairs (real live time)
            f = {"dt": _hist(fs["dt"], e["dt"])}
        else:
            lam = np.log(2)/c.half_life_d; cc = 0.5*(e["dt"][1:]+e["dt"][:-1])
            f = {"dt": np.exp(-lam*cc)*fb["dt"]}; f["dt"] /= (f["dt"]*np.diff(e["dt"])).sum()
        for v in ("d", "lE1", "lE2"):
            f[v] = _hist(fs[v], e[v])
        comps.append(dict(chain=c, eps=eps, eps_rel=np.hypot(np.sqrt(max(1-eps, 0)/max(hit.sum(), 1)), (fc_err or 0)/fc), f=f, mode=mode,
                          model=SR.Model(replace(U, half_life_d=c.half_life_d), bkg["pooled"], sig)))
        log(f"[joint] {c.name}: eps_total (union cuts) = {eps:.3f} from {n_inject} injected series")
    # densities per detector (CCD x readout mode), mixed with each detector's chance-pair and injected-pair shares
    # (search.Model): a single pooled factorised density mis-models mixed data sets (LBC null tests)
    if len(fwd):
        pb = comps[0]["model"].dens(fwd)[1]; ps = np.array([k["model"].dens(fwd)[0] for k in comps])
    else:
        pb = np.zeros(0); ps = np.zeros((len(comps), 0))
    Bv = bkg["B"]; K = len(comps)
    brs = SR.B_REL_SYS if b_rel_sys is None else b_rel_sys
    sB = max(np.hypot(brs*Bv, bkg["B_sd"]/np.sqrt(max(R, 1))), 1e-3)    # constrained background (search.fit)
    def nll_full(x):
        S, b = x[:K], x[K]
        dens = b*pb+S @ ps
        if (dens <= 0).any():
            return 1e12+1e6*float(np.sum(np.clip(-dens, 0, None)))
        return np.sum(S)+b-np.sum(np.log(dens))+0.5*((b-Bv)/sB)**2
    x0 = np.r_[np.full(K, max(len(fwd)-Bv, 1.0)/K), Bv]
    lowS = (-len(fwd) if allow_negative else 0.0)
    bnds = [(lowS, None)]*K+[(max(Bv-6*sB, 1e-6), Bv+6*sB+len(fwd))]
    best = minimize(nll_full, x0, bounds=bnds, method="L-BFGS-B"); Sh = best.x[:K]; L0 = best.fun
    def nll(S):                                            # profiled over the background
        r = minimize(lambda b: nll_full(np.r_[S, b]), [best.x[K]], bounds=[bnds[K]], method="L-BFGS-B"); return r.fun
    res = []
    for k, cmp in enumerate(comps):
        top = max(3*abs(Sh[k])+5*np.sqrt(abs(Sh[k])+1)+10, 15)
        grid = np.linspace(min(Sh[k]-5*np.sqrt(abs(Sh[k])+1)-5, 0) if allow_negative else 0, top, 200); prof = []
        for s in grid:
            others = [j for j in range(K) if j != k]
            f = lambda x: nll_full(np.r_[np.insert(x[:-1], k, s), x[-1]])
            r = minimize(f, np.r_[np.delete(Sh, k), best.x[K]], bounds=[(lowS, None)]*(K-1)+[bnds[K]], method="L-BFGS-B")
            prof.append(r.fun)
        d2 = 2*(np.array(prof)-L0)
        ok68 = grid[d2 <= 1.0]; ok95 = grid[d2 <= 3.84]
        ci68 = (max(ok68.min(), 0), max(ok68.max(), 0)) if len(ok68) else (0, 0)
        ci95 = (max(ok95.min(), 0), max(ok95.max(), 0)) if len(ok95) else (0, 0)
        i0 = int(np.argmin(np.abs(grid)))                 # Z from the profile at S = 0 (only for S_hat > 0)
        Z = float(np.sqrt(max(d2[i0], 0))) if Sh[k] > 0 else 0.0
        mode = cmp["mode"]; geo = lib.geo
        kk = cmp["eps"]*live*(geo.mass_kg if mode == "bulk" else 2*geo.area_cm2*NBQ)
        def widen(ci, z):
            c = Sh[k]; return (max(c-np.hypot(c-ci[0], z*cmp["eps_rel"]*c), 0), c+np.hypot(ci[1]-c, z*cmp["eps_rel"]*c))
        r68, r95 = widen(ci68, 1), widen(ci95, 1.96)
        res.append(dict(chain=cmp["chain"].name, S=float(Sh[k]), S_ci68=list(map(float, ci68)), S_ci95=list(map(float, ci95)),
                        Z=Z, eps_total=cmp["eps"], rate_unit="per kg-day" if mode == "bulk" else "nBq/cm^2 per face",
                        rate=float(Sh[k]/kk) if kk else np.nan, rate_ci68=[float(x/kk) for x in r68] if kk else None,
                        rate_ci95=[float(x/kk) for x in r95] if kk else None))
        res[-1]["note"] = "" if kk else "no efficiency: the data are too short or this chain is not reachable"
        log(f"[joint] {cmp['chain'].name}: S = {Sh[k]:.1f} (68% {ci68[0]:.1f}-{ci68[1]:.1f}), Z = {Z:.1f}, "
            f"rate = {res[-1]['rate']:.3g} {res[-1]['rate_unit']}")
    cand = fwd.copy()
    if len(cand):
        Bh = best.x[K]; tot = Bh*pb+Sh @ ps
        cand["P_background"] = Bh*pb/tot
        for k, cmp in enumerate(comps):
            cand[f"P_{cmp['chain'].name}"] = Sh[k]*ps[k]/tot
        cand["mu_local"] = bkg["mu"].reindex(cand.ia).fillna(0).values
    summary = dict(chains=list(names), union_cuts=json.loads(U.to_json()), live_ccd_days=live, n_candidates=len(fwd),
                   B=Bv, B_sd=bkg["B_sd"], B_fit=float(best.x[K]), sigma_B=float(sB), components=res)
    if truth is not None and len(cand):
        for cmp in comps:
            kinds, kf = TRUTH.get(cmp["chain"].name, ([cmp["chain"].name], 0)); hs = []
            for kd in kinds:
                tk = truth[truth.kind == kd]
                if len(tk):
                    hs.append(recovered(cand, tk, kf)[0].values)
            cand[f"true_{cmp['chain'].name}"] = np.any(hs, axis=0) if hs else False
            tp = truth[truth.kind.isin(kinds) & (truth.step == 0)]
            kk_r = live*(lib.geo.mass_kg if cmp["mode"] == "bulk" else 2*lib.geo.area_cm2*NBQ)
            for r in summary["components"]:
                if r["chain"] == cmp["chain"].name:
                    r["realized_rate"] = float(tp.live.sum()/kk_r) if len(tp) else None
    if out:
        os.makedirs(out, exist_ok=True)
        cand.to_csv(os.path.join(out, "joint_candidates.csv"), index=False)
        json.dump(summary, open(os.path.join(out, "joint_summary.json"), "w"), indent=1, default=float)
    return summary, cand
