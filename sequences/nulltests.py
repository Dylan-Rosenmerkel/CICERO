"""Null tests of a chain on real data (no signal can appear in them), using the chain's own templates and fit.

  reversed        candidates with the time order reversed (second cluster before the first): S should be ~0
  shifted         second clusters moved by fixed column offsets (+-250, +-500, +-1000 physical px): S ~ 0
  splits          forward fit per CCD and per run (B from the per-first-cluster chance expectation): rates consistent
  pseudo          K pseudo data sets made by randomising the second clusters, fitted like the data: the Z distribution
                  under the null, giving the empirical p-value of the observed Z (look-elsewhere and model effects included)
"""
import json
import numpy as np
import pandas as pd

from . import search as SR
from .inject import inject_series, recovered
from .pipeline import STEPS, PAIR, candidates_pool


def _templates(store, chain, lib, n_inject, rng, plateau):
    steps, mode = STEPS[chain.name]
    inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau)
    Pi = SR.prepare(inj, candidates_pool(inj, chain)); Ai, Bi = SR.select(Pi, chain)
    ci = SR.apply_cuts(SR.find_pairs(Pi, Ai, Bi, chain), chain)
    hit, _ = recovered(ci, tr, **PAIR.get(chain.name, {}))
    return ci[hit.values], float(hit.sum())/n_inject


def run(store, chain, lib, R=100, K=200, n_inject=1500, seed=1, plateau=None, log=print, out=None):
    rng = np.random.default_rng([int(seed), 0x4e11])   # salted: never the stream of a simulation seeded with `seed`
    if plateau is None:
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    P = SR.prepare(store, candidates_pool(store, chain)); A, B = SR.select(P, chain)
    bkg = SR.background(P, A, B, chain, R=R, seed=seed)
    sig, eps = _templates(store, chain, lib, n_inject, rng, plateau)
    model = SR.Model(chain, bkg["pooled"], sig)
    fwd = SR.apply_cuts(SR.find_pairs(P, A, B, chain), chain)
    obs = SR.fit(fwd, model, bkg["B"], bkg["B_sd"], R)
    res = dict(chain=chain.name, n=len(fwd), B=bkg["B"], S=obs["S"], Z=obs["Z"], eps=eps)
    log(f"[null {chain.name}] data: n {len(fwd)}, B {bkg['B']:.1f}, S {obs['S']:.1f}, Z {obs['Z']:.2f}")
    # reversed
    rev = SR.apply_cuts(SR.find_pairs(P, A, B, chain, sign=-1), chain); fr = SR.fit(rev, model, bkg["B"], bkg["B_sd"], R)
    res["reversed"] = dict(n=len(rev), S=fr["S"], Z=fr["Z"])
    log(f"[null {chain.name}] reversed: n {len(rev)}, S {fr['S']:.1f}, Z {fr['Z']:.2f}")
    # shifted
    res["shifted"] = []
    for off in (-1000, -500, -250, 250, 500, 1000):
        dx = np.round(off/P.nsbin.loc[B].values).astype(int); dy = np.zeros(len(B), int)
        sh = SR.apply_cuts(SR.find_pairs(P, A, B, chain, shiftB=(dy, dx)), chain); f = SR.fit(sh, model, bkg["B"], bkg["B_sd"], R)
        res["shifted"].append(dict(offset=off, n=len(sh), S=f["S"], Z=f["Z"]))
    log(f"[null {chain.name}] shifted: n {[r['n'] for r in res['shifted']]}, Z {[round(r['Z'], 2) for r in res['shifted']]}")
    # splits (per CCD and per run): B_sub = sum of mu_i over the subset's first clusters
    mu = bkg["mu"]; res["splits"] = {}
    run_of = store.images.set_index("iid").stem.str.extract(r"_(\d{8})_")[0]
    P["day"] = P.iid.map(run_of)
    for key in ("ccd", "month"):
        if key == "month":
            P["month"] = P.day.str[:6]
        rows = []
        for v in sorted(P.loc[A, key].dropna().unique()):
            sub = fwd[P.loc[fwd.ia, key].values == v] if len(fwd) else fwd
            Bs = float(mu[P.loc[A, key].values == v].sum())
            f = SR.fit(sub, model, Bs) if Bs > 0 else dict(S=0.0, Z=0.0)
            rows.append(dict(value=str(v), n=len(sub), B=Bs, S=f["S"], Z=f["Z"]))
        Ssum = sum(r["S"] for r in rows)
        res["splits"][key] = rows
        log(f"[null {chain.name}] split by {key}: " + ", ".join(f"{r['value']}: n {r['n']} B {r['B']:.1f} Z {r['Z']:.1f}" for r in rows))
    # pseudo data sets under the null
    Zs = []
    for k in range(K):
        d = SR.apply_cuts(SR.find_pairs(P, A, B, chain, shiftB=SR.randomize_B(P, B, rng)), chain)
        Zs.append(SR.fit(d, model, bkg["B"], bkg["B_sd"], R)["Z"])
    Zs = np.array(Zs)
    res["pseudo"] = dict(K=K, Z_mean=float(Zs.mean()), Z_95=float(np.percentile(Zs, 95)), frac_Z_ge_obs=float((Zs >= obs["Z"]).mean()),
                         Z_hist=np.histogram(Zs, np.arange(0, 6.5, 0.5))[0].tolist())
    log(f"[null {chain.name}] pseudo-data: K {K}, mean Z {Zs.mean():.2f}, 95% of Z below {np.percentile(Zs, 95):.2f}, "
        f"P(Z >= {obs['Z']:.2f}) = {(Zs >= obs['Z']).mean():.3f}")
    if out:
        json.dump(res, open(out, "w"), indent=1, default=float)
    return res
