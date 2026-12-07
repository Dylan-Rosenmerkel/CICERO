"""Model systematics of a chain on a data set: candidates and background from the data once; the efficiency and signal
templates (injection) are redone with varied simulation parameters; each variation's fitted rate is compared with the
nominal one. Variations: diffusion A, B (+-20 %), multiple scattering (+-20 %), pixel threshold (x0.5, x2), saturation
spill retention (0.999, 0.9998), surface dead layer (3.3 um), and the match radius (+-2 px, a cut variation)."""
import json
import numpy as np
from dataclasses import replace

from . import mc as MC, search as SR, inject as IJ
from .inject import inject_series, recovered
from .pipeline import STEPS, PAIR, candidates_pool, NBQ
from .simulate import build_library

VARIATIONS = [("nominal", {}), ("A-20%", dict(A=0.8)), ("A+20%", dict(A=1.2)), ("B-20%", dict(B=0.8)), ("B+20%", dict(B=1.2)),
              ("scatter-20%", dict(scatter=0.8)), ("scatter+20%", dict(scatter=1.2)), ("threshold x0.5", dict(thr=0.5)),
              ("threshold x2", dict(thr=2.0)), ("spill keep 0.999", dict(keep=0.999)), ("spill keep 0.9998", dict(keep=0.9998)),
              ("dead layer 3.3 um", dict(dead=3.3)), ("dmax -2", dict(dmax=-2)), ("dmax +2", dict(dmax=2)),
              ("own response (not pysimdamicm)", dict(response="own"))]


def run(store, chain, R=50, n_inject=1500, seed=1, plateau=None, libdir="/pool/homes/drosenm1/.cache/cicero_sequences", log=print, out=None):
    rng = np.random.default_rng([int(seed), 0x5157])   # salted: never the stream of a simulation seeded with `seed`
    if plateau is None:
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    steps, mode = STEPS[chain.name]
    live = float(((store.images.re-store.images.rs)/86400).sum())
    res = []
    base = {}
    for name, v in VARIATIONS:
        ch = replace(chain, dmax=chain.dmax+v.get("dmax", 0))
        key = ch.dmax
        if key not in base:                           # data-side quantities depend only on the cuts
            P = SR.prepare(store, candidates_pool(store, ch)); A, B = SR.select(P, ch)
            base[key] = (P, A, B, SR.apply_cuts(SR.find_pairs(P, A, B, ch), ch), SR.background(P, A, B, ch, R=R, seed=seed))
        P, A, B, fwd, bkg = base[key]
        geo = MC.Geometry(A_um2=216.2*v.get("A", 1), B_um=0.000886*v.get("B", 1))
        MC.SCATTER = v.get("scatter", 1.0); MC.KEEP = v.get("keep", 0.9995); IJ.DEAD_UM = v.get("dead", 1.5)
        resp = v.get("response", "pysim")
        tag = f"A{v.get('A', 1)}_B{v.get('B', 1)}_S{v.get('scatter', 1.0)}_{resp}"
        lib = build_library(f"{libdir}/syst_{tag}_n2000s.pkl", n=2000, stratified=True, geo=geo, log=lambda *a: None, response=resp)
        inj, tr = inject_series(store, steps, n_inject, lib, rng, mode=mode, live_only=True, plateau=plateau, thr_scale=v.get("thr", 1.0))
        Pi = SR.prepare(inj, candidates_pool(inj, ch)); Ai, Bi = SR.select(Pi, ch)
        ci = SR.apply_cuts(SR.find_pairs(Pi, Ai, Bi, ch), ch)
        hit, _ = recovered(ci, tr, **PAIR.get(ch.name, {})); eps = float(hit.sum())/n_inject
        f = SR.fit(fwd, SR.Model(ch, bkg["pooled"], ci[hit.values]), bkg["B"], bkg["B_sd"], R)
        k = eps*live*(geo.mass_kg if mode == "bulk" else 2*geo.area_cm2*NBQ)
        r = dict(variation=name, eps=eps, n=len(fwd), B=bkg["B"], S=f["S"], ul95_S=f["ul95"], rate=f["S"]/k if k else np.nan,
                 ul95=f["ul95"]/k if k else np.nan)
        res.append(r); log(f"[syst {chain.name}] {name:18s} eps {eps:.3f}  S {f['S']:.1f}  rate {r['rate']:.3g}  95% UL {r['ul95']:.3g}")
    MC.SCATTER, MC.KEEP, IJ.DEAD_UM = 1.0, 0.9995, 1.5
    nom = res[0]
    for r in res:
        r["eps_rel_change"] = r["eps"]/nom["eps"]-1 if nom["eps"] else np.nan
    if out:
        json.dump(res, open(out, "w"), indent=1, default=float)
    return res
