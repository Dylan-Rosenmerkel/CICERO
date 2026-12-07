"""Bulk vs surface 210Pb from the depth of the first decay (cluster width).

The 210Pb first decay (beta, endpoint 17 / 63 keV, plus 46.5 keV conversion electrons and X-rays) is nearly point-like,
so its column width fsx (charge-weighted std in columns) is set by charge diffusion, i.e. by its depth. With the
DAMIC-M diffusion (pysimdamicm response, 2000-decay library), first clusters of 5-65 keV have
    front surface  fsx ~ 0.00-0.05 px,   bulk 0.3-0.9 px (10-90 %),   back surface 0.95-0.99 px.
fsx is kept by row binning (columns are not summed). Unbinned: surface and bulk rates validated. Row-binned: surface rate
and bulk upper limit only (see split()). Never with column binning.

split(): the pb210_surface candidate pairs are fitted with three components that share the pairs but differ in
first-cluster width -- surface 210Pb, bulk 210Pb and chance pairs (plus an optional fixed 32Si component):
    density_k(pair) = M_k(dt, d, E1, E2) x h_k(fsx)
M_k from the usual factorised model (signal templates from injection of that hypothesis into the data set, chance
shapes from the randomisation), h_k the fsx histogram of the same samples. Extended likelihood in (S_surf, S_bulk, B)
with the Gaussian constraint on B; profile-likelihood intervals for each rate.

The width scale depends on the diffusion of each CCD and bias voltage: on real data it must be calibrated first (e.g.
the upper edge of the fsx distribution of point-like clusters is the back-surface width). Validated on simulation only.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm as _norm

from . import search as SR
from .chains import CHAINS
from .inject import inject_series, recovered

FSX_EDGES = np.r_[np.linspace(0, 1.2, 25), 1.6, 3.0, 1e3]
NBQ = 86400e-9
import os as _os
SHARED_SHAPE = _os.environ.get("SEQUENCES_DEPTH_SHARED", "1") == "1"   # see split(); 1x1 closures: bulk biased +1.7 /kg-day with per-hypothesis shapes
ALLOW_ROWBINNED = _os.environ.get("SEQUENCES_DEPTH_ROWBINNED", "1") == "1"   # row-binned: surface rate + bulk UL only (see split())
FACES_PHI = _os.environ.get("SEQUENCES_DEPTH_FACES_PHI", "free")   # with FACES: "free" (fitted front/back mix) or "eq" (equal activity per face, fixed)
SI_FLOAT = _os.environ.get("SEQUENCES_DEPTH_SI_FLOAT", "0") == "1"   # 32Si count floats with a Gaussian constraint (its rate error)
SMOOTH_WS = _os.environ.get("SEQUENCES_DEPTH_SMOOTH_WS", "0") == "1"   # per-CCD signal weights: live-time share within each readout mode
COPULA = _os.environ.get("SEQUENCES_DEPTH_COPULA", "0") == "1"   # Gaussian copula over (d, lE1, lE2, fsx) per component
EBINS = [float(v) for v in _os.environ.get("SEQUENCES_DEPTH_EBINS", "").split(",") if v]   # width histograms conditional on E1 (keV edges), e.g. "20,35"
FACES = _os.environ.get("SEQUENCES_DEPTH_FACES", "0") == "1"   # surface = front + back components with a fitted front fraction
SIG_POOLED = _os.environ.get("SEQUENCES_DEPTH_SIG_POOLED", "0") == "1"   # signal pair shapes pooled over CCDs (per-CCD weights kept)
SI_SHAPE = _os.environ.get("SEQUENCES_DEPTH_SI_SHAPE", "surface")   # pair shape of the fixed 32Si component: "surface" (old) or "own" (its injection)


def _fsx(store, rows):
    return store.cl.fsx.values[np.asarray(rows, int)].astype(float)


def _hist(x):
    h, _ = np.histogram(np.clip(np.nan_to_num(x, nan=0.0), 0, 999), FSX_EDGES); h = h+0.5
    return h/h.sum()


def _hcond(x, e):
    """fsx histogram, conditional on the E1 bin when EBINS is set: {bin: h}"""
    if not EBINS:
        return _hist(x)
    k = np.digitize(e, EBINS)
    return {b: _hist(x[k == b]) for b in range(len(EBINS)+1)}


def _lcond(h, x, e):
    if not isinstance(h, dict):
        return _lookup(h, x)
    k = np.digitize(e, EBINS); out = np.zeros(len(x))
    for b, hb in h.items():
        m = k == b; out[m] = _lookup(hb, x[m])
    return out


def _lookup(h, x):
    k = np.clip(np.searchsorted(FSX_EDGES, np.clip(np.nan_to_num(x, nan=0.0), 0, 999), side="right")-1, 0, len(h)-1)
    return h[k]


def _inject(store, steps, mode, n, lib, rng, chain, plateau):
    inj, tr = inject_series(store, steps, n, lib, rng, mode=mode, live_only=True, plateau=plateau)
    Pi = SR.prepare(inj, _pool(inj, chain)); Ai, Bi = SR.select(Pi, chain)
    ci = SR.apply_cuts(SR.find_pairs(Pi, Ai, Bi, chain), chain)
    hit, _ = recovered(ci, tr)
    sig = ci[hit.values]
    return sig, _fsx(inj, sig.ia.values) if len(sig) else np.zeros(0), float(hit.sum())/n


_LIVE = {}


def _smooth_ws(M):
    """Replace the per-CCD signal weights (share of injected pairs found in each CCD: Poisson-noisy, +-30% with ~12 pairs
    per CCD) by the live-time share within each readout mode, keeping each mode's measured total."""
    if not SMOOTH_WS or not M.groups or not _LIVE:
        return
    live, mode = _LIVE["live"], _LIVE["mode"]
    tot = {}
    for g, G in M.groups.items():
        m = mode.get(g); tot.setdefault(m, [0.0, 0.0]); tot[m][0] += G["ws"]; tot[m][1] += live.get(g, 0.0)
    for g, G in M.groups.items():
        w, L = tot[mode.get(g)]
        if L > 0:
            G["ws"] = w*live.get(g, 0.0)/L


def _sdens(M, df):
    """Signal density of model M: per-CCD shapes (Model default), or with SIG_POOLED the CCD-pooled shape times each
    CCD's signal weight. Per-CCD signal shapes from ~30 injected pairs are noisy and, smoothed, broader than the truth."""
    _smooth_ws(M)
    if not SIG_POOLED:
        return M.dens(df)[0]
    p = M._prod(M.fs_all, SR._feat(df))
    if not M.groups or "ccd" not in df:
        return p
    return p*np.array([M.groups[g]["ws"] if g in M.groups else 0.0 for g in df.ccd.values])


CVARS = ("d", "lE1", "lE2", "fsx")


class _Copula:
    """Gaussian copula of (d, log E1, log E2, fsx) for one component, from its template sample. The factorised density
    (product of 1-D marginals) is multiplied by c(z) = |R|^-1/2 exp(-z'(R^-1 - I)z/2), z_i = Phi^-1(u_i), u_i the mid-bin
    CDF value of variable i under the sample's own binned marginal. Delay is left out (independent in all components).
    Fewer than MIN pairs -> c = 1."""
    MIN = 50

    def __init__(self, df, fsx, edges):
        self.edges = edges; self.ok = len(df) >= self.MIN
        if not self.ok:
            return
        X = self._vals(df, fsx); self.cdf = {}
        for i, v in enumerate(CVARS):
            h, _ = np.histogram(np.clip(X[:, i], edges[v][0], edges[v][-1]-1e-9), edges[v]); h = h+0.5; h = h/h.sum()
            self.cdf[v] = (np.r_[0, np.cumsum(h)[:-1]], h)
        Z = self._z(X); R = np.corrcoef(Z.T); R = 0.95*R+0.05*np.eye(len(CVARS))       # light shrinkage
        self.A = np.linalg.inv(R)-np.eye(len(CVARS)); self.ld = np.linalg.slogdet(R)[1]
        self.R = R

    def _vals(self, df, fsx):
        f = SR._feat(df); return np.c_[f.d.values, f.lE1.values, f.lE2.values, np.nan_to_num(np.asarray(fsx, float), nan=0.0)]

    def _z(self, X):
        Z = np.zeros_like(X)
        for i, v in enumerate(CVARS):
            e = self.edges[v]; k = np.clip(np.searchsorted(e, X[:, i], side="right")-1, 0, len(e)-2)
            c0, h = self.cdf[v]; Z[:, i] = _norm.ppf(np.clip(c0[k]+0.5*h[k], 1e-6, 1-1e-6))
        return Z

    def __call__(self, df, fsx):
        if not self.ok or not len(df):
            return np.ones(len(df))
        Z = self._z(self._vals(df, fsx))
        return np.exp(-0.5*self.ld-0.5*np.einsum("ij,jk,ik->i", Z, self.A, Z))


def _pool(store, chain):
    cl = store.cl
    lo = min(chain.E1[0], chain.E2[0]); hi = max(chain.E1[1], chain.E2[1])
    return np.where((cl.E.values > lo) & (cl.E.values < hi))[0]


def split(store, lib, R=40, n_inject=1500, seed=1, plateau=None, si32=None, truth=None, log=print, templates=None):
    """si32: (rate /kg-day, error) of 32Si to hold fixed (its pairs pass these cuts). Returns a summary dict."""
    chain = CHAINS["pb210_surface"]
    if float(store.images.nsbin.max()) > 2:
        log("[pb210_depth] column-binned data: the cluster width carries no depth information -> skipped")
        return None
    rowbinned = float(store.images.npbin.max()) > 2
    if rowbinned and not ALLOW_ROWBINNED:
        log("[pb210_depth] row-binned data: depth split disabled (SEQUENCES_DEPTH_ROWBINNED=0) -> skipped")
        return None
    # Row-binned (100x1) data, closures v17-v18: surface and bulk pair shapes differ (the shared shape read bulk -30%), and
    # the fixed 32Si component needs its own shape (with the surface shape 32Si pairs passed as bulk, +1.7 /kg-day). With
    # per-hypothesis shapes and 32Si's own shape the surface rate closes (0.97-1.00) and the bulk upper limit covers in
    # 100% of closures, but at zero bulk the central value reads +0.5-0.9 /kg-day high (factorised model; front-surface
    # and 32Si pairs leak into bulk) -> in row-binned data only the surface rate and the bulk UL are quoted.
    if plateau is None:
        plateau = {k: v for k, v in SR.plateau_per_ccd(store).items() if v}
    rng = np.random.default_rng([int(seed), 0xde97])
    live = float(((store.images.re-store.images.rs)/86400).sum())
    im = store.images
    _LIVE.clear(); _LIVE.update(live=((im.re-im.rs)/86400).groupby(im.ccd).sum().to_dict(),
                                mode=im.groupby("ccd").apply(lambda d: (int(d.npbin.iloc[0]), int(d.nsbin.iloc[0]))).to_dict())
    P = SR.prepare(store, _pool(store, chain)); A, B = SR.select(P, chain)
    fwd = SR.apply_cuts(SR.find_pairs(P, A, B, chain), chain)
    bkg = SR.background(P, A, B, chain, R=R, seed=seed)
    steps = [("Pb210", None), ("Bi210", 5.012)]
    if FACES:
        sig_f, f_f, eps_f = _inject(store, steps, "front", n_inject, lib, rng, chain, plateau)
        sig_k, f_k, eps_k = _inject(store, steps, "back", n_inject, lib, rng, chain, plateau)
        sig_s = pd.concat([sig_f, sig_k], ignore_index=True); f_s = np.r_[f_f, f_k]; eps_s = 0.5*(eps_f+eps_k)
    else:
        sig_s, f_s, eps_s = _inject(store, steps, "surface", n_inject, lib, rng, chain, plateau)
    sig_b, f_b, eps_b = _inject(store, steps, "bulk", n_inject, lib, rng, chain, plateau)
    if templates:                     # diagnostics: externally supplied signal templates {"surface"|"bulk": (df, fsx)}
        if "surface" in templates: sig_s, f_s = templates["surface"]
        if "bulk" in templates: sig_b, f_b = templates["bulk"]
    M_s = SR.Model(chain, bkg["pooled"], sig_s); M_b = SR.Model(chain, bkg["pooled"], sig_b)
    h_s, h_b = _hcond(f_s, sig_s.E1.values.astype(float)), _hcond(f_b, sig_b.E1.values.astype(float))
    h_c = _hcond(_fsx(store, bkg["pooled"].ia.values), bkg["pooled"].E1.values.astype(float)) if len(bkg["pooled"]) else _hist(np.zeros(0))
    n = len(fwd)
    if n:
        x = _fsx(store, fwd.ia.values)
        _, pc = M_s.dens(fwd); ps_s = _sdens(M_s, fwd); ps_b = _sdens(M_b, fwd)
        if SHARED_SHAPE and not rowbinned:   # same delay/distance/energy shape for surface and bulk: only the width separates them
            ps_b = ps_s
        e1 = fwd.E1.values.astype(float)
        ds, db, dc = ps_s*_lcond(h_s, x, e1), ps_b*_lcond(h_b, x, e1), pc*_lcond(h_c, x, e1)
        CE = dict(M_s.edges); CE["fsx"] = FSX_EDGES[:-2]
        cop = (lambda smp, fs: _Copula(smp, fs, CE)(fwd, x)) if COPULA else (lambda smp, fs: 1.0)
        if COPULA:
            ds = ds*cop(sig_s, f_s); db = db*cop(sig_b, f_b)
            dc = dc*cop(bkg["pooled"], _fsx(store, bkg["pooled"].ia.values))
        if FACES:
            dfr = _sdens(SR.Model(chain, bkg["pooled"], sig_f), fwd)*_lcond(_hcond(f_f, sig_f.E1.values.astype(float)), x, e1)*cop(sig_f, f_f)
            dbk = _sdens(SR.Model(chain, bkg["pooled"], sig_k), fwd)*_lcond(_hcond(f_k, sig_k.E1.values.astype(float)), x, e1)*cop(sig_k, f_k)
    else:
        ds = db = dc = dfr = dbk = np.zeros(0)
    X = 0.0; dx = np.zeros(n); eps_si = None
    if si32 is not None and si32[0] > 0:                             # 32Si pairs in these cuts, fixed at the measured rate
        sig_si, f_si, eps_si = _inject(store, [("Si32", None), ("P32", 14.268)], "bulk", n_inject, lib, rng, chain, plateau)
        if templates and "si32" in templates:
            sig_si, f_si = templates["si32"]
        X = si32[0]*eps_si*live*lib.geo.mass_kg
        if n:
            if SI_SHAPE == "own" or rowbinned:                                     # 32Si pairs have bulk-like distance/energy shapes
                M_si = SR.Model(chain, bkg["pooled"], sig_si); ps_si = _sdens(M_si, fwd)
            else:
                ps_si = ps_s
            dx = ps_si*_lcond(_hcond(f_si, sig_si.E1.values.astype(float)), x, fwd.E1.values.astype(float))
            if COPULA:
                CE2 = dict(M_s.edges); CE2["fsx"] = FSX_EDGES[:-2]; dx = dx*_Copula(sig_si, f_si, CE2)(fwd, x)
    sB = max(np.hypot(SR.B_REL_SYS*bkg["B"], bkg["B_sd"]/np.sqrt(max(R, 1))), 1e-3); B0 = bkg["B"]

    def surf(p):
        return p[0]*((1-p[3])*dfr+p[3]*dbk) if FACES else p[0]*ds

    sif = SI_FLOAT and X > 0 and si32 is not None and si32[0] > 0
    sX = max(X*si32[1]/si32[0], 1e-3) if sif else 0.0

    def nll(p):
        Ss, Sb, Bc = p[:3]; Xv = p[-1] if sif else X
        lam = surf(p)+Sb*db+Bc*dc+Xv*dx
        return (Ss+Sb+Bc+Xv)-np.sum(np.log(lam+1e-300))+0.5*((Bc-B0)/sB)**2+(0.5*((Xv-X)/sX)**2 if sif else 0.0)

    tail_b = [(0.0, X+6*sX+n)] if sif else []; tail_p = [X] if sif else []
    phi_eq = eps_k/max(eps_f+eps_k, 1e-9) if FACES else None          # back share of surface pairs at equal activity per face
    phi_b = [(phi_eq, phi_eq) if FACES_PHI == "eq" else (0.0, 1.0)] if FACES else []
    bnds = [(0, None), (0, None), (max(B0-6*sB, 1e-6), B0+6*sB+n)] + phi_b + tail_b
    p_init = [max(n-B0-X, 1)*0.5, max(n-B0-X, 1)*0.5, max(B0, 1e-3)] + ([0.5] if FACES else []) + tail_p
    best = min((minimize(nll, p_init[:3]+[ph]+tail_p if FACES else p_init, bounds=bnds, method="L-BFGS-B") for ph in (((phi_eq,) if FACES_PHI == "eq" else (0.2, 0.5, 0.8)) if FACES else (None,))),
               key=lambda r: r.fun)
    L0 = best.fun; Ss_h, Sb_h, Bc_h = best.x[:3]; phi = float(best.x[3]) if FACES else None
    if FACES:                                    # surface pairs -> per-face-average rate with each face's efficiency
        eps_s = 1.0/((1-phi)/max(eps_f, 1e-9)+phi/max(eps_k, 1e-9))

    def profile(k):
        top = max(3*max(n-B0, 0)+10*np.sqrt(B0+1)+10, 20)
        grid = np.unique(np.r_[np.linspace(0, top/10, 101), np.linspace(0, top, 161), best.x[k]]); out = []; p0 = list(best.x)
        for g in grid:
            b2 = list(bnds); b2[k] = (g, g); p0[k] = g
            r = minimize(nll, p0, bounds=b2, method="L-BFGS-B"); p0 = list(r.x); out.append(r.fun)
        d2 = 2*(np.array(out)-L0); kb = int(np.argmin(d2)); d2 = d2-d2[kb]

        def cross(lvl, right):            # first crossing of lvl away from the minimum, linearly interpolated
            idx = range(kb+1, len(grid)) if right else range(kb-1, -1, -1)
            prev = kb
            for j in idx:
                if d2[j] > lvl:
                    f = (lvl-d2[prev])/max(d2[j]-d2[prev], 1e-12); return float(grid[prev]+f*(grid[j]-grid[prev]))
                prev = j
            return float(grid[-1] if right else grid[0])
        lo, hi, ul = cross(3.84, False), cross(3.84, True), cross(2.71, True)
        if _os.environ.get("SEQUENCES_DEPTH_DEBUG", "0") == "1":
            log(f"[pb210_depth] profile {k}: grid {np.round(grid[:40:3], 1).tolist()} d2 {np.round(d2[:40:3], 2).tolist()}")
        return (lo, hi), ul, float(np.sqrt(max(d2[0], 0)))
    ci_s, ul_s, Z_s = profile(0); ci_b, ul_b, Z_b = profile(1)
    # systematics, added in quadrature to the statistical intervals: (1) the fixed 32Si count (its rate error);
    # (2) the efficiencies (binomial + response model, chain eps_model_sys; bulk uses the same model systematic)
    dS = np.zeros(2)
    if X > 0 and si32 is not None and si32[1] > 0 and not sif:     # (floating 32Si: its error is already in the likelihood)
        Xe = X*si32[1]/si32[0]; fits = []
        for Xv in (X+Xe, max(X-Xe, 0.0)):
            def nll_x(p, Xv=Xv):
                Ss, Sb, Bc = p[:3]; lam = surf(p)+Sb*db+Bc*dc+Xv*dx
                return (Ss+Sb+Bc+Xv)-np.sum(np.log(lam+1e-300))+0.5*((Bc-B0)/sB)**2
            fits.append(minimize(nll_x, best.x, bounds=bnds, method="L-BFGS-B").x)
        dS = 0.5*np.abs(fits[0][:2]-fits[1][:2])
    msys = getattr(chain, "eps_model_sys", 0.0)
    er = [np.hypot(np.sqrt(max(1-e, 0)/max(e*n_inject, 1)), msys) for e in (eps_s, eps_b)]

    def widen(c, ci, ul, k):
        el = np.hypot(np.hypot(c-ci[0], 1.96*dS[k]), 1.96*er[k]*c); eh = np.hypot(np.hypot(ci[1]-c, 1.96*dS[k]), 1.96*er[k]*c)
        return (max(c-el, 0.0), c+eh), ul+1.64*np.hypot(dS[k], er[k]*ul)
    ci_s, ul_s = widen(Ss_h, ci_s, ul_s, 0); ci_b, ul_b = widen(Sb_h, ci_b, ul_b, 1)
    k_s = eps_s*live*2*lib.geo.area_cm2*NBQ; k_b = eps_b*live*lib.geo.mass_kg
    out = dict(chain="pb210_depth", n_candidates=n, B=B0, B_fit=float(Bc_h), X_si32=X, eps_surface=eps_s, eps_bulk=eps_b,
               S_surface=float(Ss_h), S_bulk=float(Sb_h), X_si32_fit=float(best.x[-1]) if sif else None,
               surface=dict(rate=Ss_h/k_s, rate_ci95=[ci_s[0]/k_s, ci_s[1]/k_s], rate_ul95=ul_s/k_s, Z=Z_s, unit="nBq/cm^2 per face"),
               bulk=dict(rate=Sb_h/k_b, rate_ci95=[ci_b[0]/k_b, ci_b[1]/k_b], rate_ul95=ul_b/k_b, Z=Z_b, unit="per kg-day"),
               faces=(dict(front_fraction=phi, eps_front=eps_f, eps_back=eps_k,
                           front_rate=Ss_h*(1-phi)/(eps_f*live*lib.geo.area_cm2*NBQ) if eps_f else None,
                           back_rate=Ss_h*phi/(eps_k*live*lib.geo.area_cm2*NBQ) if eps_k else None) if FACES else None),
               fsx_median=dict(surface=float(np.median(f_s)) if len(f_s) else None, bulk=float(np.median(f_b)) if len(f_b) else None),
               live_ccd_days=live, rowbinned=rowbinned, bulk_central_validated=not rowbinned)
    if rowbinned:
        out["bulk"]["note"] = ("row-binned: only the upper limit is validated. Closures v19/v20 (480 data sets): surface and 32Si pairs "
                               "leak into bulk, fit ~ 0.10 + 0.94*bulk + 0.0068*surface[nBq/cm2] + 0.021*Si32[/kg-day]; UL covers "
                               "in 100%; surface rate validated (0.96-1.02)")
    if _os.environ.get("SEQUENCES_DEPTH_DEBUG", "0") == "1" and n:      # per-candidate component shares (diagnostics)
        pf = list(best.x); lam = surf(pf)+pf[1]*db+pf[2]*dc+(pf[-1] if sif else X)*dx+1e-300
        out["debug"] = dict(ia=fwd.ia.values.astype(int).tolist(), ib=fwd.ib.values.astype(int).tolist(), fsx=x.tolist(),
                            w_surface=(surf(pf)/lam).tolist(), w_bulk=(pf[1]*db/lam).tolist(), w_chance=(pf[2]*dc/lam).tolist(),
                            w_si32=(X*dx/lam).tolist())
    if _os.environ.get("SEQUENCES_DEPTH_KEEP", "0") == "1":          # diagnostics: keep the fitted model objects
        out["_keep"] = dict(M_s=M_s, M_b=M_b, M_si=locals().get("M_si"), h_s=h_s, h_b=h_b, h_c=h_c,
                            h_si=_hist(f_si) if X > 0 else None, X=X, B0=B0, sB=sB, fit=list(best.x), n=n)
    if truth is not None:
        kr = {}
        for kind, md in (("pb210_surface", "surface"), ("pb210_bulk", "bulk")):
            tp = truth[(truth.kind == kind) & (truth.step == 0)]
            nl = int(tp.live.sum()) if len(tp) else 0
            kr[md] = nl/(live*(2*lib.geo.area_cm2*NBQ if md == "surface" else lib.geo.mass_kg))
        out["realized"] = kr
    if rowbinned:
        log(f"[pb210_depth] row-binned: surface rate and bulk upper limit {out['bulk']['rate_ul95']:.3g} /kg-day only")
    log(f"[pb210_depth] {n} candidates, B {B0:.1f}: surface {out['surface']['rate']:.3g} nBq/cm^2 "
        f"(95% {out['surface']['rate_ci95'][0]:.3g}-{out['surface']['rate_ci95'][1]:.3g}), bulk {out['bulk']['rate']:.3g} /kg-day "
        f"(95% {out['bulk']['rate_ci95'][0]:.3g}-{out['bulk']['rate_ci95'][1]:.3g})")
    return out
