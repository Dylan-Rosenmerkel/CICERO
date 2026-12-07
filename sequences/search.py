"""Same-place, delayed decay-sequence search on a cluster Store (DAMIC 2015 sec. 4 method, generalised and scaled up).

Steps
  prepare        end points (geodesic over the cluster's pixels from its brightest pixel; a row-bin step weighs npbin
                 pixels), bounding box, pixel keys, saturated-pixel count, for the clusters a chain can use
  merge_splits   continuous readout (no clear between images): pieces of one deposit in the last row bin of image N
                 and the first row bin of image N+1 are merged (same CCD, |dx| <= 30 columns)
  alpha_mask     alphas: E > 1 MeV and either >= 11 pixels at the CCD's saturation plateau (saturating readout) or a
                 compact cluster (fraction of the bounding box filled >= 0.4, DAMIC 2015 f_pix)
  find_pairs     bucketed (CCD, row bin, column/64) look-up: every first-cluster x later-cluster pair inside the time
                 window whose boxes touch; attributes dt, d (end-point distance), overlap, energies, first-cluster width
  background     the first clusters stay; the later clusters are moved to random places drawn from that CCD's own x-y
                 distribution (row bin from the CCD's distribution, column of a random cluster + U(+-200)), R times ->
                 mu_i (expected chance partners of first cluster i at its place and time) and B = sum mu_i; and the
                 time-reversed search as a cross-check
  fit            extended unbinned likelihood over the candidates, L(S) = exp(-(S+B)) prod (S f_s + B f_b), with
                 f = f(dt) f(d) f(E1) f(E2): background shapes from the randomised candidates, signal shapes from
                 injected pairs (inject.py), f_s(dt) = exp(-lam dt) x f_b(dt) (same live-time structure).
                 Gives S, 68/95 % intervals, significance, and per candidate P(related) = S f_s / (S f_s + B f_b),
                 the likelihood ratio f_s/f_b and the local chance probability 1 - exp(-mu_i).
"""
import heapq
import os
import numpy as np
import pandas as pd

PURE = os.environ.get("SEQUENCES_PURE", "0") == "1"   # 1: pure-Python reference versions (slow; for checks)

BW = 64          # column bucket width


# ---------------------------------------------------------------- per-cluster geometry
def endpoints_py(py, px, pe, wrow, wcol=1.0):
    pts = {(int(y), int(x)) for y, x in zip(py, px)}
    if not pts:
        return (0, 0), (0, 0)

    def far(src):
        dist = {src: 0.0}; h = [(0.0, src)]
        while h:
            d, (y, x) = heapq.heappop(h)
            if d > dist[(y, x)]:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y+dy, x+dx)
                    if (dy or dx) and q in pts:
                        nd = d+np.hypot(dx*wcol, dy*wrow)
                        if nd < dist.get(q, 1e18):
                            dist[q] = nd; heapq.heappush(h, (nd, q))
        return max(dist, key=dist.get)
    k = int(np.argmax(pe)); e1 = far((int(py[k]), int(px[k]))); return e1, far(e1)


def plateau_per_ccd(store, min_clusters=3, flat=5, tol=0.005):
    """Saturation plateau [keV per pixel] per CCD, or None. Saturation shows as a flat top: clusters with >= `flat`
    pixels within `tol` of the cluster's own maximum (an unsaturated charge cloud has one peak). The plateau is the
    median maximum of those clusters; at least `min_clusters` such clusters are needed."""
    out = {}
    big = store.cl[store.cl.E > 300]
    for ccd, g in big.groupby("ccd"):
        tops = []
        for i in g.index:
            pe = store.pixels(i)[2]
            if len(pe) and (pe >= (1-tol)*pe.max()).sum() >= flat:
                tops.append(float(pe.max()))
        out[ccd] = float(np.median(tops)) if len(tops) >= min_clusters else None
    return out


def prepare(store, idx):
    """Arrays for the clusters `idx` (row positions in store.cl)."""
    cl = store.cl; P = {}
    plat = plateau_per_ccd(store)
    rows = []
    # geometry uses only pixels above the reconstruction's pixel threshold: catalogues carry a ring of ~empty halo
    # pixels around each cluster (41 % of the pixels in LBC), which would move end points and boxes
    thr_of = (store.images.set_index("iid").thr_e if "thr_e" in store.images else None)
    keys_list = {}
    for i in idx:
        py, px, pe = store.pixels(i); wrow = float(cl.npbin.iat[i]); wcol = float(cl.nsbin.iat[i]) if "nsbin" in cl else 1.0
        t = thr_of.get(cl.iid.iat[i], np.nan) if thr_of is not None else np.nan
        t_keV = (t if np.isfinite(t) else 1.0)*3.74e-3
        if len(pe) and (pe >= t_keV).any():
            g = pe >= t_keV; py, px, pe = py[g], px[g], pe[g]
        keys_list[i] = np.sort(py.astype(np.int64)*65536+px)
        (a, b), (c, d) = endpoints(py, px, pe, wrow, wcol) if len(py) else ((int(cl.y.iat[i]), int(cl.x.iat[i])),)*2
        pl = plat.get(cl.ccd.iat[i])
        nsat = int((pe >= 0.9*pl).sum()) if (pl and len(pe)) else 0
        if len(py):
            w = px.max()-px.min()+1; h = py.max()-py.min()+1; fpix = len(py)/(w*h)
            box = (py.min(), py.max(), px.min(), px.max())
        else:
            fpix = 0; box = (int(cl.y.iat[i]),)*2+(int(cl.x.iat[i]),)*2
        rows.append((i, a, b, c, d, *box, nsat, fpix))
    P = pd.DataFrame(rows, columns=["i", "e1y", "e1x", "e2y", "e2x", "miny", "maxy", "minx", "maxx", "nsat", "fpix"])
    P = P.set_index("i")
    P["keys"] = [keys_list[i] for i in P.index]
    for k in ("ccd", "t", "E", "x", "y", "npbin", "iid"):
        P[k] = cl.loc[P.index, k].values
    P["nsbin"] = cl.loc[P.index, "nsbin"].values if "nsbin" in cl else 1
    P["fsx"] = cl.loc[P.index, "fsx"].values.astype(float) if "fsx" in cl else np.nan
    P["w"] = P.maxx-P.minx
    return P


def alpha_mask(P, max_extent_px=80.0):
    """Alphas, for any binning: E > 1 MeV and either >= 11 pixels at the saturation plateau, or (no saturation) a physical
    extent <= max_extent_px (an electron above 1 MeV has a range > 2 mm = 140 px; an alpha cloud or bloom < ~70 px)."""
    ext = np.hypot((P.maxx-P.minx)*P.nsbin, (P.maxy-P.miny)*P.npbin)
    # unsaturated: compact AND filling its box (DAMIC 2015 f_pix); compact steep electrons above 1 MeV fill ~0.2-0.4
    return (P.E > 1000) & ((P.nsat >= 11) | ((P.nsat == 0) & (ext <= max_extent_px) & (P.fpix >= 0.5)))


# ---------------------------------------------------------------- split merging (continuous readout)
def merge_splits(store, dx_max=30, log=print):
    """Merge pieces split across consecutive images; returns a new Store and the number of merges."""
    from .store import Store
    cl = store.cl; ymax = cl.groupby("ccd").y.max(); ymin = cl.groupby("ccd").y.min()
    bot = cl[cl.y >= cl.ccd.map(ymax)-0.5]; top = cl[cl.y <= cl.ccd.map(ymin)+0.5]
    nxt = {}
    for ccd, g in store.images.sort_values("rs").groupby("ccd"):
        ids, rs, re = g.iid.values, g.rs.values, g.re.values
        for k in range(len(ids)-1):
            if rs[k+1]-re[k] < 120:
                nxt[ids[k]] = ids[k+1]
    topk = {}
    for j, r in top.iterrows():
        topk.setdefault(r.iid, []).append(j)
    pairs = []
    for i, r in bot.iterrows():
        b = nxt.get(r.iid)
        for j in topk.get(b, []):
            if abs(cl.x[j]-r.x) <= dx_max:
                pairs.append((i, j)); break
    if not pairs:
        return store, 0
    drop = {j for _, j in pairs}; merge = dict(pairs)
    rows, pix = [], []
    for i in range(len(cl)):
        if i in drop:
            continue
        r = cl.iloc[i].copy(); py, px, pe = store.pixels(i)
        if i in merge:
            j = merge[i]; py2, px2, pe2 = store.pixels(j)
            r["E"] = cl.E.iat[i]+cl.E.iat[j]; r["npix"] = cl.npix.iat[i]+cl.npix.iat[j]
            py = np.r_[py, py2]; px = np.r_[px, px2]; pe = np.r_[pe, pe2]
        rows.append(r); pix.append((py, px, pe))
    new = pd.DataFrame(rows).drop(columns=["poff", "plen"]).reset_index(drop=True)
    log(f"  merged {len(pairs)} clusters split across consecutive images")
    return Store.from_frames(store.images, new, pix, store.meta), len(pairs)


# ---------------------------------------------------------------- pair finding
def _buckets(P, idx, dy=None, dx=None):
    bk = {}
    for k, i in enumerate(idx):
        sy = 0 if dy is None else dy[k]; sx = 0 if dx is None else dx[k]
        r0, r1 = P.miny.at[i]+sy, P.maxy.at[i]+sy; c0, c1 = (P.minx.at[i]+sx)//BW, (P.maxx.at[i]+sx)//BW
        for r in range(int(r0), int(r1)+1):
            for c in range(int(c0), int(c1)+1):
                bk.setdefault((r, c), []).append(k)
    return bk


def find_pairs_py(P, A, B, chain, sign=+1, shiftB=None):
    """A, B: index arrays (into P) of first / second clusters (one CCD each call is done inside). Returns DataFrame."""
    out = []
    D = chain.dmax
    for ccd in np.intersect1d(P.loc[A, "ccd"].unique(), P.loc[B, "ccd"].unique()):
        a = A[P.loc[A, "ccd"].values == ccd]; b = B[P.loc[B, "ccd"].values == ccd]
        if not len(a) or not len(b):
            continue
        if shiftB is not None:
            m = np.isin(B, b); dyb, dxb = shiftB[0][m], shiftB[1][m]
        else:
            dyb = dxb = None
        bk = _buckets(P, b, dyb, dxb); tb = P.t.loc[b].values
        wy, wx = float(P.npbin.loc[a[0]]), float(P.nsbin.loc[a[0]])
        ry, rx = int(D//wy), int(np.ceil(D/wx))
        for i in a:
            ti = P.t.at[i]; cand = set()
            for r in range(int(P.miny.at[i])-ry, int(P.maxy.at[i])+ry+1):
                for c in range(int((P.minx.at[i]-rx)//BW), int((P.maxx.at[i]+rx)//BW)+1):
                    cand.update(bk.get((r, c), ()))
            for k in cand:
                dt = sign*(tb[k]-ti)
                if not (chain.tmin_d < dt < chain.tmax_d):
                    continue
                j = b[k]; sy = 0 if dyb is None else dyb[k]; sx = 0 if dxb is None else dxb[k]
                ea = [(P.e1y.at[i], P.e1x.at[i]), (P.e2y.at[i], P.e2x.at[i])]
                eb = [(P.e1y.at[j]+sy, P.e1x.at[j]+sx), (P.e2y.at[j]+sy, P.e2x.at[j]+sx)]
                if chain.second_kind == "alpha":        # distance from the beta's ends to the alpha's footprint box
                    y0, y1 = P.miny.at[j]+sy, P.maxy.at[j]+sy; x0, x1 = P.minx.at[j]+sx, P.maxx.at[j]+sx
                    d = min(np.hypot(max(x0-p[1], 0, p[1]-x1)*wx, max(y0-p[0], 0, p[0]-y1)*wy) for p in ea)
                else:                                    # bin-centre distance of the closest ends, physical pixels
                    d = min(np.hypot((p[1]-q[1])*wx, (p[0]-q[0])*wy) for p in ea for q in eb)
                ovl = len(np.intersect1d(P["keys"].at[i], P["keys"].at[j]+sy*65536+sx, assume_unique=False)) > 0
                if d <= max(D, 20) or ovl:
                    out.append((ccd, i, j, dt, d, ovl, P.E.at[i], P.E.at[j], P.w.at[i]))
    return pd.DataFrame(out, columns=["ccd", "ia", "ib", "dt", "d", "ovl", "E1", "E2", "w1"])


def endpoints(py, px, pe, wrow, wcol=1.0):
    """Two ends of the cluster's longest pixel path (numba; endpoints_py is the reference)."""
    if PURE:
        return endpoints_py(py, px, pe, wrow, wcol)
    from .fastpairs import endpoints as _ep
    return _ep(py, px, pe, wrow, wcol)


def find_pairs(P, A, B, chain, sign=+1, shiftB=None):
    """A, B: index arrays (into P) of first / second clusters. numba grid search (find_pairs_py is the reference)."""
    if PURE:
        return find_pairs_py(P, A, B, chain, sign, shiftB)
    from .fastpairs import find_pairs as _fp
    return _fp(P, A, B, chain, sign, shiftB, BW)


def apply_cuts(df, chain, unique=True):
    if not len(df):
        return df
    m = (df.d <= chain.dmax) & (df.w1 <= chain.wmax) & (df.dt > chain.tmin_d) & (df.dt < chain.tmax_d)
    if chain.overlap:
        m &= df.ovl
    df = df[m]
    if unique and getattr(chain, "unique_second", False) and len(df):   # one candidate per second cluster (closest first cluster)
        df = df.sort_values(["d", "dt"], kind="stable").drop_duplicates("ib").sort_index()   # stable: same tie rule as the template
    return df


def select(P, chain):
    al = alpha_mask(P)
    kind = {"beta": ~al, "alpha": al}
    m1 = (kind[chain.first_kind]) & (P.E > chain.E1[0]) & (P.E < chain.E1[1])
    if getattr(chain, "fsx1", None):                    # depth cut on the first cluster (column width; needs nsbin <= 2)
        m1 &= (P.fsx > chain.fsx1[0]) & (P.fsx < chain.fsx1[1])
    A = P.index[m1].values
    B = P.index[(kind[chain.second_kind]) & (P.E > chain.E2[0]) & (P.E < chain.E2[1])].values
    return A, B


def randomize_B(P, B, rng, jit=200, ncol=None):
    """jit: column jitter in physical pixels (converted to column bins)."""
    dy = np.zeros(len(B), int); dx = np.zeros(len(B), int)
    ccds = P.ccd.loc[B].values
    for ccd in np.unique(ccds):
        m = ccds == ccd; idx = B[m]; ry = np.round(P.y.loc[idx].values).astype(int)
        jb = jit/float(P.nsbin.loc[idx[0]])
        ty = rng.choice(ry, m.sum()); tx = P.x.loc[rng.choice(idx, m.sum())].values+rng.uniform(-jb, jb, m.sum())
        lo, hi = P.x.loc[idx].min(), P.x.loc[idx].max()
        w = (P.maxx.loc[idx].values-P.minx.loc[idx].values)/2
        tx = np.clip(tx, lo+w, hi-w)
        dy[m] = ty-ry; dx[m] = np.round(tx-P.x.loc[idx].values).astype(int)
    return dy, dx


def background(P, A, B, chain, R=100, seed=1):
    """Randomised (B moved) candidates passing the cuts: mu_i per first cluster, pooled attributes, B total."""
    rng = np.random.default_rng([int(seed), 0xb6]); pooled = []; mu = pd.Series(0.0, index=A)
    for r in range(R):
        d = apply_cuts(find_pairs(P, A, B, chain, shiftB=randomize_B(P, B, rng)), chain)
        if len(d):
            pooled.append(d.assign(rep=r)); mu = mu.add(d.groupby("ia").size().reindex(A, fill_value=0)/R, fill_value=0)
    pooled = pd.concat(pooled) if pooled else pd.DataFrame(columns=["dt", "d", "E1", "E2", "rep"])
    per = pooled.groupby("rep").size().reindex(range(R), fill_value=0) if len(pooled) else pd.Series(np.zeros(R))
    return dict(B=float(per.mean()), B_sd=float(per.std()), mu=mu, pooled=pooled)


# ---------------------------------------------------------------- likelihood
VARS = ("dt", "d", "lE1", "lE2")


def _feat(df):
    return pd.DataFrame(dict(dt=df.dt.values, d=np.minimum(df.d.values, 30), lE1=np.log10(df.E1.values),
                             lE2=np.log10(df.E2.values)))


def _pdf1(sample, edges, w=None):
    h, _ = np.histogram(sample, edges, weights=w); h = h+0.5          # add-half smoothing
    return h/(h.sum()*np.diff(edges))


class Model:
    """Signal and background densities over (dt, d, log E1, log E2), factorised WITHIN each detector (CCD x readout
    mode) and mixed over detectors: background weighted by the detector's share of chance pairs, signal by its share of
    injected (found) pairs, i.e. its exposure x efficiency. Pooling detectors with different run lengths, rates and
    geometry into one factorised density makes chance pairs of the minority detectors look like signal (LBC null
    tests: Z ~ 5 on signal-free data); per-detector shapes remove that. Detectors with fewer than MIN events use the
    pooled shapes for that component."""
    MIN = 30

    def __init__(self, chain, bkg_pooled, sig_sample):
        self.lam = np.log(2)/chain.half_life_d
        self.edges = dict(dt=np.linspace(chain.tmin_d, chain.tmax_d, 15), d=np.linspace(0, max(chain.dmax, 1)+1e-6, 8),
                          lE1=np.linspace(np.log10(chain.E1[0]), np.log10(chain.E1[1]), 10),
                          lE2=np.linspace(np.log10(chain.E2[0]), np.log10(min(chain.E2[1], 1e4)), 10))
        bp = bkg_pooled if len(bkg_pooled) else pd.DataFrame(columns=["dt", "d", "E1", "E2", "ccd"])
        sp = sig_sample if len(sig_sample) else bp
        self.fb_all = self._shapes(bp); self.fs_all = self._shapes(sp, signal=True, fb=self.fb_all)
        self.fb, self.fs = self.fb_all, self.fs_all                        # kept for plotting / back-compatibility
        self.groups = {}
        nb = len(bp); ns = len(sp)
        keys = set(bp.ccd) if "ccd" in bp and len(bp) else set()
        keys |= set(sp.ccd) if "ccd" in sp and len(sp) else set()
        for g in keys:
            bg = bp[bp.ccd == g] if nb else bp; sg = sp[sp.ccd == g] if ns else sp
            fb = self._shapes(bg) if len(bg) >= self.MIN else self.fb_all
            fs = self._shapes(sg, signal=True, fb=fb) if len(sg) >= self.MIN else self.fs_all
            self.groups[g] = dict(fb=fb, fs=fs, wb=len(bg)/nb if nb else 0.0, ws=len(sg)/ns if ns else 0.0)

    def _shapes(self, df, signal=False, fb=None):
        if not len(df):
            return {v: np.ones(len(self.edges[v])-1)/(self.edges[v][-1]-self.edges[v][0]) for v in VARS}
        f = _feat(df); out = {v: _pdf1(f[v], self.edges[v]) for v in VARS}
        if signal and len(df) < 50 and fb is not None:             # delay shape fallback for small signal samples
            c = 0.5*(self.edges["dt"][1:]+self.edges["dt"][:-1]); x = np.exp(-self.lam*c)*fb["dt"]
            out["dt"] = x/(x.sum()*np.diff(self.edges["dt"]))
        return out

    def _prod(self, shapes, f):
        p = np.ones(len(f))
        for v in VARS:
            k = np.clip(np.searchsorted(self.edges[v], f[v].values)-1, 0, len(self.edges[v])-2)
            p *= shapes[v][k]
        return p

    def dens(self, df):
        f = _feat(df)
        if not self.groups or "ccd" not in df:
            return self._prod(self.fs_all, f), self._prod(self.fb_all, f)
        ps = np.zeros(len(f)); pb = np.zeros(len(f)); ccd = df.ccd.values
        for g in np.unique(ccd):
            m = ccd == g; G = self.groups.get(g)
            if G is None:                                            # detector without chance or injected pairs
                ps[m] = 0.0; pb[m] = self._prod(self.fb_all, f[m])*1e-3; continue
            ps[m] = G["ws"]*self._prod(G["fs"], f[m]); pb[m] = G["wb"]*self._prod(G["fb"], f[m])
        return ps, pb


class CountModel:
    """Shape-free model (every candidate equally signal- or background-like): the fit reduces to the constrained
    counting experiment n ~ Poisson(S + B), B ~ Gauss(B_rand, sigma_B). Used for the rate of one-per-alpha chains
    (210Bi->210Po), whose deduplicated candidate shapes in row-binned data are not reproduced by the injected template
    (closure 0.78 in 100x1 with shapes); the shape model is kept for the per-candidate P_related."""

    def __init__(self, model):
        self.m = model; self.edges, self.fb, self.fs = model.edges, model.fb, model.fs

    def dens(self, df):
        return np.ones(len(df)), np.ones(len(df))


import os as _os
B_REL_SYS = float(_os.environ.get("SEQUENCES_B_REL_SYS", "0.05"))   # model uncertainty of the chance-coincidence expectation (relative)
# (chosen by revalidation: see docs/SEQUENCES_VALIDATION.md)


def fit(cands, model, B, B_sd=0.0, R=100, b_rel_sys=None, fixed=None):
    """Profile-likelihood fit of the signal count S. The background count floats around the randomisation estimate B
    with a Gaussian constraint sigma_B = sqrt((b_rel_sys B)^2 + (B_sd/sqrt(R))^2): holding B fixed makes the fit
    over-confident when the data have more (or fewer) candidates than predicted (LBC: 561 vs 523)."""
    b_rel_sys = B_REL_SYS if b_rel_sys is None else b_rel_sys
    sB = max(np.hypot(b_rel_sys*B, B_sd/np.sqrt(max(R, 1))), 1e-3)
    ps, pb = model.dens(cands) if len(cands) else (np.zeros(0), np.zeros(0))
    n = len(cands)
    # fixed: (X, px) a known number X of correlated pairs from another chain (e.g. 32Si pairs inside the 210Pb selection,
    # X from the separately measured 32Si rate) with their own density px over the candidates
    X, px = (0.0, np.zeros(n)) if fixed is None else (float(fixed[0]), np.asarray(fixed[1], float))

    def nll_b(s, b):
        return (s+b+X)-np.sum(np.log(s*ps+b*pb+X*px+1e-300))+0.5*((b-B)/sB)**2

    def prof(s):
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda b: nll_b(s, b), bounds=(max(B-6*sB, 1e-6), B+6*sB+n), method="bounded")
        return r.fun, r.x
    smax = max(3*max(n-B, 0)+10*np.sqrt(B+1)+10, 20)
    S = np.unique(np.r_[np.linspace(0, smax/10, 201), np.linspace(0, smax, 401)])   # fine near 0: LBC limits are ~2 pairs
    L = np.array([prof(s)[0] for s in S]); ll = -L
    k = int(np.argmax(ll)); Sh = S[k]; d2 = 2*(ll[k]-ll); Bh = prof(Sh)[1]
    def cross(lvl, right):                # first crossing of lvl away from the best fit, linearly interpolated
        prev = k
        for j in (range(k+1, len(S)) if right else range(k-1, -1, -1)):
            if d2[j] > lvl:
                f = (lvl-d2[prev])/max(d2[j]-d2[prev], 1e-12); return float(S[prev]+f*(S[j]-S[prev]))
            prev = j
        return float(S[-1] if right else S[0])

    def interval(lvl):
        return cross(lvl, False), cross(lvl, True)
    ul95 = cross(2.71, True)
    Z = float(np.sqrt(max(d2[0], 0)))
    P = Sh*ps/(Sh*ps+Bh*pb+X*px) if n else np.zeros(0)
    return dict(S=float(Sh), ci68=interval(1.0), ci95=interval(3.84), ul95=ul95, Z=Z, n=n, B=B, B_fit=float(Bh), sigma_B=sB,
                P_related=P, LR=ps/np.maximum(pb, 1e-300), S_grid=S, nll_grid=L-L.min())
