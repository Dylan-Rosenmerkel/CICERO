"""numba kernels for the pair search and the cluster end points (same results as the pure-Python reference versions
search.find_pairs_py / search.endpoints_py; checked by tests in docs/SEQUENCES_VALIDATION).

find_pairs: per CCD a CSR grid over (row bin, column/BW) cells holding the second clusters' boxes; every first cluster
scans the cells of its box widened by dmax, keeps second clusters in the time window, and computes the end-point
distance and the pixel overlap (merge of the sorted pixel keys). Profiling (26 CCDs, 10 d, 10x LBC background):
the pandas version spent 90 % of its time in per-element DataFrame look-ups.
"""
import heapq
import numpy as np
import numba as nb

KEYMUL = 65536


@nb.njit(cache=True)
def _overlap(keys, off, i, j, shift):
    a0, a1 = off[i], off[i+1]; b0, b1 = off[j], off[j+1]
    p = a0; q = b0
    while p < a1 and q < b1:
        ka = keys[p]; kb = keys[q]+shift
        if ka == kb:
            return True
        if ka < kb:
            p += 1
        else:
            q += 1
    return False


@nb.njit(cache=True)
def _pairs_ccd(a, b, dyb, dxb, miny, maxy, minx, maxx, e1y, e1x, e2y, e2x, t, keys, off,
               wy, wx, D, ry, rx, tmin, tmax, sign, alpha2, BW):
    nb_ = len(b)
    # grid bounds over the shifted b boxes and the widened a boxes
    r_lo = 1 << 40; r_hi = -(1 << 40); c_lo = 1 << 40; c_hi = -(1 << 40)
    for k in range(nb_):
        j = b[k]
        r0 = miny[j]+dyb[k]; r1 = maxy[j]+dyb[k]
        c0 = (minx[j]+dxb[k])//BW; c1 = (maxx[j]+dxb[k])//BW
        if r0 < r_lo: r_lo = r0
        if r1 > r_hi: r_hi = r1
        if c0 < c_lo: c_lo = c0
        if c1 > c_hi: c_hi = c1
    nr = r_hi-r_lo+1; ncol = c_hi-c_lo+1
    cnt = np.zeros(nr*ncol+1, np.int64)
    for k in range(nb_):
        j = b[k]
        for r in range(miny[j]+dyb[k], maxy[j]+dyb[k]+1):
            for c in range((minx[j]+dxb[k])//BW, (maxx[j]+dxb[k])//BW+1):
                cnt[(r-r_lo)*ncol+(c-c_lo)+1] += 1
    for q in range(1, len(cnt)):
        cnt[q] += cnt[q-1]
    fill = cnt[:-1].copy(); ent = np.empty(cnt[-1], np.int64)
    for k in range(nb_):
        j = b[k]
        for r in range(miny[j]+dyb[k], maxy[j]+dyb[k]+1):
            for c in range((minx[j]+dxb[k])//BW, (maxx[j]+dxb[k])//BW+1):
                cell = (r-r_lo)*ncol+(c-c_lo); ent[fill[cell]] = k; fill[cell] += 1
    stamp = np.full(nb_, -1, np.int64)
    cap = 1024; n = 0
    oi = np.empty(cap, np.int64); oj = np.empty(cap, np.int64); odt = np.empty(cap); od = np.empty(cap); oo = np.empty(cap, np.bool_)
    for ii in range(len(a)):
        i = a[ii]; ti = t[i]
        ra = max(miny[i]-ry, r_lo); rb = min(maxy[i]+ry, r_hi)
        ca = max((minx[i]-rx)//BW, c_lo); cb = min((maxx[i]+rx)//BW, c_hi)
        for r in range(ra, rb+1):
            for c in range(ca, cb+1):
                cell = (r-r_lo)*ncol+(c-c_lo)
                for q in range(cnt[cell], cnt[cell+1]):
                    k = ent[q]
                    if stamp[k] == ii:
                        continue
                    stamp[k] = ii
                    j = b[k]; dt = sign*(t[j]-ti)
                    if not (tmin < dt < tmax):
                        continue
                    sy = dyb[k]; sx = dxb[k]
                    if alpha2:
                        y0 = miny[j]+sy; y1 = maxy[j]+sy; x0 = minx[j]+sx; x1 = maxx[j]+sx
                        d = 1e300
                        for e in range(2):
                            py = e1y[i] if e == 0 else e2y[i]; px = e1x[i] if e == 0 else e2x[i]
                            ddx = max(max(x0-px, 0), px-x1)*wx; ddy = max(max(y0-py, 0), py-y1)*wy
                            v = np.sqrt(ddx*ddx+ddy*ddy)
                            if v < d: d = v
                    else:
                        d = 1e300
                        for e in range(2):
                            py = e1y[i] if e == 0 else e2y[i]; px = e1x[i] if e == 0 else e2x[i]
                            for f in range(2):
                                qy = (e1y[j] if f == 0 else e2y[j])+sy; qx = (e1x[j] if f == 0 else e2x[j])+sx
                                ddx = (px-qx)*wx; ddy = (py-qy)*wy
                                v = np.sqrt(ddx*ddx+ddy*ddy)
                                if v < d: d = v
                    ovl = _overlap(keys, off, i, j, sy*KEYMUL+sx)
                    if d <= max(D, 20.0) or ovl:
                        if n == cap:
                            cap *= 2
                            oi2 = np.empty(cap, np.int64); oi2[:n] = oi; oi = oi2
                            oj2 = np.empty(cap, np.int64); oj2[:n] = oj; oj = oj2
                            a2 = np.empty(cap); a2[:n] = odt; odt = a2
                            d2 = np.empty(cap); d2[:n] = od; od = d2
                            o2 = np.empty(cap, np.bool_); o2[:n] = oo; oo = o2
                        oi[n] = i; oj[n] = j; odt[n] = dt; od[n] = d; oo[n] = ovl; n += 1
    return oi[:n], oj[:n], odt[:n], od[:n], oo[:n]


_CACHE = {}


def arrays(P):
    """Positional numpy views of P, cached per DataFrame object (weak reference; rebuilt if its index changes).
    Not kept in P.attrs: pandas deep-copies attrs on most operations."""
    import weakref
    key = (len(P), int(P.index[0]) if len(P) else -1, int(P.index[-1]) if len(P) else -1)
    hit = _CACHE.get(id(P))
    if hit is not None and hit[0]() is P and hit[1]["key"] == key:
        return hit[1]
    lens = np.array([len(k) for k in P["keys"].values], np.int64)
    off = np.zeros(len(P)+1, np.int64); off[1:] = np.cumsum(lens)
    keys = np.concatenate(list(P["keys"].values)).astype(np.int64) if len(P) else np.zeros(0, np.int64)
    c = dict(key=key, pos=pd_index_pos(P.index), keys=keys, off=off,
             **{k: P[k].values.astype(np.int64) for k in ("miny", "maxy", "minx", "maxx", "e1y", "e1x", "e2y", "e2x")},
             t=P.t.values.astype(np.float64), E=P.E.values.astype(np.float64), w=P.w.values.astype(np.float64),
             ccd=P.ccd.values, npbin=P.npbin.values.astype(np.float64), nsbin=np.asarray(P.nsbin.values, np.float64))
    for k_ in [k_ for k_, v in _CACHE.items() if v[0]() is None]:
        del _CACHE[k_]
    _CACHE[id(P)] = (weakref.ref(P), c)
    return c


def pd_index_pos(index):
    """label -> position map as a dense array when the labels are small non-negative ints."""
    lab = np.asarray(index, np.int64)
    m = np.full(lab.max()+1 if len(lab) else 1, -1, np.int64); m[lab] = np.arange(len(lab)); return m


def find_pairs(P, A, B, chain, sign=+1, shiftB=None, BW=64):
    import pandas as pd
    cols = ["ccd", "ia", "ib", "dt", "d", "ovl", "E1", "E2", "w1"]
    if not len(A) or not len(B):
        return pd.DataFrame(columns=cols)
    c = arrays(P); pos = c["pos"]
    pa = pos[np.asarray(A, np.int64)]; pb = pos[np.asarray(B, np.int64)]
    ccd = c["ccd"]; D = float(chain.dmax)
    dyall = np.zeros(len(B), np.int64) if shiftB is None else np.asarray(shiftB[0], np.int64)
    dxall = np.zeros(len(B), np.int64) if shiftB is None else np.asarray(shiftB[1], np.int64)
    ca = ccd[pa]; cb = ccd[pb]; out = []
    for g in np.intersect1d(np.unique(ca), np.unique(cb)):
        a = pa[ca == g]; mb = cb == g; b = pb[mb]
        wy, wx = float(c["npbin"][a[0]]), float(c["nsbin"][a[0]])
        ry, rx = int(D//wy), int(np.ceil(D/wx))
        oi, oj, odt, od, oo = _pairs_ccd(a, b, dyall[mb], dxall[mb], c["miny"], c["maxy"], c["minx"], c["maxx"],
                                         c["e1y"], c["e1x"], c["e2y"], c["e2x"], c["t"], c["keys"], c["off"],
                                         wy, wx, D, ry, rx, float(chain.tmin_d), float(chain.tmax_d), float(sign),
                                         chain.second_kind == "alpha", BW)
        if len(oi):
            out.append(pd.DataFrame(dict(ccd=g, ia=P.index.values[oi], ib=P.index.values[oj], dt=odt, d=od, ovl=oo,
                                         E1=c["E"][oi], E2=c["E"][oj], w1=c["w"][oi])))
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------- end points (geodesic over the pixels)
@nb.njit(cache=True)
def _far(src, ys, xs, grid, y0, x0, H, W, wrow, wcol):
    # Dijkstra over the 8-connected pixels; ties resolved like the reference (first discovered pixel wins), the heap
    # orders equal distances by pixel index = (y, x) order, as the reference's (d, (y, x)) tuples do
    n = len(ys); dist = np.full(n, 1e300); found = np.full(n, -1, np.int64)
    dist[src] = 0.0; found[src] = 0; nf = 1
    h = [(0.0, src)]
    while len(h):
        d, u = heapq.heappop(h)
        if d > dist[u]:
            continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy = ys[u]+dy-y0; xx = xs[u]+dx-x0
                if yy < 0 or yy >= H or xx < 0 or xx >= W:
                    continue
                v = grid[yy, xx]
                if v < 0:
                    continue
                nd = d+np.sqrt((dx*wcol)**2+(dy*wrow)**2)
                if nd < dist[v]:
                    if found[v] < 0:
                        found[v] = nf; nf += 1
                    dist[v] = nd; heapq.heappush(h, (nd, v))
    best = src; bd = -1.0; bo = 1 << 62
    for k in range(n):
        if found[k] < 0:
            continue
        if dist[k] > bd or (dist[k] == bd and found[k] < bo):
            bd = dist[k]; best = k; bo = found[k]
    return best


@nb.njit(cache=True)
def _endpoints(py, px, pe, wrow, wcol):
    # unique pixels, sorted by (y, x) so ties resolve deterministically
    n0 = len(py); key = py*KEYMUL+px; o = np.argsort(key, kind="mergesort")
    ys = np.empty(n0, np.int64); xs = np.empty(n0, np.int64); m = 0; last = -(1 << 62)
    for q in range(n0):
        k = key[o[q]]
        if k != last:
            ys[m] = py[o[q]]; xs[m] = px[o[q]]; m += 1; last = k
    ys = ys[:m]; xs = xs[:m]
    y0 = ys.min(); x0 = xs.min(); H = ys.max()-y0+1; W = xs.max()-x0+1
    grid = np.full((H, W), -1, np.int64)
    for k in range(m):
        grid[ys[k]-y0, xs[k]-x0] = k
    kmax = np.argmax(pe); s = grid[py[kmax]-y0, px[kmax]-x0]
    e1 = _far(s, ys, xs, grid, y0, x0, H, W, wrow, wcol)
    e2 = _far(e1, ys, xs, grid, y0, x0, H, W, wrow, wcol)
    return ys[e1], xs[e1], ys[e2], xs[e2]


def endpoints(py, px, pe, wrow, wcol=1.0):
    if not len(py):
        return (0, 0), (0, 0)
    a, b, c, d = _endpoints(np.asarray(py, np.int64), np.asarray(px, np.int64), np.asarray(pe, np.float64), float(wrow), float(wcol))
    return (int(a), int(b)), (int(c), int(d))
