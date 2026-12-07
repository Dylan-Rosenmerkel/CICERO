"""Catalogue-level injection of decay series into a Store (real or simulated data).

inject_series places a decay series (e.g. Si32 -> P32, or Pb210 -> Bi210 -> Po210) at one 3D vertex: step k+1 follows
step k after an exponential delay with step k+1's half-life. A step becomes a cluster if it falls inside a live image of
that CCD and leaves pixels; the cluster is built like the reconstruction does: pixels from the track library (row binning
npbin), catalogue coordinates (column = active column + col0, row = row bin + row0), saturation (plateau with spill along
the serial register for row-binned readout), pixel threshold, and merging with an existing cluster it overlaps.
Validated against full raw-image injection + CICERO on LBC data (track reconstruction 99 %, see docs/SEQUENCES.md).

Uses:  efficiency(...)   efficiency and signal templates of a chain on a given data set (real timeline, real background)
       simulate.py       synthetic data sets with known true rates
"""
import numpy as np
import pandas as pd

from . import mc as MC
from .store import Store

KEV_PER_E = MC.EV_PER_E*1e-3
DEAD_UM = 1.5                     # surface dead layer for alpha energy loss (DM_target_mats PCC variants: 1.5-3.3 um)
from .alphas import ALPHA_E
import os as _os
# An injected cluster joins an existing cluster of the same image when any of its pixels lies within MERGE_DIL
# (binned) pixels of that cluster's catalogue pixels (which include the reconstruction's halo): CICERO merges touching
# deposits. Without this the catalogue-level model overestimated pair efficiencies in busy images (production Image_6:
# 21 % of injected decays merged with real charge in the raw-level test; see docs/SEQUENCES_VALIDATION).
MERGE_DIL = int(_os.environ.get("SEQUENCES_MERGE_DIL", "1"))


def merge_hits(km, py, px, dil=None):
    """Existing cluster rows touched by pixels (py, px): km maps (row, col) -> cluster row for one image."""
    dil = MERGE_DIL if dil is None else dil
    hit = set()
    for y, x in zip(py.tolist(), px.tolist()):
        for dy in range(-dil, dil+1):
            for dx in range(-dil, dil+1):
                j = km.get((y+dy, x+dx))
                if j is not None:
                    hit.add(j)
    return hit


def make_cluster(pix, plateau_keV=None, npbin=1, thr_e=27.0, nsbin=1):
    if plateau_keV:
        pix = MC.saturate(pix, plateau_keV/KEV_PER_E, spill="row" if (npbin > 1 or nsbin > 1) else None)
    pix = {k: v for k, v in pix.items() if v >= thr_e}
    if not pix:
        return None
    k = np.array(list(pix.keys())); q = np.array(list(pix.values()))*KEV_PER_E
    x = float(np.sum(k[:, 1]*q)/q.sum()); y = float(np.sum(k[:, 0]*q)/q.sum())
    fsx = float(np.sqrt(max(np.sum(q*(k[:, 1]-x)**2)/q.sum(), 0)))
    return dict(py=k[:, 0].astype(np.int32), px=k[:, 1].astype(np.int32), pe=q.astype(np.float32),
                E=float(q.sum()), npix=len(q), x=x, y=y, fsx=fsx)


def _live(images):
    lv = {}
    for ccd, g in images.groupby("ccd"):
        g = g.sort_values("rs"); lv[ccd] = (g.rs.values/86400, g.re.values/86400, g.iid.values)
    return lv


def _image_at(lv, ccd, t):
    rs, re, iid = lv[ccd]; k = np.searchsorted(rs, t)-1
    return int(iid[k]) if k >= 0 and t <= re[k] else None


def inject_series(store, steps, n, lib, rng, mode="bulk", live_only=True, pre_days=0.0, col0=9, row0=1,
                  plateau=None, thr_e=27.0, ccds=None, thr_scale=1.0):
    """steps: [(isotope, half_life_d or None for the first)], e.g. [("Si32", None), ("P32", 14.268)].
    n series; live_only: first step drawn uniformly in live time (efficiency studies); else uniformly in
    [first image - pre_days, last image] (true-rate simulation). Returns (new Store, truth DataFrame)."""
    geo = lib.geo; lv = _live(store.images)
    ccds = list(lv) if ccds is None else ccds
    live = np.array([np.sum(lv[c][1]-lv[c][0]) for c in ccds])
    npb = store.images.groupby("ccd").npbin.first().to_dict()     # one readout mode per ccd key (store.split_by_mode)
    nsb = store.images.groupby("ccd").nsbin.first().to_dict()
    nrb = {c: int(np.ceil(geo.nrow/npb[c])) for c in ccds}; ncb = {c: int(np.ceil(geo.ncol/nsb[c])) for c in ccds}
    plateau = plateau or {}
    # pixel threshold of the reconstruction per CCD key (catalogue process_config); thr_e is the fallback
    thr_of = (store.images.groupby("ccd").thr_e.median().to_dict() if "thr_e" in store.images else {})
    cl = store.cl; pix = [store.pixels(i) for i in range(len(cl))]
    rows = cl.drop(columns=["poff", "plen"]).to_dict("records")
    keymap = {}                                                    # (iid, row, col) -> cluster row, built lazily
    def keys_of(iid):
        if iid not in keymap:
            km = {}
            for j in np.where(cl.iid.values == iid)[0]:
                for y, x in zip(pix[j][0], pix[j][1]):
                    km[(int(y), int(x))] = j
            keymap[iid] = km
        return keymap[iid]
    truth = []
    for s in range(n):
        if live_only:
            c = ccds[rng.choice(len(ccds), p=live/live.sum())]; rs, re, _ = lv[c]
            k = rng.choice(len(rs), p=(re-rs)/(re-rs).sum()); t = rs[k]+rng.random()*(re[k]-rs[k])
        else:
            c = ccds[int(rng.integers(len(ccds)))]; rs, re, _ = lv[c]
            t = rng.uniform(rs.min()-pre_days, re.max())
        md = mode if mode in ("bulk", "front", "back") else ("front" if rng.random() < 0.5 else "back")
        x = rng.uniform(0, geo.ncol); y = rng.uniform(0, geo.nrow)
        for k_step, (iso, hl) in enumerate(steps):
            if hl is not None:
                t = t+rng.exponential(hl/np.log(2))
            iid = _image_at(lv, c, t)
            rec = dict(series=s, step=k_step, iso=iso, ccd=c, t=t, mode=md, live=iid is not None, row=-1)
            if iid is not None:
                if iso in ALPHA_E or iso.startswith("alpha:"):
                    E = ALPHA_E[iso] if iso in ALPHA_E else float(iso.split(":")[1])
                    if md != "bulk":                              # surface: half go out; dead-layer loss ~ d/cos(theta)
                        cth = rng.random()
                        E = -1 if rng.random() < 0.5 else E-0.14*DEAD_UM/max(cth, 0.05)
                    p = {} if E <= 0.3 else MC.alpha_pixels(E, x, y, md, rng, geo, npb[c], nsb[c])
                else:
                    p = lib.place(iso, md, x, y, npb[c], rng, nsb[c])
                p = {(r+row0, cc+col0): q for (r, cc), q in p.items() if 0 <= r < nrb[c] and 0 <= cc < ncb[c]}
                t_ = thr_of.get(c); t_ = (thr_e if (t_ is None or not np.isfinite(t_)) else t_)*thr_scale
                cc_ = make_cluster(p, plateau.get(c), npb[c], t_, nsb[c])
                if cc_ is not None:
                    km = keys_of(iid); hit = merge_hits(km, cc_["py"], cc_["px"])
                    if hit:                                        # touches an existing cluster: merge into it
                        j = min(hit); py, px, pe = pix[j]
                        pix[j] = (np.r_[py, cc_["py"]], np.r_[px, cc_["px"]], np.r_[pe, cc_["pe"]])
                        rows[j]["E"] = float(rows[j]["E"]+cc_["E"]); rows[j]["npix"] = int(rows[j]["npix"]+cc_["npix"])
                        for kk in zip(cc_["py"].tolist(), cc_["px"].tolist()):
                            keymap[iid][kk] = j
                        rec["row"] = j; rec["merged"] = True
                    else:
                        j = len(rows)
                        im = store.images.set_index("iid").loc[iid]
                        rows.append(dict(iid=iid, E=cc_["E"], npix=cc_["npix"], x=cc_["x"], y=cc_["y"], fsx=cc_["fsx"],
                                         ccd=c, rs=im.rs, re=im.re, npbin=npb[c], nsbin=nsb[c], t=(im.rs+im.re)/2/86400))
                        pix.append((cc_["py"], cc_["px"], cc_["pe"]))
                        for kk in zip(cc_["py"].tolist(), cc_["px"].tolist()):
                            keymap[iid][kk] = j
                        rec["row"] = j
            truth.append(rec)
    new = pd.DataFrame(rows)
    for col in ("poff", "plen"):
        if col in new:
            new = new.drop(columns=col)
    return Store.from_frames(store.images, new, pix, store.meta), pd.DataFrame(truth)


def recovered(cands, truth, k_first=0, k_second=None, any_earlier=False):
    """Truth pairs present in the candidate table (ia, ib = cluster rows): step k_first -> k_second (default k_first+1);
    any_earlier: any earlier step of the same series may be the first cluster (e.g. 210Pb or 210Bi before the alpha)."""
    t = truth.pivot_table(index="series", columns="step", values="row", aggfunc="first")
    k_second = k_first+1 if k_second is None else k_second
    if k_second not in t:
        return pd.Series(np.zeros(len(cands), bool), index=cands.index), 0
    firsts = list(range(k_second)) if any_earlier else [k_first]
    pairs = set()
    for _, r in t.iterrows():
        b = r.get(k_second)
        if b is None or not b >= 0:
            continue
        for k in firsts:
            a = r.get(k)
            if a is not None and a >= 0:
                pairs.add((int(a), int(b)))
    nrec = len({b for _, b in pairs})
    if not len(cands):
        return pd.Series(dtype=bool), nrec
    hit = np.array([(int(a), int(b)) in pairs for a, b in zip(cands.ia, cands.ib)])
    return pd.Series(hit, index=cands.index), nrec
