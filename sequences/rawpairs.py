"""Raw-level PAIR test of the catalogue-level shortcut, per binning.

  inject  : parent decay in image k, daughter at the same vertex in image k+1 (same CCD), real images of any binning
            (same charge, gain, saturation handling as rawinject); truth with each decay's pixel map.
  compare : RAW   = injected images reconstructed by CICERO -> store -> tool pair search -> fraction of pairs found
            MODEL = the same pixel maps added as catalogue-level clusters (inject.make_cluster) to the store of the
                    ORIGINAL images reconstructed by CICERO -> same search -> fraction found
  usage   : python -m sequences.rawpairs inject LIST OUT --chains si32,pb210,pb210_surface --per-ext K --seed S [--sat-json F]
            python -m sequences.rawpairs compare OUT RAW_CATALOGUES ORIG_CATALOGUES
"""
import argparse, json, os, re
import numpy as np, pandas as pd
from astropy.io import fits

from . import mc as MC
from .inject import make_cluster, KEV_PER_E
from .rawinject import binning, catalogue_gain, catalogue_info
from .chains import CHAINS
from dataclasses import replace

STEPS = {"si32": [("Si32", "bulk"), ("P32", "bulk")], "pb210": [("Pb210", "bulk"), ("Bi210", "bulk")],
         "pb210_surface": [("Pb210", "surface"), ("Bi210", "surface")]}


def inject(listfile, out, chains, per_ext, seed, sat_json=None):
    rng = np.random.default_rng(seed); geo = MC.Geometry(); lib = MC.TrackLibrary(geo, seed)
    for ch in chains:
        for iso, m in STEPS[ch]:
            for mm in (["front", "back"] if m == "surface" else [m]):
                if (iso, mm) not in lib.entries:
                    lib.build(iso, mm, 300)
    SATK = json.load(open(sat_json)) if sat_json else {}
    paths = [l.strip() for l in open(listfile) if l.strip()]
    stem = lambda p: re.sub(r"\.(fits|fz)$", "", os.path.basename(p))
    acm = lambda p: (re.search(r"_(\d{3})_\d{8}_", stem(p)) or [None, "?"])[1]
    when = lambda p: (re.search(r"_(\d{8}_\d{6})_", stem(p)) or [None, "0"])[1]
    by = {}
    for p in paths:
        by.setdefault(acm(p), []).append(p)
    adds = {}; truth = []; pid = 0
    for a, ps in by.items():
        ps = sorted(ps, key=when)
        for k in range(len(ps)-1):
            p0, p1 = ps[k], ps[k+1]
            h = fits.open(p0); npb, nsb, pre = binning(h); nr, nc = h[1].data.shape; next_ = len(h); h.close()
            for e in range(1, next_):
                used = []
                for j in range(per_ext):
                    ch = chains[int(rng.integers(len(chains)))]
                    (i0, m0), (i1, _) = STEPS[ch]
                    md = m0 if m0 != "surface" else ("front" if rng.random() < 0.5 else "back")
                    act_r, act_c = nr*npb, (nc-pre//nsb-2)*nsb
                    for _ in range(200):
                        x = rng.uniform(40*nsb, act_c-40*nsb); y = rng.uniform(npb, act_r-npb)
                        if all(abs(x-u)/nsb > 150 or abs(y-v)/npb > 6 for u, v in used):
                            break
                    used.append((x, y))
                    for step, (iso, p) in enumerate(((i0, p0), (i1, p1))):
                        pix = lib.place(iso, md, x, y, npb, rng, nsb)
                        pix = {(r, c+pre//nsb+1): q for (r, c), q in pix.items() if 0 <= r < nr and 0 <= c+pre//nsb+1 < nc and q > 0.5}
                        adds.setdefault((p, e), []).append(pix)
                        truth.append(dict(pair=pid, step=step, chain=ch, mode=md, image=stem(p), path=p, ext=e, npbin=npb, nsbin=nsb,
                                          E_true=sum(pix.values())*KEV_PER_E, pix=json.dumps([[r, c, round(q, 2)] for (r, c), q in pix.items()])))
                    pid += 1
    os.makedirs(f"{out}/images", exist_ok=True); outs = []
    for p in paths:
        h = fits.open(p); npb, nsb, pre = binning(h); hd = [fits.PrimaryHDU(header=h[0].header)]
        for e in range(1, len(h)):
            a = h[e].data.astype(np.float64); g = catalogue_gain(stem(p), e) or 1.2
            pk = next((v for kk, v in SATK.items() if kk.endswith(f"|{acm(p)}|{e}")), None)
            ped = np.median(a[:, pre//nsb+1:], axis=1, keepdims=True)
            tot = {}
            for pix in adds.get((p, e), []):
                for k_, q in pix.items():
                    tot[k_] = tot.get(k_, 0.0)+q
            if pk:
                exist = {k_: max(a[k_]-ped[k_[0], 0], 0)/g for k_ in tot}
                spl = MC.saturate({k_: tot[k_]+exist[k_] for k_ in tot}, float(pk)/KEV_PER_E, spill="row" if (npb > 1 or nsb > 1) else None)
                for (r, c), v in spl.items():
                    if 0 <= r < a.shape[0] and 0 <= c < a.shape[1]:
                        a[r, c] = ped[r, 0]+v*g
            else:
                for (r, c), q in tot.items():
                    a[r, c] += q*g
            hd.append(fits.ImageHDU(data=a.astype(np.float32), header=h[e].header))
        h.close(); o = f"{out}/images/{stem(p)}.fits"; fits.HDUList(hd).writeto(o, overwrite=True); outs.append(o)
    open(f"{out}/images.txt", "w").write("\n".join(outs)+"\n")
    open(f"{out}/orig.txt", "w").write("\n".join(paths)+"\n")
    pd.DataFrame(truth).to_csv(f"{out}/truth.csv", index=False)
    print(f"{len(outs)} images, {pid} injected pairs -> {out}")


def _rows_for_truth(store, truth):
    """Truth decay -> store row holding most of its charge (signal pixels), using catalogue = image + 1 offsets."""
    iid_of = {(r.stem, r.ccd_phys.split("_ext")[-1]): r.iid for r in store.images.itertuples()}
    cl = store.cl; rows = []
    by_iid = {}
    for j in range(len(cl)):
        by_iid.setdefault(int(cl.iid.iat[j]), []).append(j)
    for t in truth.itertuples():
        iid = iid_of.get((t.image, str(t.ext)))
        pix = json.loads(t.pix); tot = sum(q for _, _, q in pix) or 1; best, bs = -1, 0.0
        for j in by_iid.get(iid, []):
            py, px, pe = store.pixels(j); keys = set(zip(py.tolist(), px.tolist()))
            s = sum(q for r, c, q in pix if (r+1, c+1) in keys)/tot
            if s > bs:
                best, bs = j, s
        rows.append(best if bs > 0.5 else -1)
    return np.array(rows)


def compare(out, raw_cat, orig_cat, log=print):
    from .store import build, Store
    from . import search as SR
    from .inject import make_cluster
    tr = pd.read_csv(f"{out}/truth.csv")
    imgs_inj = [l.strip() for l in open(f"{out}/images.txt") if l.strip()]
    imgs_orig = [l.strip() for l in open(f"{out}/orig.txt") if l.strip()]
    build(raw_cat, f"{out}/store_raw", images=[f"{out}/images.txt"], safe=False, log=lambda *a: None)
    build(orig_cat, f"{out}/store_orig", images=[f"{out}/orig.txt"], safe=False, log=lambda *a: None)
    raw = Store.load(f"{out}/store_raw"); orig = Store.load(f"{out}/store_orig")
    # MODEL: add the truth pixel maps as catalogue-level clusters to the original store
    plat = {k: v for k, v in SR.plateau_per_ccd(raw).items() if v}
    iid_of = {(r.stem, r.ccd_phys.split("_ext")[-1]): r for r in orig.images.itertuples()}
    rows = orig.cl.drop(columns=["poff", "plen"]).to_dict("records"); pix = [orig.pixels(i) for i in range(len(orig.cl))]
    model_row = []
    from .inject import merge_hits
    keymap = {}
    def keys_of(iid):                                               # same merging as inject_series
        if iid not in keymap:
            km = {}
            for j in np.where(orig.cl.iid.values == iid)[0]:
                for y, x in zip(pix[j][0], pix[j][1]):
                    km[(int(y), int(x))] = j
            keymap[iid] = km
        return keymap[iid]
    for t in tr.itertuples():
        im = iid_of.get((t.image, str(t.ext)))
        p = {(r+1, c+1): q for r, c, q in json.loads(t.pix)}
        thr = im.thr_e if (im is not None and "thr_e" in orig.images and np.isfinite(im.thr_e)) else 27.0
        cc = make_cluster(p, plat.get(im.ccd) if im is not None else None, t.npbin, thr, t.nsbin) if im is not None else None
        if cc is None:
            model_row.append(-1); continue
        km = keys_of(im.iid); hit = merge_hits(km, cc["py"], cc["px"])
        if hit:                                                     # touches an existing cluster: merged, as in inject_series
            j = min(hit); py_, px_, pe_ = pix[j]
            pix[j] = (np.r_[py_, cc["py"]], np.r_[px_, cc["px"]], np.r_[pe_, cc["pe"]])
            rows[j]["E"] = float(rows[j]["E"]+cc["E"]); rows[j]["npix"] = int(rows[j]["npix"]+cc["npix"])
            for kk in zip(cc["py"].tolist(), cc["px"].tolist()):
                km[kk] = j
            model_row.append(j); continue
        j = len(rows); model_row.append(j)
        rows.append(dict(iid=im.iid, E=cc["E"], npix=cc["npix"], x=cc["x"], y=cc["y"], fsx=cc["fsx"], ccd=im.ccd, rs=im.rs, re=im.re,
                         npbin=im.npbin, nsbin=im.nsbin, t=(im.rs+im.re)/2/86400))
        pix.append((cc["py"], cc["px"], cc["pe"]))
        for kk in zip(cc["py"].tolist(), cc["px"].tolist()):
            keys_of(im.iid)[kk] = j
    model = Store.from_frames(orig.images, pd.DataFrame(rows), pix, orig.meta)
    tr["raw_row"] = _rows_for_truth(raw, tr); tr["model_row"] = model_row
    res = []
    for ch in sorted(tr.chain.unique()):
        chain = replace(CHAINS[ch], tmin_d=-1.0, tmax_d=1e3)        # consecutive images: no time cut
        for kind, st, col in (("raw", raw, "raw_row"), ("model", model, "model_row")):
            t = tr[tr.chain == ch].pivot_table(index="pair", columns="step", values=col, aggfunc="first")
            both = t[(t[0] >= 0) & (t[1] >= 0)]
            P = SR.prepare(st, np.unique(np.r_[both[0].values, both[1].values]).astype(int))
            A, B = SR.select(P, chain)
            c = SR.apply_cuts(SR.find_pairs(P, A, B, chain), chain)
            found = {(int(a), int(b)) for a, b in zip(c.ia, c.ib)}
            hit = sum((int(a), int(b)) in found for a, b in zip(both[0], both[1]))
            res.append(dict(chain=ch, kind=kind, injected=len(t), both_reconstructed=len(both), found=hit,
                            eps_pair=hit/len(t) if len(t) else np.nan))
    df = pd.DataFrame(res); df.to_csv(f"{out}/pair_compare.csv", index=False); log(df.to_string()); return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("c", nargs="?")
    ap.add_argument("--chains", default="si32,pb210,pb210_surface"); ap.add_argument("--per-ext", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--sat-json", default=None)
    a = ap.parse_args()
    if a.cmd == "inject":
        inject(a.a, a.b, a.chains.split(","), a.per_ext, a.seed, a.sat_json)
    else:
        compare(a.a, a.b, a.c)
