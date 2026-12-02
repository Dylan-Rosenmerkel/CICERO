"""Track gallery (run_CICERO --tracks [N]): zoom-ins on clusters, to see what the events of every CCD look like, and
their widths against the diffusion expected for a normal CCD.

Per image and CCD the worker cuts stamps of the calibrated image (electrons) around up to N clusters of each kind; with
--gain-correction the clusters and the image are the g(n)-corrected ones (the gain falls with the charge in a pixel, so
the energies of bright pixels go up), and every stamp says which ('energy': g(n) or linear gain):
  brightest   the largest energies
  tracks      long, straight clusters (PCA elongation >= 3, >= 15 pixels): muons, electrons
  x-rays      compact clusters of 2-30 keV (<= 40 pixels)
  random      any other clusters, picked at random (a fixed seed, so a rerun picks the same)
A stamp is the cluster's bounding box plus MARGIN pixels; larger than MAX_SIDE pixels it is averaged down (the scale
is shown). Also kept: energy and width (STD_XY) of up to SCATTER_MAX clusters for the width check.

Outputs (out_dir/tracks/): widths_<image>_EXT<n>.png (width against energy, with the largest width diffusion
allows on an unbinned CCD at the measured 45 V law: sigma(T) ~ 1.52 px), tracks.csv (every stamp's numbers). The zoom-ins
themselves are on the image pages and the module's Clusters & gain tab (site_pages.py, from the image records).
"""
import base64
import csv
import os

import numpy as np

MARGIN = 4
MAX_SIDE = 96
SCATTER_MAX = 5000
SIGMA_MAX_PX = 1.52        # diffusion width at the back surface, DAMIC-M 45 V (2026-11 study; unbinned pixels)
KINDS = ("brightest", "tracks", "x-rays", "random")


def _col(table, name):
    v = table.get(name)
    return None if v is None or isinstance(v[1], tuple) else np.asarray(v[1])


def pick(table, n, seed=0):
    """{kind: [cluster indices]} of up to n clusters per kind (each cluster in one kind at most)"""
    E, npix = _col(table, "Energy"), _col(table, "Npix")
    if E is None or not len(E):
        return {}
    el, length = _col(table, "pcaElongation"), _col(table, "pcaLength95")
    used, out = set(), {}

    def take(kind, idx):
        idx = [int(i) for i in idx if int(i) not in used][:n]
        used.update(idx)
        out[kind] = idx
    take("brightest", np.argsort(-E))
    if el is not None and length is not None:
        cand = np.flatnonzero((el >= 3) & (npix >= 15))
        take("tracks", cand[np.argsort(-length[cand])])
    xr = np.flatnonzero((E >= 2) & (E <= 30) & (npix <= 40))
    take("x-rays", np.random.default_rng(seed).permutation(xr))
    take("random", np.random.default_rng(seed + 1).permutation(len(E)))
    return out


def stamp(img, x0, x1, y0, y1):
    """the box [y0:y1, x0:x1] (0-based, clipped) plus MARGIN; averaged down to <= MAX_SIDE. Returns (array, box, scale)"""
    h, w = img.shape
    a, b = max(int(y0) - MARGIN, 0), min(int(y1) + MARGIN + 1, h)
    c, d = max(int(x0) - MARGIN, 0), min(int(x1) + MARGIN + 1, w)
    s = img[a:b, c:d]
    k = int(np.ceil(max(s.shape) / MAX_SIDE)) if max(s.shape) > MAX_SIDE else 1
    if k > 1:
        H, W = s.shape[0] // k * k, s.shape[1] // k * k
        s = s[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
    return s, (c, a, d, b), k


def worker_part(s, n):
    """{EXTn: dict(stamps=[...], scatter=dict(E, sxy))} from a native summary with its arrays (keep_arrays=True)"""
    out = {}
    for e, c in sorted(s["ccds"].items()):
        outs = [(k, v) for k, v in c.items() if isinstance(v, dict) and "table" in v]
        if c.get("e_img") is None or not outs:
            continue
        gn = [(k, v) for k, v in outs if v.get("q_img") is not None]     # a g(n) output: its clusters and image
        key, o = gn[0] if gn else outs[0]
        t, img = o["table"], (o["q_img"] if gn else c["e_img"])
        lin = outs[0][1]["table"] if gn else None                       # the linear-gain clusters, for comparison
        E = _col(t, "Energy")
        if E is None:
            continue
        cols = {k: _col(t, k) for k in ("Npix", "STD_XY", "STD_X", "STD_Y", "pcaElongation", "pcaLength95", "finder",
                                         "minX", "maxX", "minY", "maxY", "PosX", "PosY", "agmx_cls")}
        stamps = []
        if lin is not None and _col(lin, "Energy") is not None and len(_col(lin, "Energy")):
            lx, ly, le = _col(lin, "PosX"), _col(lin, "PosY"), _col(lin, "Energy")
        for kind, idx in pick(t, n).items():
            for i in idx:
                e_lin = None
                if lin is not None and _col(lin, "Energy") is not None and len(_col(lin, "Energy")):
                    d2 = (lx - cols["PosX"][i]) ** 2 + (ly - cols["PosY"][i]) ** 2
                    j = int(np.argmin(d2))
                    e_lin = round(float(le[j]), 4) if d2[j] < 1.0 else None   # the same cluster with the linear gain
                # minX.. are 1-based pixel numbers like pixels_x / pixels_y
                arr, box, k = stamp(img, cols["minX"][i] - 1, cols["maxX"][i] - 1, cols["minY"][i] - 1, cols["maxY"][i] - 1)
                raw = np.asarray(arr, np.float16).tobytes()
                stamps.append(dict(kind=kind, i=int(i), E=float(E[i]), E_lin=e_lin, npix=int(cols["Npix"][i]),
                                   sxy=_f(cols["STD_XY"], i), sx=_f(cols["STD_X"], i), sy=_f(cols["STD_Y"], i),
                                   elong=_f(cols["pcaElongation"], i), length=_f(cols["pcaLength95"], i),
                                   finder=int(cols["finder"][i]) if cols["finder"] is not None else None,
                                   x=_f(cols["PosX"], i), y=_f(cols["PosY"], i), box=list(box), scale=k,
                                   h=int(arr.shape[0]), w=int(arr.shape[1]), data=base64.b64encode(raw).decode()))
        sel = np.random.default_rng(2).permutation(len(E))[:SCATTER_MAX]
        sxy = cols["STD_XY"]
        out[e] = dict(stamps=stamps, scatter=dict(E=[round(float(x), 4) for x in E[sel]],
                                                  sxy=[round(float(x), 4) for x in sxy[sel]] if sxy is not None else []),
                      chain=o.get("chain"), energy="g(n)" if gn else "linear gain", output=key)
    return out


def _f(a, i):
    return None if a is None else round(float(a[i]), 4)


def write_all(out_dir, parts, binning_of):
    """parts: {image stem: {EXTn: worker_part item}}; binning_of: {stem: (npbin, nsbin)}. Returns summary lines."""
    os.makedirs(out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, n_st = [], 0
    for stem, exts in sorted(parts.items()):
        nb = binning_of.get(stem, (1, 1))
        for e, p in sorted(exts.items()):
            n_st += len(p["stamps"])
            for st in p["stamps"]:
                rows.append([stem, e, st["kind"], st["i"], st["E"], st["npix"], st["sxy"], st["elong"], st["length"],
                             st["x"], st["y"], st["scale"]])
            sc = p["scatter"]
            if not sc["E"] or not sc["sxy"]:
                continue
            E, s = np.array(sc["E"]), np.array(sc["sxy"])
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ok = E > 0
            ax.scatter(E[ok], s[ok], s=4, alpha=0.4, color="#2a6fb0")
            if nb == (1, 1):
                ax.axhline(SIGMA_MAX_PX, color="#b3261e", ls="--", lw=1)
                ax.text(max(E[ok].min(), 0.05), SIGMA_MAX_PX * 1.04,
                        f"largest diffusion width (back surface, 45 V): {SIGMA_MAX_PX} px", color="#b3261e", fontsize=8)
            ax.set_xscale("log")
            ax.set_xlabel("cluster energy [keV]")
            ax.set_ylabel("width STD_XY [px" + ("" if nb == (1, 1) else f", {nb[0]}x{nb[1]} bins") + "]")
            ax.set_title(f"{stem} {e}: {ok.sum()} clusters (energies: {p.get('energy', 'linear gain')})", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"widths_{stem}_{e}.png"), dpi=100)
            plt.close(fig)
    with open(os.path.join(out_dir, "tracks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "ext", "kind", "cluster_index", "energy_keV", "npix", "std_xy_px", "pca_elongation",
                    "pca_length95_px", "pos_x", "pos_y", "stamp_scale"])
        w.writerows(rows)
    n_ccd = sum(len(exts) for exts in parts.values())
    return [f"tracks (--tracks): {n_st} zoom-ins of {n_ccd} CCD-images in {out_dir} (tracks.csv, "
            f"width-vs-energy plots)"]

