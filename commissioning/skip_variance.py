"""Skip variance and NDCMPRE (run_CICERO --skip-variance): how many first skips must be left out (NDCMPRE) for an
unbiased estimate of the single-skip noise, from the DAQ's var_ images and from level-1 data.

var_ images (var_<name>, next to avg_<name> with the same name): the DAQ's per-pixel spread of the skips. What they
hold is not documented here, so it is worked out from the data: the averaged image's fitted noise sigma_avg [ADU]
gives the single-skip noise sigma_1 = sigma_avg sqrt(N_used), N_used = NDCM - NDCMPRE; a var_ image whose median over
the active area is ~sigma_1^2 holds variances, ~sigma_1 standard deviations ('kind'; 'unclear' if neither is within
a factor 1.5). Per image and CCD: NDCM, NDCMPRE (header), the median skip variance [ADU^2] (std squared when the image
holds std), sigma_1 from the avg image, their ratio (1 = the var_ image agrees with the averaged image's noise).
Per CCD over images with different NDCMPRE: the skip variance against NDCMPRE (it falls while the first skips still
carry the transient, then stays flat: the smallest flat NDCMPRE is the one to use).
Level-1 data (any run with level-1 images): the curve measured directly from every skip (variance of a pixel's
skips with the first k left out), from the L1 diagnostics (raw_data.l1_diagnostics).
Outputs (out_dir/skip_variance/): skip_variance.csv, var_vs_ndcmpre.png, study.json (shown on campaign/studies.html).
"""
import csv
import glob
import json
import os
import re

import numpy as np


def pair(var_path, avg_records):
    """the processed avg_ record of a var_ image (same name after the prefix), or None"""
    name = re.sub(r"^var_", "avg_", os.path.basename(var_path))
    stem = re.sub(r"\.(fits|fz|fits\.gz|fits\.bz2)$", "", name)
    return avg_records.get(stem)


def var_image_rows(var_paths, avg_records):
    """[dict(image, ext, ndcm, ndcmpre, var_median_adu2, sigma1_adu, kind, ratio)] for every var_ image and CCD"""
    from astropy.io import fits
    import native_pipeline as NP
    out = []
    for p in sorted(var_paths):
        rec = pair(p, avg_records)
        try:
            img = NP.read_image(p)
        except Exception as e:                           # report and go on
            out.append(dict(image=os.path.basename(p), ext="-", note=f"not read: {type(e).__name__}: {e}"))
            continue
        h0, geo = img["h0"], img["geo"]
        ndcm = int(h0.get("NDCM", 0) or 0)
        pre = h0.get("NDCMPRE")
        pre = int(pre) if pre is not None else None
        for n, data in img["exts"]:
            e = f"EXT{n}"
            act, _ = NP.regions(data.shape, geo)
            act[:geo.get("id_row_start", 0), :] = False
            med = float(np.median(data[act]))
            row = dict(image=os.path.basename(p), ext=e, ndcm=ndcm, ndcmpre=pre, var_image_median=med)
            c = ((rec or {}).get("summary") or {}).get("ccds", {}).get(e, {})
            if "gain" in c and np.isfinite(c.get("noise_e", np.nan)) and ndcm:
                used = max(ndcm - (pre or 0), 1)
                s1 = c["noise_e"] * c["gain"] * np.sqrt(used)
                rv, rs = med / s1 ** 2, med / s1
                kind = ("variance" if abs(np.log(rv)) < abs(np.log(rs)) else "std") if min(abs(np.log(rv)), abs(np.log(rs))) < np.log(1.5) else "unclear"
                row.update(sigma1_adu=float(s1), kind=kind, var_median_adu2=med if kind != "std" else med ** 2,
                           ratio=float(rv if kind != "std" else rs ** 2))
            else:
                row.update(note="no processed avg_ image with the same name (its noise is needed to tell what var_ holds)")
            out.append(row)
    return out


def l1_curves(run_out):
    """[(level-1 image, channel, {k: variance}, suggested NDCMPRE)] from the L1 diagnostics of a run folder"""
    out = []
    for f in sorted(glob.glob(os.path.join(run_out, "L1", "*_diagnostics", "diagnostics.json"))):
        name = os.path.basename(os.path.dirname(f))[:-len("_diagnostics")]
        for ch, dg in sorted(json.load(open(f)).items()):
            if dg.get("skip_variance"):
                out.append((name, ch, {int(k): v for k, v in dg["skip_variance"].items()}, dg.get("suggested_ndcmpre")))
    return out


def write_all(out_dir, var_paths, avg_records, run_out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import report_page as RP
    os.makedirs(out_dir, exist_ok=True)
    rows = var_image_rows(var_paths, avg_records)
    keys = ["image", "ext", "ndcm", "ndcmpre", "var_image_median", "kind", "var_median_adu2", "sigma1_adu", "ratio", "note"]
    with open(os.path.join(out_dir, "skip_variance.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        w.writerows([[r.get(k, "") for k in keys] for r in rows])
    l1 = l1_curves(run_out)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    by = {}
    for r in rows:
        if r.get("var_median_adu2") is not None and r.get("ndcmpre") is not None:
            by.setdefault(r["ext"], []).append((r["ndcmpre"], r["var_median_adu2"]))
    for e, pts in sorted(by.items()):
        pts = sorted(pts)
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=e)
    ax[0].set(xlabel="NDCMPRE (first skips left out)", ylabel="median skip variance [ADU^2]", title="var_ images")
    for name, ch, curve, sug in l1:
        k = sorted(curve)
        ax[1].plot(k, [curve[x] for x in k], "o-", ms=3, label=f"{name[-24:]} ch{ch} (NDCMPRE {sug})")
    ax[1].set(xlabel="first skips left out", ylabel="median skip variance [ADU^2]", title="level-1 data (every skip)")
    for a in ax:
        if a.lines:
            a.legend(fontsize=7)
    fig.tight_layout()
    png = os.path.join(out_dir, "var_vs_ndcmpre.png")
    fig.savefig(png, dpi=95)
    plt.close(fig)
    kinds = sorted({r.get("kind") for r in rows if r.get("kind")})
    RP.write(out_dir, "Skip variance and NDCMPRE",
             ["How many first skips to leave out (NDCMPRE) for an unbiased single-skip variance.",
              "var_ images are compared with the noise of their avg_ image to tell whether they hold variances or "
              f"standard deviations (found: {', '.join(kinds) or 'no pairs'}). Level-1 data give the curve directly."],
             [("Skip variance against NDCMPRE", RP.images([png], out_dir)),
              ("var_ images", RP.table(keys, [[r.get(k) for k in keys] for r in rows]) if rows else "no var_ images"),
              ("Level-1 data", RP.table(["level-1 image", "channel", "suggested NDCMPRE (variance within 2 % of the last)"],
                                        [[n, c, s] for n, c, _, s in l1]) if l1 else "no level-1 data in this run")])
    return [f"skip variance (--skip-variance): {len(rows)} var_ CCD-images (what they hold: {', '.join(kinds) or '-'}), "
            f"{len(l1)} level-1 channel curve(s), in {out_dir} (study.json, skip_variance.csv)"]
