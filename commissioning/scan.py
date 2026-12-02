"""Parameter scans and drifts (run_CICERO --scan KEY[,KEY...] | auto | time): every CCD's numbers against a header
value that changes between the images of the run (clock voltages and timings of a scan, NSAMP, temperature, ...).

KEY: header keywords (as in the image header / .meta); 'auto': every keyword whose value differs between the images,
except names, times and counters (IGNORE); 'time': the readout start (DATEINI), for drifts and stability over a run
(pedestal level, noise, dark charge vs time).
Numbers per image and CCD (fits and image metrics): read noise [e-], gain, dark charge, pedestal level [ADU], baseline
row-to-row rms, hot columns, CTI (first look), serial-register dark charge (overscan columns), events per Mpix,
clusters.
Outputs (out_dir/scan/): scan.csv (one line per image and CCD: the scanned values and the numbers), one PNG per key
(a panel per number, a line per CCD), study.json (shown on campaign/studies.html).
"""
import csv
import datetime
import os

import numpy as np

IGNORE = {"DATEINI", "DATEEND", "DATE", "DATE-OBS", "FILENAME", "FILE", "RUNID", "IMGID", "IMAGEID", "IMGNUM", "NFILE",
          "CHECKSUM", "DATASUM", "EXTNAME", "TIME", "TSTART", "TEND", "UTC", "COMMENT", "HISTORY", "NAXIS1", "NAXIS2"}
NUMBERS = [("read noise [e-]", "s", "noise_e"), ("gain [ADU/e-]", "s", "gain"), ("dark charge [e-/pix]", "s", "dc_e"),
           ("pedestal level [ADU]", "m", "baseline_level_adu"), ("baseline row rms [ADU]", "m", "baseline_row_rms_adu"),
           ("hot columns", "m", "hot_columns"), ("CTI x (first look)", "m", "cti_x"), ("CTI y (first look)", "m", "cti_y"),
           ("SR dark charge (overscan cols) [e-/pix]", "m", "lam_overscan_cols"), ("events per Mpix", "m", "events_per_mpix")]


def keys_auto(images):
    """header keywords whose value differs between the images (numbers or short strings)"""
    out = []
    allk = set().union(*[set(im["meta"]) for im in images]) if images else set()
    for k in sorted(allk):
        if k in IGNORE or k.startswith(("DATE", "TIME")):
            continue
        vals = {str(im["meta"].get(k)) for im in images}
        if len(vals) > 1 and all(len(v) <= 40 for v in vals):
            out.append(k)
    return out


def value(meta, key):
    if key == "time":
        try:
            return datetime.datetime.fromisoformat(str(meta.get("DATEINI")))
        except (TypeError, ValueError):
            return None
    v = meta.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def write_all(out_dir, images, keys, module_of):
    """images: [dict(stem, acm, meta, ccds, metrics, n_clusters={EXTn: n})]; keys: list or ['auto'] / ['time']"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import report_page as RP
    os.makedirs(out_dir, exist_ok=True)
    if keys == ["auto"]:
        keys = keys_auto(images)
    rows = []
    for im in images:
        for e, c in sorted(im["ccds"].items()):
            if "gain" not in c:
                continue
            mt = (im.get("metrics") or {}).get(e, {})
            r = dict(image=im["stem"], module=module_of(im["acm"], e), ext=e,
                     clusters=(im.get("n_clusters") or {}).get(e))
            for k in keys:
                r[k] = value(im["meta"], k)
            for lab, src, k in NUMBERS:
                r[k] = (c if src == "s" else mt).get(k)
            rows.append(r)
    cols = ["image", "module", "ext"] + keys + [k for _, _, k in NUMBERS] + ["clusters"]
    with open(os.path.join(out_dir, "scan.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows([[r.get(k) for k in cols] for r in rows])
    pngs = []
    for k in keys:
        have = [lab_k for lab_k in NUMBERS if any(r.get(lab_k[2]) is not None for r in rows)]
        if not have:
            continue
        n = len(have)
        fig, ax = plt.subplots((n + 2) // 3, 3, figsize=(16, 3.6 * ((n + 2) // 3)), squeeze=False)
        numeric = all(isinstance(r.get(k), (float, int, datetime.datetime)) for r in rows if r.get(k) is not None)
        cats = sorted({str(r.get(k)) for r in rows})
        for a, (lab, _, nk) in zip(ax.ravel(), have):
            for ccd in sorted({(r["module"], r["ext"]) for r in rows}):
                sel = [r for r in rows if (r["module"], r["ext"]) == ccd and r.get(nk) is not None and r.get(k) is not None]
                if not sel:
                    continue
                xs = [r[k] if numeric else cats.index(str(r[k])) for r in sel]
                order = np.argsort([x.timestamp() if isinstance(x, datetime.datetime) else x for x in xs])
                a.plot([xs[i] for i in order], [sel[i][nk] for i in order], "o-", ms=3, lw=0.8,
                       label=f"{ccd[0]} {ccd[1]}")
            if not numeric:
                a.set_xticks(range(len(cats)), cats, rotation=30, fontsize=7)
            a.set(xlabel=k, title=lab)
        for a in ax.ravel()[n:]:
            a.axis("off")
        if ax[0, 0].lines and len(ax[0, 0].lines) <= 16:
            ax[0, 0].legend(fontsize=6)
        fig.tight_layout()
        png = os.path.join(out_dir, f"scan_{k}.png")
        fig.savefig(png, dpi=85)
        plt.close(fig)
        pngs.append((k, png))
    RP.write(out_dir, "Parameter scan" if keys != ["time"] else "Stability over the run",
             [f"Keys: {', '.join(keys) or 'none (no header value changes between the images)'}.",
              "Every CCD's fitted numbers and image metrics against the key; one line per CCD. All values: scan.csv."],
             [(k, RP.images([p], out_dir)) for k, p in pngs])
    return [f"scan (--scan): {len(rows)} CCD-images against {', '.join(keys) or 'no varying key'} in {out_dir} "
            f"(study.json, scan.csv)"]
