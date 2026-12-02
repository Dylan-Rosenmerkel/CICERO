"""Correlated noise between channels and modules (run_CICERO --correlated-noise): images read at the same time
(synchro mode: one image per module, the same start time) are compared channel by channel.

Groups: the images of this run whose readout started within SYNC_S seconds of each other (DATEINI) and have the same
size; every image alone is also a group (its own channels). Per group and channel (CCD): the active area, pedestal
per row (the overscan median, else the active area's), in electrons with the CCD's fitted gain; pixels with charge
(> CHARGE_NSIG x the CCD's noise, in any channel of the group) are masked in all of them; at most MAX_PIX pixels
(whole rows, the same in every channel, so pixel k of every channel was read at the same moment).
  pixel correlation     Pearson correlation of the noise of two channels, pixel by pixel (common-mode pickup,
                        crosstalk of the noise)
  baseline correlation  correlation of the row-to-row CHANGES of the per-row pedestals (pickup that moves the
                        baselines together from one row to the next: grounding, cryocooler); slow drifts over the
                        image, which make any two channels look correlated, are left out of it and given apart
                        (drift: pedestal change from the first to the last tenth of the rows, ADU)
  common mode           per channel, the squared correlation of its noise with the mean noise of the group's channels
                        (the share of its variance that is common; with few channels it includes the channel itself)
Outputs (out_dir/correlated_noise/): pixel and baseline matrices per group (CSV, PNG), pairs.csv (every pair, both
correlations, flagged above PIX_FLAG / BASE_FLAG), study.json (shown on campaign/studies.html).
"""
import csv
import datetime
import os

import numpy as np

SYNC_S = 10.0
CHARGE_NSIG = 4.0
MAX_PIX = 400000
PIX_FLAG, BASE_FLAG = 0.05, 0.5


def _t(s):
    try:
        return datetime.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


def groups(images):
    """images: [dict(stem, path, meta, ...)] -> [[image dicts]] (synchro groups of >= 2 images, then every image alone)"""
    out, used = [], set()
    timed = sorted([im for im in images if _t(im["meta"].get("DATEINI"))], key=lambda im: _t(im["meta"]["DATEINI"]))
    i = 0
    while i < len(timed):
        g = [timed[i]]
        j = i + 1
        while j < len(timed) and (_t(timed[j]["meta"]["DATEINI"]) - _t(g[0]["meta"]["DATEINI"])).total_seconds() <= SYNC_S:
            g.append(timed[j])
            j += 1
        shapes = {(im["meta"].get("NROW"), im["meta"].get("NCOL")) for im in g}
        if len(g) > 1 and len(shapes) == 1:
            out.append(g)
            used.update(im["stem"] for im in g)
        i = j
    return out + [[im] for im in images]


def channels(im):
    """[(label, noise array in e- (rows, cols), per-row pedestal [ADU], noise_e)] of one image's CCDs"""
    from astropy.io import fits
    import native_pipeline as NP
    out = []
    geo = im["geo"]
    with fits.open(im["path"]) as hd:
        for n, h in enumerate(hd):
            e = f"EXT{n}"
            c = im["ccds"].get(e) or {}
            if n == 0 or h.data is None or np.ndim(h.data) != 2 or "gain" not in c:
                continue
            raw = np.asarray(h.data, float)
            act, ovs = NP.regions(raw.shape, geo)
            act[:geo.get("id_row_start", 0), :] = False
            r = np.flatnonzero(act.any(1))
            cols = np.flatnonzero(act.any(0))
            has_ovs = ovs[0].sum() >= 3
            base = np.median(raw[:, ovs[0]], axis=1) if has_ovs else np.median(raw[:, cols], axis=1)
            x = (raw[r][:, cols] - base[r, None]) / c["gain"]
            out.append((f"{im['module']} {e}", x, base[r], float(c.get("noise_e", np.nan))))
    return out


def analyse(group):
    """correlations of one group: dict(labels, pix (k x k), base (k x k), common (k), n_pix)"""
    ch = [c for im in group for c in channels(im)]
    if len(ch) < 2:
        return None
    rows = min(c[1].shape[0] for c in ch)
    cols = min(c[1].shape[1] for c in ch)
    take = max(1, min(rows, MAX_PIX // max(cols, 1)))
    X = np.array([c[1][:take, :cols] for c in ch])                 # (k, rows, cols)
    noise = np.array([c[3] if np.isfinite(c[3]) and c[3] > 0 else np.nanstd(c[1]) for c in ch])
    charge = (X > CHARGE_NSIG * noise[:, None, None]).any(0)
    ok = ~charge
    Y = np.array([x[ok] for x in X])
    Y = Y - Y.mean(axis=1, keepdims=True)
    pix = np.corrcoef(Y) if Y.shape[1] > 10 else np.full((len(ch), len(ch)), np.nan)
    B = np.array([c[2][:rows] for c in ch])
    k = max(rows // 10, 1)
    drift = B[:, -k:].mean(axis=1) - B[:, :k].mean(axis=1)
    dB = np.diff(B, axis=1)
    base = np.corrcoef(dB) if rows > 4 else np.full((len(ch), len(ch)), np.nan)
    Z = Y / np.maximum(Y.std(axis=1, keepdims=True), 1e-12)
    common = (Z * Z.mean(axis=0)).mean(axis=1) ** 2 / np.maximum((Z.mean(axis=0) ** 2).mean(), 1e-12)
    return dict(labels=[c[0] for c in ch], pix=pix, base=base, common=common, drift=drift, n_pix=int(ok.sum()))


def write_all(out_dir, images):
    """images: [dict(stem, path, meta, geo, ccds, module)] of this run. Returns summary lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import report_page as RP
    os.makedirs(out_dir, exist_ok=True)
    pairs, sections, flagged = [], [], 0
    for gi, g in enumerate(groups(images)):
        res = analyse(g)
        if res is None:
            continue
        name = (f"synchro_{gi}_{len(g)}modules" if len(g) > 1 else g[0]["stem"])
        lab = res["labels"]
        for key, M in (("pixel", res["pix"]), ("baseline", res["base"])):
            with open(os.path.join(out_dir, f"{name}_{key}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow([""] + lab)
                for l, r in zip(lab, M):
                    w.writerow([l] + [round(float(v), 4) for v in r])
        fig, ax = plt.subplots(1, 2, figsize=(max(10, 0.5 * len(lab) + 8), max(4, 0.25 * len(lab) + 3)))
        for a, M, t in ((ax[0], res["pix"], "pixel noise correlation"),
                        (ax[1], res["base"], "row-to-row baseline change correlation")):
            lim = max(0.1, np.nanmax(np.abs(M - np.eye(len(lab)))) if len(lab) > 1 else 0.1)
            im = a.imshow(M - np.eye(len(lab)), cmap="coolwarm", vmin=-lim, vmax=lim)
            a.set_xticks(range(len(lab)), lab, rotation=90, fontsize=7)
            a.set_yticks(range(len(lab)), lab, fontsize=7)
            a.set_title(t + " (diagonal set to 0)", fontsize=9)
            fig.colorbar(im, ax=a)
        fig.suptitle(f"{name}: {res['n_pix']} pixels without charge", fontsize=9)
        fig.tight_layout()
        png = os.path.join(out_dir, f"{name}.png")
        fig.savefig(png, dpi=95)
        plt.close(fig)
        rows, cls = [], []
        for i in range(len(lab)):
            for j in range(i + 1, len(lab)):
                p, b = float(res["pix"][i, j]), float(res["base"][i, j])
                f = abs(p) > PIX_FLAG or abs(b) > BASE_FLAG
                flagged += f
                pairs.append([name, lab[i], lab[j], round(p, 4), round(b, 4), "yes" if f else ""])
                rows.append([lab[i], lab[j], p, b])
                cls.append(["", "", "warn" if abs(p) > PIX_FLAG else "", "warn" if abs(b) > BASE_FLAG else ""])
        common = RP.table(["channel", "common-mode share of the noise variance", "pedestal drift over the image [ADU]"],
                          [[l, float(c), float(d)] for l, c, d in zip(lab, res["common"], res["drift"])])
        sections.append((f"{name} ({len(g)} image(s))", RP.images([png], out_dir) + common
                         + RP.table(["channel A", "channel B", "pixel corr.", "baseline corr."], rows, cls)))
    with open(os.path.join(out_dir, "pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "channel_a", "channel_b", "pixel_corr", "baseline_corr", "flagged"])
        w.writerows(pairs)
    RP.write(out_dir, "Correlated noise",
             [f"Images read at the same time (start within {SYNC_S:g} s, same size) and each image's own channels.",
              f"Pixel correlation: noise of pixels without charge (> {CHARGE_NSIG:g} sigma masked in every channel), "
              f"pixel by pixel; baseline correlation: row-to-row changes of the per-row pedestals (slow drifts are given "
              f"apart). Flagged: |pixel| > {PIX_FLAG}, "
              f"|baseline| > {BASE_FLAG} (placeholders). All pairs: pairs.csv."], sections)
    return [f"correlated noise (--correlated-noise): {len(sections)} group(s), {len(pairs)} channel pairs, {flagged} "
            f"flagged, in {out_dir} (study.json, pairs.csv)"]
