"""LED / hot-wire illumination (run_CICERO --illumination): how uniform the light is over each CCD and over the
array, and the gain from the photon-transfer method, for CCDs whose electron peaks cannot be resolved.

Per image and CCD (worker, on the pedestal-subtracted active area in ADU, rows from id_row_start, no masked columns):
  blocks      the area is cut into up to BLOCKS_Y x BLOCKS_X blocks; per block the mean and variance of the pixels
              after removing events (pixels above the block median + 6 robust sigma: tracks, hot pixels)
Per CCD (run_CICERO, over the run's images):
  level       mean charge [e-/pix with the CCD's fitted gain, and ADU]
  uniformity  block rms / mean [%], (max - min) / mean [%], the block map
  PTC gain    photon transfer: for Poisson light, var [ADU^2] = g mean [ADU] + read noise [ADU]^2 (+ PRNU (k mean)^2),
              so per block g = (var - noise^2) / mean; the median over blocks and images; with >= 3 different mean
              levels also a fit var - noise^2 = g mean + k^2 mean^2 (k: pixel response non-uniformity). Compare it
              with the comb gain where the peaks are resolved.
Per run: the array map (every module and CCD's mean level / the array median).
Outputs (out_dir/illumination/): illumination.csv (per image and CCD), blocks.csv, gains_ptc.json ({acm: {EXTn: g}},
usable as run_CICERO --gain-file), per CCD a PNG (block map, PTC), array.png, study.json (shown on campaign/studies.html).
"""
import csv
import json
import os

import numpy as np

BLOCKS_Y, BLOCKS_X = 8, 16


def worker_part(s, geo):
    """{EXTn: dict(mean_adu=[[...]], var_adu=[[...]], n=[[...]], gain, noise_adu)} from a summary with its arrays"""
    import native_pipeline as NP
    out = {}
    for e, c in sorted(s["ccds"].items()):
        ps = c.get("ps")
        if ps is None or "gain" not in c:
            continue
        act, _ = NP.regions(ps.shape, geo)
        act[:geo.get("id_row_start", 0), :] = False
        for col in c.get("masked_columns") or []:
            act[:, col] = False
        rows, cols = np.flatnonzero(act.any(1)), np.flatnonzero(act.any(0))
        if len(rows) < 2 or len(cols) < 2:
            continue
        sub = ps[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        ok = act[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        ny, nx = min(BLOCKS_Y, sub.shape[0] // 2 or 1), min(BLOCKS_X, sub.shape[1] // 2 or 1)
        ye, xe = np.linspace(0, sub.shape[0], ny + 1).astype(int), np.linspace(0, sub.shape[1], nx + 1).astype(int)
        M, V, N = np.full((ny, nx), np.nan), np.full((ny, nx), np.nan), np.zeros((ny, nx), int)
        for i in range(ny):
            for j in range(nx):
                x = sub[ye[i]:ye[i + 1], xe[j]:xe[j + 1]][ok[ye[i]:ye[i + 1], xe[j]:xe[j + 1]]]
                if x.size < 20:
                    continue
                med = np.median(x)
                rs = 1.4826 * np.median(np.abs(x - med)) or np.std(x) or 1.0
                x = x[x < med + 6 * rs]
                M[i, j], V[i, j], N[i, j] = float(np.mean(x)), float(np.var(x, ddof=1)), int(x.size)
        out[e] = dict(mean_adu=_l(M), var_adu=_l(V), n=N.tolist(), gain=float(c["gain"]),
                      noise_adu=float(c.get("noise_e", np.nan) * c["gain"]), resolved=bool(c.get("resolved")))
    return out


def _l(a):
    return [[None if not np.isfinite(v) else round(float(v), 5) for v in r] for r in a]


def _arr(a):
    return np.array([[np.nan if v is None else v for v in r] for r in a], float)


def ptc(points, noise_adu):
    """points: [(mean_adu, var_adu)] of blocks; returns dict(gain_median, gain_fit, prnu_k, n_levels)"""
    m = np.array([p[0] for p in points], float)
    v = np.array([p[1] for p in points], float) - (noise_adu if np.isfinite(noise_adu) else 0.0) ** 2
    ok = np.isfinite(m) & np.isfinite(v) & (m > 0)
    if ok.sum() < 3:
        return {}
    m, v = m[ok], v[ok]
    out = dict(gain_median=float(np.median(v / m)), n_blocks=int(ok.sum()))
    levels = np.unique(np.round(m / max(np.median(m), 1e-9), 1))
    out["n_levels"] = int(len(levels))
    if len(levels) >= 3:                                # var = g m + k^2 m^2
        A = np.vstack([m, m ** 2]).T
        (g, k2), *_ = np.linalg.lstsq(A, v, rcond=None)
        out.update(gain_fit=float(g), prnu_k=float(np.sqrt(k2)) if k2 > 0 else 0.0)
    return out


def write_all(out_dir, parts, acm_of, module_of):
    """parts: {stem: {EXTn: worker_part item}}; acm_of: {stem: acm}; module_of(acm, ext) -> name. Summary lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import report_page as RP
    os.makedirs(out_dir, exist_ok=True)
    rows, brows, per_ccd = [], [], {}
    for stem, exts in sorted(parts.items()):
        acm = acm_of.get(stem, 0)
        for e, p in sorted(exts.items()):
            M, V = _arr(p["mean_adu"]), _arr(p["var_adu"])
            g = p["gain"]
            mean = float(np.nanmean(M))
            rms = float(np.nanstd(M) / mean * 100) if mean else np.nan
            span = float((np.nanmax(M) - np.nanmin(M)) / mean * 100) if mean else np.nan
            pts = [(a, b) for a, b in zip(M.ravel(), V.ravel()) if np.isfinite(a) and np.isfinite(b)]
            pt = ptc(pts, p["noise_adu"])
            rows.append([stem, acm, module_of(acm, e), e, mean, mean / g if g else np.nan, rms, span, g,
                         p["resolved"], pt.get("gain_median"), pt.get("gain_fit"), pt.get("prnu_k")])
            for (i, j), a in np.ndenumerate(M):
                brows.append([stem, e, i, j, a, V[i, j], a / g if g else np.nan])
            d = per_ccd.setdefault((acm, e), dict(points=[], maps=[], noise=p["noise_adu"], gain=g, resolved=p["resolved"]))
            d["points"] += pts
            d["maps"].append((stem, M / g if g else M))
    with open(os.path.join(out_dir, "illumination.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "acm", "module", "ext", "mean_adu", "mean_e", "block_rms_pct", "block_span_pct",
                    "fit_gain", "peaks_resolved", "ptc_gain_median", "ptc_gain_fit", "prnu_k"])
        w.writerows(rows)
    with open(os.path.join(out_dir, "blocks.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "ext", "block_row", "block_col", "mean_adu", "var_adu", "mean_e"])
        w.writerows(brows)
    gains, pngs, trows = {}, [], []
    for (acm, e), d in sorted(per_ccd.items()):
        pt = ptc(d["points"], d["noise"])
        g = pt.get("gain_fit", pt.get("gain_median"))
        if g:
            gains.setdefault(str(acm), {})[e] = round(g, 5)
        trows.append([module_of(acm, e), acm, e, d["gain"], d["resolved"], pt.get("gain_median"), pt.get("gain_fit"),
                      pt.get("prnu_k"), pt.get("n_levels")])
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        stem, mp = d["maps"][-1]
        im = ax[0].imshow(mp, aspect="auto", origin="lower", cmap="viridis")
        fig.colorbar(im, ax=ax[0], label="mean charge [e-/pix]" if d["gain"] else "ADU")
        ax[0].set(title=f"{module_of(acm, e)} {e}: blocks of {stem[-28:]}", xlabel="block (columns)", ylabel="block (rows)")
        if d["points"]:
            P = np.array(d["points"])
            ax[1].plot(P[:, 0], P[:, 1] - (d["noise"] if np.isfinite(d["noise"]) else 0) ** 2, ".", ms=3)
            xs = np.linspace(0, P[:, 0].max(), 50)
            if g:
                ax[1].plot(xs, g * xs, "--", lw=1, label=f"PTC gain {g:.3f} ADU/e-")
            if d["resolved"] and d["gain"]:
                ax[1].plot(xs, d["gain"] * xs, ":", lw=1, label=f"comb gain {d['gain']:.3f}")
            ax[1].legend(fontsize=8)
        ax[1].set(xlabel="block mean [ADU]", ylabel="block variance - noise^2 [ADU^2]", title="photon transfer")
        fig.tight_layout()
        png = os.path.join(out_dir, f"ccd_{module_of(acm, e)}_{e}.png")
        fig.savefig(png, dpi=95)
        plt.close(fig)
        pngs.append(png)
    with open(os.path.join(out_dir, "gains_ptc.json"), "w") as fh:
        json.dump(gains, fh, indent=1)
    # the array map: every module and CCD's mean level / the array median
    lev = {}
    for r in rows:
        lev.setdefault((r[2], r[3]), []).append(r[5] if np.isfinite(r[5]) else r[4])
    mods = sorted({k[0] for k in lev})
    exts = sorted({k[1] for k in lev})
    A = np.array([[np.nanmean(lev.get((m, e), [np.nan])) for e in exts] for m in mods])
    if A.size:
        A = A / np.nanmedian(A)
        fig, ax = plt.subplots(figsize=(1.2 * len(exts) + 3, 0.35 * len(mods) + 2))
        im = ax.imshow(A, aspect="auto", cmap="coolwarm", vmin=0.5, vmax=1.5)
        ax.set_xticks(range(len(exts)), exts)
        ax.set_yticks(range(len(mods)), mods)
        for (i, j), v in np.ndenumerate(A):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, label="mean level / array median")
        ax.set_title("illumination over the array")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "array.png"), dpi=95)
        plt.close(fig)
    RP.write(out_dir, "Illumination (LED / hot wire)",
             ["Mean level and uniformity of the light per CCD (blocks of the active area, events removed), the array map,",
              "and the gain from photon transfer (var - noise^2 = g mean). gains_ptc.json can be given to --gain-file.",
              "Files: illumination.csv, blocks.csv, gains_ptc.json."],
             [("Array", RP.images([os.path.join(out_dir, "array.png")], out_dir) if A.size else "no data"),
              ("Per image and CCD", RP.table(["image", "acm", "module", "ext", "mean ADU", "mean e-", "block rms %",
                                              "block span %", "fit gain", "peaks resolved", "PTC gain (median)",
                                              "PTC gain (fit)", "PRNU k"], rows)),
              ("PTC gain per CCD", RP.table(["module", "acm", "ext", "fit gain", "peaks resolved", "PTC gain (median)",
                                             "PTC gain (fit)", "PRNU k", "levels"], trows)),
              ("Block maps and photon transfer", RP.images(pngs, out_dir))])
    return [f"illumination (--illumination): {len(rows)} CCD-images, {len(per_ccd)} CCDs in {out_dir} (study.json; "
            f"PTC gains for --gain-file: gains_ptc.json, {sum(len(v) for v in gains.values())} CCDs)"]
