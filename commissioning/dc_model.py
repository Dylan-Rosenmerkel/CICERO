"""Dark current split into its parts (run_CICERO --dc-model), for the Phase 2 runs: serial register (SR) vs active
area from images with different binnings, and the dark-current rate from images with different exposures.

Assumed model (the group's own is not fixed yet; the numbers behind every fit are in the CSV, so another model can be
fitted to them): the dark charge of one binned pixel, lambda [e-] (the CCD's dark-current fit), is
    lambda = a * NPBIN * NSBIN  +  b * NSBIN  +  c
  a  active-area charge per unbinned pixel (exposure and the time spent crossing the CCD during the readout)
  b  serial-register charge per column summed into the summing well (horizontal binning sums NSBIN register cells)
  c  charge per read that does not scale with the binning (summing well, output stage, clock-induced)
Points used: CCDs whose electron peaks are resolved and whose dark charge has an error below half its value (others
are listed, not fitted); weighted by 1 / error^2. Fitted per CCD when the design has rank 3 (at least
three binnings that vary both NPBIN x NSBIN and NSBIN, e.g. the slides' SR runs 100x1 .. 100x10 plus the active-area
runs 1x1 .. 30x1); with fewer, the parts it can separate: only NSBIN varies (NPBIN fixed): lambda = NSBIN (a NPBIN +
b) + c; only NPBIN varies: lambda = a NPBIN + (b + c).
Exposure: images of one setting (binning, size, skips) with >= 2 different EXPOSURE: lambda = r EXPOSURE + lambda_0
-> the dark-current rate
r / (NPBIN NSBIN) in e-/pix/day per unbinned pixel, lambda_0 = the charge made without exposure (readout).
Direct SR measures (image metrics, CCDs whose peaks are resolved): dark charge in the overscan columns (empty SR
cells), in the rows read after the last CCD row (charge collected while crossing the CCD during the readout only), in
the first and last third of the active columns.
Outputs (out_dir/dc_model/): points.csv (every image and CCD: binning, exposure, readout time, lambda, the direct
measures), fits.csv (per CCD: a, b, c with errors, rate, lambda_0), per CCD a PNG, index.html.
"""
import csv
import datetime
import os

import numpy as np

DAY = 86400.0


def _t(s):
    try:
        return datetime.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


def points(images, module_of):
    """images: [dict(stem, acm, meta, ccds, metrics)] -> [point dict] per image and CCD with a dark-current fit"""
    out = []
    for im in images:
        m = im["meta"]
        pb, sb = int(m.get("NPBIN", 1) or 1), int(m.get("NSBIN", 1) or 1)
        t0, t1 = _t(m.get("DATEINI")), _t(m.get("DATEEND"))
        ro = (t1 - t0).total_seconds() if t0 and t1 else np.nan
        for e, c in sorted(im["ccds"].items()):
            if "dc_e" not in c:
                continue
            mt = (im.get("metrics") or {}).get(e, {})
            err = _err(c)
            use = bool(c.get("resolved")) and err is not None and err < 0.5 * abs(float(c["dc_e"]))
            out.append(dict(image=im["stem"], acm=im["acm"], module=module_of(im["acm"], e), ext=e, npbin=pb, nsbin=sb,
                            ndcm=m.get("NDCM"), used=use,
                            exposure_s=float(m.get("EXPOSURE", 0) or 0), readout_s=ro, nrow=m.get("NROW"),
                            ncol=m.get("NCOL"), lam=float(c["dc_e"]), lam_err=err,
                            lam_overscan_cols=mt.get("lam_overscan_cols"), lam_extra_rows=mt.get("lam_extra_rows"),
                            lam_cols_first=mt.get("lam_cols_first"), lam_cols_last=mt.get("lam_cols_last")))
    return out


def _err(c):
    try:
        return float(c["fits"]["final"]["lam"][1] / c["gain"])
    except (KeyError, TypeError, IndexError):
        return None


def fit_binning(pts):
    """dict(model, a, b, c, errors, n) of lambda vs binning for one CCD (see the module text)"""
    pts = [p for p in pts if p.get("used", True)]
    P = np.array([[p["npbin"] * p["nsbin"], p["nsbin"], 1.0] for p in pts], float)
    y = np.array([p["lam"] for p in pts], float)
    if len(pts) < 2:
        return {}
    uniq = {tuple(r) for r in P[:, :2]}
    if np.linalg.matrix_rank(P) == 3 and len(uniq) >= 3:
        cols, names, model = [0, 1, 2], ["a", "b", "c"], "a NPBIN NSBIN + b NSBIN + c"
    elif len({p["npbin"] for p in pts}) == 1 and len({p["nsbin"] for p in pts}) > 1:
        cols, names, model = [1, 2], ["a NPBIN + b", "c"], "NSBIN (a NPBIN + b) + c (NPBIN fixed)"
    elif len({p["nsbin"] for p in pts}) == 1 and len({p["npbin"] for p in pts}) > 1:
        P = np.array([[p["npbin"], 1.0] for p in pts], float)
        cols, names, model = [0, 1], ["a NSBIN", "b NSBIN + c"], "a NPBIN (NSBIN fixed) + (b NSBIN + c)"
    else:
        return {}
    A = P[:, cols]
    w = np.array([1.0 / max(p.get("lam_err") or 1.0, 1e-9) for p in pts])
    coef, res, rank, _ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    dof = max(len(y) - len(cols), 1)
    chi2 = float(np.sum(((A @ coef - y) * w) ** 2))
    s2 = max(chi2 / dof, 1.0) if len(y) > len(cols) else 1.0      # errors scaled by sqrt(chi2/ndf) when it is > 1
    try:
        cov = s2 * np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(len(cols), np.nan)
    return dict(model=model, n=len(pts), chi2ndf=chi2 / dof if len(y) > len(cols) else None,
                **{n: float(v) for n, v in zip(names, coef)},
                **{f"{n} err": float(v) for n, v in zip(names, err)})


def fit_exposure(pts):
    """{(npbin, nsbin): dict(rate per unbinned pixel per day, lambda_0, n)} for binnings with >= 2 exposures"""
    out = {}
    by = {}
    for p in pts:
        if p.get("used", True):
            by.setdefault((p["npbin"], p["nsbin"], p.get("nrow"), p.get("ncol"), p.get("ndcm")), []).append(p)
    for (pb, sb, *_), ps in by.items():
        x = np.array([p["exposure_s"] for p in ps])
        if len(set(x)) < 2:
            continue
        y = np.array([p["lam"] for p in ps])
        k, l0 = np.polyfit(x, y, 1)
        out[(pb, sb, ps[0].get("nrow"), ps[0].get("ncol"))] = dict(rate_e_per_pix_day=float(k * DAY / (pb * sb)), lambda_0=float(l0), n=len(ps),
                             exposures_h=sorted({round(v / 3600, 2) for v in x}))
    return out


def write_all(out_dir, images, module_of):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import report_page as RP
    os.makedirs(out_dir, exist_ok=True)
    pts = points(images, module_of)
    keys = ["image", "module", "acm", "ext", "used", "npbin", "nsbin", "ndcm", "exposure_s", "readout_s", "nrow", "ncol", "lam",
            "lam_err", "lam_overscan_cols", "lam_extra_rows", "lam_cols_first", "lam_cols_last"]
    with open(os.path.join(out_dir, "points.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        w.writerows([[p.get(k) for k in keys] for p in pts])
    per = {}
    for p in pts:
        per.setdefault((p["module"], p["ext"]), []).append(p)
    frows, pngs = [], []
    for (mod, e), ps in sorted(per.items()):
        fb, fe = fit_binning(ps), fit_exposure(ps)
        frows.append([mod, e, len(ps), fb.get("model", "not enough binnings"),
                      *[fb.get(k) for k in ("a", "a err", "b", "b err", "c", "c err")],
                      "; ".join(f"{nr}x{nc} {pb}x{sb}: {v['rate_e_per_pix_day']:.3g} e-/pix/day, lambda_0 {v['lambda_0']:.3g}"
                                for (pb, sb, nr, nc), v in sorted(fe.items(), key=str)) or "-",
                      ", ".join(p["image"][-25:] for p in ps if not p.get("used", True)) or "-"])
        fig, ax = plt.subplots(1, 3, figsize=(16, 4))
        pu = [p for p in ps if p.get("used", True)] or ps
        area = np.array([p["npbin"] * p["nsbin"] for p in pu])
        lam = np.array([p["lam"] for p in pu])
        sc = ax[0].scatter(area, lam, c=[p["nsbin"] for p in pu], cmap="viridis", s=18)
        fig.colorbar(sc, ax=ax[0], label="NSBIN")
        if fb.get("model", "").startswith("a NPBIN NSBIN"):
            for sb in sorted({p["nsbin"] for p in ps}):
                xs = np.linspace(0, area.max(), 50)
                ax[0].plot(xs, fb["a"] * xs + fb["b"] * sb + fb["c"], lw=0.8)
        ax[0].set(xscale="symlog", xlabel="NPBIN x NSBIN (unbinned pixels per binned pixel)", ylabel="lambda [e-/binned pix]",
                  title=f"{mod} {e}: {fb.get('model', 'binning model: not enough binnings')}")
        for (pb, sb, nr, nc), v in sorted(fe.items(), key=str):
            sel = [p for p in ps if (p["npbin"], p["nsbin"], p.get("nrow"), p.get("ncol")) == (pb, sb, nr, nc) and p.get("used", True)]
            ax[1].plot([p["exposure_s"] / 3600 for p in sel], [p["lam"] for p in sel], "o", label=f"{nr}x{nc} {pb}x{sb}")
        ax[1].set(xlabel="exposure [h]", ylabel="lambda [e-/binned pix]", title="dark charge vs exposure")
        for k, lab in (("lam", "active (fit)"), ("lam_overscan_cols", "overscan columns (SR)"),
                       ("lam_extra_rows", "rows after the CCD"), ("lam_cols_first", "first third of columns"),
                       ("lam_cols_last", "last third of columns")):
            sel = [(p["nsbin"], p[k]) for p in ps if p.get(k) is not None]
            if sel:
                ax[2].plot(*zip(*sorted(sel)), "o-", ms=4, label=lab)
        ax[2].set(xlabel="NSBIN", ylabel="lambda [e-/binned pix]", title="direct serial-register measures")
        for a in ax[1:]:
            if a.lines:
                a.legend(fontsize=7)
        fig.tight_layout()
        png = os.path.join(out_dir, f"ccd_{mod}_{e}.png")
        fig.savefig(png, dpi=90)
        plt.close(fig)
        pngs.append(png)
    fkeys = ["module", "ext", "images", "model", "a", "a err", "b", "b err", "c", "c err", "exposure fits", "not used"]
    with open(os.path.join(out_dir, "fits.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fkeys)
        w.writerows(frows)
    RP.write(os.path.join(out_dir, "index.html"), "Dark current: serial register vs active area",
             ["Assumed model (to be replaced by the group's): lambda per binned pixel = a NPBIN NSBIN + b NSBIN + c",
              "(a: active area per unbinned pixel, b: serial register per column summed, c: per read). Every point is in "
              "points.csv, so another model can be fitted.",
              "Exposure fits: lambda = rate x exposure + lambda_0 for each binning with >= 2 exposures."],
             [("Fits per CCD", RP.table(fkeys, frows)), ("Plots per CCD", RP.images(pngs, out_dir)),
              ("Every image and CCD", RP.table(keys, [[p.get(k) for k in keys] for p in pts]))])
    return [f"dark-current model (--dc-model): {len(pts)} CCD-images, {len(per)} CCDs, "
            f"{sum(1 for r in frows if r[3] != 'not enough binnings')} binning fit(s), in {out_dir} (index.html, fits.csv)"]
