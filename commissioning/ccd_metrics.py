"""Image-based commissioning metrics of every CCD of one averaged image (computed once per image, stored in the
campaign record, judged against the criteria when the overview pages are written).

Per CCD (pedestal = overscan median per row, or the active region's when there is no overscan; e- with the CCD's
fitted gain):
  baseline    overscan level per row: robust rms of row-to-row changes, the largest step [ADU and in units of that
              rms, so that it means the same at 1 skip and at 1000], the drift over the image [ADU]; overscan noise [ADU]
  columns     dark charge per column from the fraction of 0e- pixels (robust to events); hot columns = more than
              5 robust sigma and HOT_COL_MIN_E above a running median over 31 columns (gradients and glow are not
              columns); glow index = dark charge of the last 10 % of the active columns (next to the amplifier) / the
              median
  saturation  pixels at the extension's maximum value (counted when >= 3)
  level       baseline_level_adu: the median pedestal (for drifts over a run: run_CICERO --scan time)
  dark charge (CCDs whose electron peaks are resolved; from the fraction of 0e- pixels, robust to events)
              lam_overscan_cols: in the overscan columns (empty serial-register cells: serial-register charge only);
              lam_cols_first / lam_cols_last: in the first / last third of the active columns (the charge waits longer
              in the serial register on one side); lam_extra_rows: in the rows read after the last CCD row (charge
              collected while crossing the CCD during the readout, no exposure)
  CTI         first look from the charge deferred behind bright pixels (> CTI_MIN_E, local maxima): deferred_x / _y =
              sum of (charge in the pixel after - the pixel before) / sum of the pixel charges (pixels with another
              deposit next to them, asymmetry > 30 %, left out); cti_x / cti_y = that / the mean
              number of transfers (x: columns to the amplifier at the high-column side, y: rows to the serial
              register at row 0). Diffusion is symmetric, so only CTI makes the asymmetry; needs many bright pixels
              (sources, muons), else not given
Per image (the CCDs of one module are read at the same time):
  crosstalk   victim pixel ADU vs source charge [e-] where the source has > XT_SOURCE_E and the victim no event of
              its own (> 20 e-): slope with an intercept (the victim's dark-charge level and pedestal residual are
              not crosstalk), in e- per e-, with its error
These read the image file once more (the engine's arrays are not reused here; see CICERO/docs/CICERO_efficiency_notes.md).
"""
import math

import numpy as np

HOT_COL_MIN_E = 0.05          # a hot column has at least this much extra dark charge per pixel [e-]
XT_SOURCE_E = 200.0           # source pixels used for crosstalk [e-]
XT_MIN_NSIG = 5.0             # a crosstalk coefficient is significant at >= this many sigma
CTI_MIN_E = 100.0             # bright pixels used for the CTI estimate [e-]
CTI_MIN_N = 30                # fewest bright pixels for a CTI estimate


def regions(h0, shape):
    """(first active column, first overscan column) from the header (PRESCAN, PHYSCOL - NCOLPRE + PRESCAN; binned)."""
    ncol = shape[1]
    nsbin = int(h0.get("NSBIN", 1) or 1)
    pre = int(h0.get("PRESCAN", 0) or 0) // nsbin
    if all(k in h0 for k in ("PHYSCOL", "NCOLPRE", "PRESCAN")):
        ovs = int(round((h0["PHYSCOL"] - h0["NCOLPRE"] + h0["PRESCAN"]) / nsbin))
    else:
        ovs = ncol
    return min(pre, ncol - 1), min(max(ovs, pre + 1), ncol)


def lam0(q):
    """dark charge [e- / pix] from the fraction of pixels below 0.5 e- (Poisson zero term; robust to events)"""
    if q.size < 100:
        return None
    f0 = float(np.mean(q < 0.5))
    return float(-math.log(f0)) if f0 > 0 else None


def deferred(q, amp_cols):
    """CTI first look on a charge image q [e-] (rows from the serial register, columns with the amplifier at the
    high side): dict(deferred_x, deferred_y, cti_x, cti_y, n_cti_pixels) or {} with too few bright pixels"""
    if q.shape[0] < 5 or q.shape[1] < 5:
        return {}
    c = q[1:-1, 1:-1]
    nb = [q[:-2, 1:-1], q[2:, 1:-1], q[1:-1, :-2], q[1:-1, 2:]]
    sel = (c > CTI_MIN_E) & np.all([c >= x for x in nb], axis=0)
    if sel.sum() < CTI_MIN_N:
        return {}
    up, down, left, right = (x[sel] for x in nb)
    qc = c[sel]
    clean = (np.abs(left - right) < 0.3 * qc) & (np.abs(down - up) < 0.3 * qc)   # no other deposit next to it
    if clean.sum() < CTI_MIN_N:
        return {}
    r, k = (x[clean] for x in np.nonzero(sel))
    qc, up, down, left, right = (x[clean] for x in (qc, up, down, left, right))
    fx, fy = (left - right) / qc, (down - up) / qc       # read later = further from the amplifier / serial register
    nx = float(np.mean(amp_cols - (k + 1)))
    ny = float(np.mean(r + 1)) + 1.0
    out = dict(n_cti_pixels=int(clean.sum()), deferred_x=float(np.sum(left - right) / np.sum(qc)),
               deferred_y=float(np.sum(down - up) / np.sum(qc)),
               deferred_x_err=float(np.std(fx) / math.sqrt(fx.size)), deferred_y_err=float(np.std(fy) / math.sqrt(fy.size)))
    out["cti_x"] = out["deferred_x"] / max(nx, 1.0)
    out["cti_y"] = out["deferred_y"] / max(ny, 1.0)
    return out


def image_metrics(path, gains, geo=None, resolved=None):
    """({ext: metrics}, {'EXTa->EXTb': [coefficient, error]}) of one image. gains: {ext: gain [ADU/e-] or None}
    (CCDs without a gain get only the ADU metrics). geo: (first active column, first overscan column[, first overscan
    row]) if known; rows from the first overscan row on (readout dark charge only) are left out of the charge metrics.
    resolved: {ext: True} for CCDs whose electron peaks are resolved (the 0e- dark-charge metrics need them)."""
    from astropy.io import fits
    from scipy.ndimage import median_filter
    out, charge, gain_of = {}, {}, {}
    with fits.open(path) as hd:
        h0 = hd[0].header
        exts = [(i, np.asarray(h.data, float)) for i, h in enumerate(hd)
                if i > 0 and h.data is not None and np.ndim(h.data) == 2]
    for n, raw in exts:
        e = f"EXT{n}"
        a0, o0, r1 = (tuple(geo) + (raw.shape[0],))[:3] if geo else regions(h0, raw.shape) + (raw.shape[0],)
        has_ovs = o0 < raw.shape[1] - 2
        base = np.median(raw[:, o0:], axis=1) if has_ovs else np.median(raw[:, a0:o0], axis=1)
        ps = raw - base[:, None]
        m = {"baseline_level_adu": float(np.median(base))}
        d = np.diff(base)
        if d.size:
            m["baseline_row_rms_adu"] = float(1.4826 * np.median(np.abs(d - np.median(d))))
            m["baseline_max_step_adu"] = float(np.max(np.abs(d)))
            rms = 1.4826 * np.median(np.abs(d - np.median(d)))
            if rms > 0:                               # the largest step in units of the row-to-row scatter
                m["baseline_step_nsigma"] = float(np.max(np.abs(d - np.median(d))) / rms)
        if base.size > 2:
            m["baseline_drift_adu"] = float(np.polyfit(np.arange(base.size), base, 1)[0] * base.size)
        if has_ovs:
            ov = ps[:, o0:]
            m["overscan_noise_adu"] = float(1.4826 * np.median(np.abs(ov - np.median(ov))))
        top = raw.max()
        nsat = int(np.sum(raw >= top))
        m["saturated_pixels"] = nsat if nsat >= 3 else 0
        g = gains.get(e)
        if g:
            q = ps[:r1, a0:o0] / g
            charge[e], gain_of[e] = q, g
            f0 = np.mean(q < 0.5, axis=0)
            with np.errstate(divide="ignore"):
                lam_c = -np.log(np.clip(f0, 1e-6, 1))
            med = float(np.median(lam_c))
            trend = median_filter(lam_c, size=31, mode="nearest")
            resid = lam_c - trend
            spread = 1.4826 * np.median(np.abs(resid)) + math.sqrt(max(med, 1e-6) / q.shape[0])
            hot = (resid > 5 * spread) & (resid > HOT_COL_MIN_E) if med > 1e-4 else np.zeros(lam_c.size, bool)
            m["hot_columns"] = int(hot.sum())
            m["hot_column_list"] = [int(c + a0) for c in np.flatnonzero(hot)][:20]
            m["usable_columns_pct"] = float(100 * (1 - hot.mean()))
            k = max(int(0.1 * lam_c.size), 3)
            if med > 1e-4:
                m["glow_index"] = float(np.median(lam_c[-k:]) / med)
            if (resolved or {}).get(e):
                third = max(q.shape[1] // 3, 1)
                extra = {"lam_overscan_cols": lam0(ps[:r1, o0:] / g) if has_ovs else None,
                         "lam_cols_first": lam0(q[:, :third]), "lam_cols_last": lam0(q[:, -third:]),
                         "lam_extra_rows": lam0(ps[r1:, a0:o0] / g) if r1 < raw.shape[0] else None}
                m.update({k: v for k, v in extra.items() if v is not None})
            m.update(deferred(q, o0 - a0))
        out[e] = m
    xt = {}
    for s_e, qs in charge.items():
        sel = qs > XT_SOURCE_E
        if sel.sum() < 30:
            continue
        for v_e, qv_e in charge.items():
            if v_e == s_e or qv_e.shape != qs.shape:
                continue
            use = sel & ~(qv_e > 20)
            if use.sum() < 30:
                continue
            x, y = qs[use], qv_e[use] * gain_of[v_e]
            xm, ym = x.mean(), y.mean()
            sxx = float(np.sum((x - xm) ** 2))
            if sxx <= 0:
                continue
            c = float(np.sum((x - xm) * (y - ym)) / sxx)
            err = float(np.std(y - ym - c * (x - xm)) / math.sqrt(sxx))
            xt[f"{s_e}->{v_e}"] = [c / gain_of[v_e], err / gain_of[v_e]]
    return out, xt
