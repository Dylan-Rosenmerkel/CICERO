"""Level-0 and level-1 raw skipper-CCD data for run_CICERO.

The DAQ writes one binary file per channel, <name>.RJ45ADCDATA<ch>, next to <name>.meta (JSON: the settings that
the FITS header of an image carries):

  L0  traces (trace_*): raw ADC samples of the video signal (15 MHz) with the pedestal / signal window flags and
      the inline per-skip window sums; psd_*: raw samples without windows (for noise spectra).
      -> decoded and checked (inline sums = sums of the flagged raw samples), plots and an interactive viewer
         (L0/<name>/), a summary per trace. Traces are not images: nothing goes into the image pipeline.
  L1  images (*_<R>x<C>x<S>_<B1>x<B2>_L1_*, binned or not): the pedestal and signal window sums of EVERY skip of
      every pixel.
      -> FITS images like the DAQ's averaged images (avg_img_*.fits: header from the .meta, one image extension
         per channel in channel order, pixel = mean over skips of (pedestal - signal) / n in ADU), one per number of
         skips N (the first N skips after --l1-skip-first), written to L1/ and run through the pipeline like any
         image; afterwards noise and gain against N (L1/noise_vs_skips.*) and the fits of every N side by side
         (L1/compare/, compare_dcfit_vs_skips.py).

The file readers are copies of ccd_opt_ml's (raw_levels/, utils/sync_from_ccd_opt_ml.py): decode_trace,
trace_regions, plot_trace, view_trace for L0; for L1 the layout of decode_l1 (also skip_noise_L1.py), read here row
by row (a full L1 image holds 4 x skips words per pixel: GBs), keeping only the sums needed for the requested N.
Binned level-1 images are read too: a row starts after its run of LINE markers (one per vertical shift, NPBIN of
them), and the per-pixel record is the same as unbinned; NCOL (name / .meta) is already the number of binned columns.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = os.path.join(HERE, "raw_levels")
SW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CICERO/
for _p in ("commissioning", "clustering", "engine"):          # CICERO's own modules first on the path
    _p = os.path.join(SW_DIR, _p)
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
if LEVELS not in sys.path:
    sys.path.insert(0, LEVELS)

RAW_RE = re.compile(r"\.RJ45ADCDATA(\d)$")
CSV_RE = re.compile(r"^(trace|psd)_ch(\d)_.*\.csv$")     # traces written as text by the older DAQ (basic tests)


def kind(path):
    """'L0' (trace_ / psd_ files), 'L1' (level-1 images), 'raw' (another DAQ binary, e.g. an L2 image: use its
    avg_*.fits), 'csv' (a trace_ch<k>_ / psd_ch<k>_ .csv trace) or None (not a DAQ file)."""
    n = os.path.basename(path)
    if CSV_RE.match(n):
        return "csv"
    if not RAW_RE.search(n):
        return None
    if n.startswith(("trace_", "psd_")) or "_L0_" in n:
        return "L0"
    return "L1" if "_L1_" in n else "raw"


def channel_of(path):
    """Channel number of a trace file (.RJ45ADCDATA<k>, trace_ch<k>_...csv)."""
    m = RAW_RE.search(path)
    return int(m.group(1)) if m else int(CSV_RE.match(os.path.basename(path)).group(2))


def load_trace(path):
    """decode_trace's DecodedTrace of a DAQ binary, or of a .csv trace (columns clk, V2, H2, TG, OG, SW, DG, RU, RD,
    val at 15 MHz, as the basic-test scripts read them). A .csv has no inline window sums: they are made from the
    samples in the RD / RU windows, one record per window, so skips() and skip_cycles() work as for a binary."""
    from decode_trace import DecodedTrace, _window_runs, decode_trace
    if not CSV_RE.match(os.path.basename(path)):
        return decode_trace(path)
    import pandas as pd
    d = pd.read_csv(path)
    v = d["val"].to_numpy(np.int32)
    rd = d["RD"].to_numpy(bool) if "RD" in d else np.zeros(len(v), bool)
    ru = d["RU"].to_numpy(bool) if "RU" in d else np.zeros(len(v), bool)
    for mask in (rd, ru):                                # a window cut by the start or end of the recording: not used
        if mask.size and mask[0] and not mask.all():
            mask[:np.argmin(mask)] = False
        if mask.size and mask[-1] and not mask.all():
            mask[len(mask) - np.argmin(mask[::-1]):] = False
    wins = []
    for sig, mask in ((False, rd), (True, ru)):
        if mask.any():
            a, b = _window_runs(mask)
            wins += [(s, e, sig) for s, e in zip(a, b)]
    wins.sort()
    paired = []                                          # pedestal -> signal pairs (a window without its partner is not used)
    for i, w in enumerate(wins):
        if not w[2] and i + 1 < len(wins) and wins[i + 1][2]:
            paired += [w, wins[i + 1]]
    wins = paired
    csum = np.r_[0, np.cumsum(v, dtype=np.int64)]
    starts = np.array([w[0] for w in wins], int)
    ends = np.array([w[1] for w in wins], int)
    is_sig = np.array([w[2] for w in wins], bool)
    pix = np.zeros(len(wins), np.int16)                  # pixel = position in the readout (as pixel_segments)
    k = 0
    for i in range(len(wins)):
        pix[i] = k % 16
        if not is_sig[i] and (i + 1 == len(wins) or not is_sig[i + 1]):
            k += 1
    flags = (rd.astype(np.uint16) | (ru.astype(np.uint16) << 1))
    e = np.empty(0, np.uint32)

    class CsvTrace(DecodedTrace):
        def pixel_segments(self):
            """as decode_trace; a sequencer without the extra pedestal per pixel (pedestal / signal pairs only): the
            pixels are split where the gap to the next window is more than twice the usual skip cycle"""
            seg = DecodedTrace.pixel_segments(self)
            if len(seg) > 1 or not len(starts):
                return seg
            gap = np.diff(starts)
            if not len(gap):
                return seg
            cyc = np.median(gap[:-1:2] + gap[1::2]) if len(gap) > 1 else gap[0]      # pedestal -> next pedestal
            cut = [i + 1 for i in np.flatnonzero(gap > 2 * cyc) if not is_sig[i + 1]]
            b = [0] + cut + [len(starts)]
            return [(x, y) for x, y in zip(b[:-1], b[1:]) if y > x]

        def quality_problems(self):
            """as decode_trace, without the checks of the inline sums (a .csv has none: they are made here) and
            without a pixel count that differs only for the first or last pixel (cut by the recording)"""
            seg = self.pixel_segments()
            n = np.array([y - x for x, y in seg])
            inner_ok = len(n) < 3 or n[1:-1].min() == n[1:-1].max()
            return [q for q in DecodedTrace.quality_problems(self) if not q.startswith(("inline sums", "pixels have different"))
                    and "inline pedestal records" not in q] + ([] if inner_ok else [f"pixels have different numbers of windows ({n.min()} to {n.max()})"])

    return CsvTrace(path=str(path), keywords=e, values=v, rd=rd, ru=ru, flags=flags, l1_pixel=pix,
                        l1_is_signal=is_sig, l1_n=(ends - starts).astype(np.int64),
                        l1_sum=(csum[ends] - csum[starts]) if len(wins) else np.empty(0, np.int64),
                        other_index=np.empty(0, int), other=e)


def base_of(path):
    """<dir>/<name> of a DAQ binary (without .RJ45ADCDATA<ch>)."""
    return RAW_RE.sub("", path)


def read_meta(base):
    """The .meta JSON next to the binaries ({} if missing)."""
    p = base + ".meta"
    return json.load(open(p)) if os.path.isfile(p) else {}


# =============================================================================
# L1 -> FITS images with N skips
# =============================================================================
def default_skips(nskip):
    """1, 2, 5, 10, 20, 50, ... up to nskip, and nskip itself."""
    out, d = [], 1
    while d <= nskip:
        out += [v * d for v in (1, 2, 5) if v * d <= nskip]
        d *= 10
    return sorted(set(out + [nskip]))


def parse_skips(text, nskip, skip_first):
    """--l1-skips: 'auto' (default_skips) or a comma list; 'all' = every skip after skip_first. Returns the N that
    fit into the image (sorted) and the ones that do not."""
    avail = nskip - skip_first
    if text in (None, "", "auto"):
        want = default_skips(avail)
    else:
        want = sorted({avail if v.strip() == "all" else int(v) for v in text.split(",") if v.strip()})
    return [n for n in want if 0 < n <= avail], [n for n in want if n > avail or n <= 0]


CDS_MODES = ("standard", "cts")
SKIPVAR_K = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)   # first skips left out for the skip-variance study (NDCMPRE);
                                                         # only those leaving >= 20 skips (fewer: a noisy variance)


def skip_values(pm, sm, cds="standard"):
    """per-skip pixel values [ADU] from the pedestal / signal window means (pixels x skips):
    standard CDS  P_k - S_k;
    cts           resetless readout, correlated triple sampling: (P_k + P_k+1) / 2 - S_k (the pedestals before and
                  after the signal, so a drifting baseline, e.g. the output's ramp without a reset, cancels to first
                  order); the last skip's P_k+1 is extrapolated linearly from P_k-1, P_k."""
    if cds == "standard":
        return pm - sm
    if cds != "cts":
        raise ValueError(f"cds {cds!r}: one of {CDS_MODES}")
    nxt = np.empty_like(pm)
    nxt[:, :-1] = pm[:, 1:]
    nxt[:, -1] = 2 * pm[:, -1] - pm[:, -2] if pm.shape[1] > 1 else pm[:, -1]
    return (pm + nxt) / 2 - sm


def choose_cds(path, ncol, nskip, skip_first, rows=12):
    """'auto': the per-skip formula whose averaged pixels (all skips) spread less from pixel to pixel on the first rows
    of one channel (robust: 1.4826 MAD after each row's median, so events do not count), and both spreads [ADU]. With a
    reset before every skip, cts adds the reset noise (several times worse on the 2026-10-06 standard file); in a
    resetless readout, standard CDS leaves each pixel the ramp of its baseline as an offset (worse). Returns (mode,
    {mode: spread})."""
    s = {}
    m = nskip - skip_first
    for mode in CDS_MODES:
        means, nr, _, _ = l1_skip_means(path, ncol, nskip, skip_first, [m], mode, max_rows=rows)
        x = means[m]
        if not nr or not np.isfinite(x).any():
            s[mode] = float("inf")
            continue
        x = x - np.nanmedian(x, axis=1, keepdims=True)
        s[mode] = float(1.4826 * np.nanmedian(np.abs(x)))
    return min(s, key=s.get), s


def l1_skip_means(path, ncol, nskip, skip_first, ns, cds="standard", max_rows=None):
    """Mean over skips [skip_first, skip_first + N) of every pixel, for every N in ns, from one channel's level-1
    file, read row by row (memory map). Layout and checks as decode_l1.read_l1 (skip headers, EPIX, per-skip sums
    against the trailer's sum; window means with each window's own sample count); per-skip values by skip_values
    (cds: standard or cts). Returns ({N: (rows, ncol) array [ADU], nan where a pixel fails a check}, complete rows,
    problems); a row cut by the end of the file is left out."""
    import decode_l1 as L1
    w = np.memmap(path, dtype=">u4", mode="r")
    pix = 4 * nskip + 2 + L1.TRAILER
    head = np.asarray(w[:256], np.int64)
    first = np.flatnonzero(head == L1.LINE)
    if not len(first):
        raise ValueError(f"{os.path.basename(path)}: no LINE marker at the start: not a level-1 image")
    row_len = ncol * pix
    out = {n: [] for n in ns}
    problems, r = [], 0
    m_used = nskip - skip_first
    blocks = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if 2 * b <= m_used]
    D = dict(transient=np.zeros(nskip), n_pix=0, spec=np.zeros(m_used // 2 + 1), sd1=[], drift=[], row_med=[],
             col_sum=np.zeros(ncol), col_n=np.zeros(ncol), allan={b: [] for b in blocks},
             skipvar={k: [] for k in SKIPVAR_K if k <= nskip - min(20, nskip - 3)}, cds=cds)
    o = int(first[0])
    while max_rows is None or r < max_rows:
        # a row starts after its LINE markers: one per vertical shift (NPBIN of them in a binned image, the first
        # NPBIN - 1 with no pixels), then NCOL pixel records of 4 x NDCM + 2 + 13 words (binned or not)
        if o >= len(w) or int(w[o]) != L1.LINE:
            if o < len(w) - 1:
                problems.append(f"row {r}: no LINE marker; stopped")
            break
        while o < len(w) and int(w[o]) == L1.LINE:
            o += 1
        if o + row_len > len(w):
            if o < len(w) - 1:
                k = (len(w) - o) // pix
                problems.append(f"row {r}: file ends after {k} of {ncol} pixels (row left out)")
            break
        p = np.asarray(w[o:o + row_len], np.int64).reshape(ncol, pix)
        o += row_len
        hdr = p[:, 0:4 * nskip:2]
        counts = hdr & 0xFFFFF
        n = int(np.median(counts))
        good = (p[:, -1] == L1.EPIX) & ((hdr >> 28) == 5).all(1) & (np.abs(counts - n) <= 1).all(1)
        ped, sig = L1.s31(p[:, 1:4 * nskip:4]), L1.s31(p[:, 3:4 * nskip:4])
        tot = L1.s31(p[:, 4 * nskip + 3]) * (1 << 31) + (p[:, 4 * nskip + 4] & 0x7FFFFFFF)
        good &= tot == (sig - ped).sum(axis=1)
        if not good.all():
            problems.append(f"row {r}: {int((~good).sum())} of {ncol} pixels fail the layout checks (set to nan)")
        v = skip_values(ped / np.maximum(counts[:, 0::2], 1), sig / np.maximum(counts[:, 1::2], 1), cds)   # (ncol, nskip) ADU
        _diagnose(D, v[good], v[good][:, skip_first:], np.flatnonzero(good), blocks)
        cs = np.cumsum(v[:, skip_first:], axis=1)
        for m in ns:
            row = cs[:, m - 1] / m
            row[~good] = np.nan
            out[m].append(row)
        r += 1
    return {m: np.array(v) for m, v in out.items()}, r, problems, D


def _diagnose(D, v_all, v, cols, blocks):
    """Accumulate the level-1 diagnostics of one row (good pixels): v_all every skip, v the skips used."""
    if not len(v):
        return
    D["transient"] += (v_all - v.mean(axis=1, keepdims=True)).sum(axis=0)      # mean of skip k minus the pixel mean
    D["n_pix"] += len(v)
    x = v - v.mean(axis=1, keepdims=True)
    D["spec"] += (np.abs(np.fft.rfft(x, axis=1)) ** 2).sum(axis=0)
    D["sd1"] += np.std(np.diff(v, axis=1), axis=1).tolist()                      # / sqrt(2) later: no drift in it
    h = v.shape[1] // 2
    D["drift"] += (v[:, h:].mean(axis=1) - v[:, :h].mean(axis=1)).tolist()
    pm = v.mean(axis=1)
    D["row_med"].append(float(np.median(pm)))
    D["col_sum"][cols] += pm
    D["col_n"][cols] += 1
    for b in blocks:
        nb = v.shape[1] // b
        bm = v[:, :nb * b].reshape(len(v), nb, b).mean(axis=2)
        D["allan"][b].append(float(np.median(np.sqrt(np.mean(np.diff(bm, axis=1) ** 2, axis=1) / 2))))
    for k in D.get("skipvar", {}):                       # variance of a pixel's skips, the first k left out:
        pv = np.var(v_all[:, k:], axis=1, ddof=1)        # the mean (unbiased) without pixels with an event or an
        pv = pv[pv < 5 * np.median(pv)]                  # excursion in their skips (> 5 x the median)
        D["skipvar"][k].append((float(pv.sum()), int(pv.size)))


def l1_diagnostics(D, skip_first, nskip):
    """Numbers from the accumulated diagnostics of one channel: single-skip noise (sigma_1, from differences of
    consecutive skips), the transient (mean of skip k minus each pixel's mean; skips until it stays below
    max(0.05 sigma_1, 5 sigma_1 / sqrt(pixels)) -> suggested --l1-skip-first), Allan deviation against N (white noise:
    sigma_1 / sqrt(N)), drift of a pixel's level between the first and second half of its skips, row-to-row and
    column-to-column spread of the pixel levels, the noise spectrum of the skip sequence (per skip)."""
    n = max(D["n_pix"], 1)
    tr = D["transient"] / n
    s1 = float(np.median(D["sd1"]) / np.sqrt(2)) if D["sd1"] else float("nan")
    lim = max(0.05 * s1, 5 * s1 / np.sqrt(n))
    bad = np.flatnonzero(np.abs(tr) > lim)
    settle = int(bad[-1] + 1) if len(bad) and bad[-1] < nskip // 2 else (0 if not len(bad) else None)
    allan = {b: float(np.median(v)) for b, v in D["allan"].items() if v}
    rows = np.array(D["row_med"])
    cols = np.where(D["col_n"] > 0, D["col_sum"] / np.maximum(D["col_n"], 1), np.nan)
    m = nskip - skip_first
    f = np.fft.rfftfreq(m)                                      # cycles per skip
    spec = np.sqrt(D["spec"] / n / m)
    rslope = float(np.polyfit(np.arange(len(rows)), rows, 1)[0]) if len(rows) > 2 else float("nan")
    sv, nv = {}, {}
    for k, v in D.get("skipvar", {}).items():
        if v and sum(b for _, b in v):
            sv[k], nv[k] = sum(a for a, _ in v) / sum(b for _, b in v), sum(b for _, b in v)
    ndcmpre = None
    if sv:          # fewest first skips left out with the variance within max(2 %, 3 errors) of the last setting kept
        kref = max(sv)
        ref = sv[kref]
        err = ref * np.sqrt(2.0 / max(nv[kref] * (nskip - kref - 1), 1))
        ndcmpre = next((k for k in sorted(sv) if abs(sv[k] - ref) <= max(0.02 * ref, 3 * err)), kref)
    return dict(cds=D.get("cds", "standard"), skip_variance={str(k): v for k, v in sv.items()},
                suggested_ndcmpre=ndcmpre, sigma1_adu=s1, transient=tr.tolist(), transient_limit=lim, settle_skips=settle,
                allan={str(b): v for b, v in allan.items()}, allan_white_ratio_at_max=(
                    allan[max(allan)] / (s1 / np.sqrt(max(allan))) if allan else float("nan")),
                drift_median_adu=float(np.median(D["drift"])) if D["drift"] else float("nan"),
                drift_rms_adu=float(np.std(D["drift"])) if D["drift"] else float("nan"),
                row_levels=rows.tolist(), row_slope_adu_per_row=rslope, row_rms_adu=float(np.nanstd(rows)),
                col_levels=cols.tolist(), col_rms_adu=float(np.nanstd(cols)), spec_f=f.tolist(), spec=spec.tolist(),
                pixels=int(D["n_pix"]))


def plot_l1_diagnostics(dg, out, title):
    """Six panels of the level-1 diagnostics of one channel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(2, 4, figsize=(21, 8.5))
    tr = np.array(dg["transient"])
    k = np.arange(len(tr))
    a = ax[0, 0]
    a.plot(k + 1, tr, lw=1)
    a.axhspan(-dg["transient_limit"], dg["transient_limit"], color="0.85")
    a.set(xscale="log", xlabel="skip number + 1", ylabel="mean(skip k) - pixel mean [ADU]",
          title=f"transient: settles after {dg['settle_skips']} skips" if dg["settle_skips"] is not None else "transient: does not settle")
    a = ax[0, 1]
    if dg["allan"]:
        b = np.array(sorted(int(x) for x in dg["allan"]))
        y = np.array([dg["allan"][str(x)] for x in b])
        a.loglog(b, y, "o-", label="within a pixel (Allan deviation)")
        a.loglog(b, dg["sigma1_adu"] / np.sqrt(b), ":", label="white: sigma_1 / sqrt(N)")
        a.legend(fontsize=8)
    a.set(xlabel="skips averaged N", ylabel="noise [ADU]", title=f"noise vs N (sigma_1 = {dg['sigma1_adu']:.2f} ADU)")
    a = ax[0, 2]
    f, s = np.array(dg["spec_f"]), np.array(dg["spec"])
    a.loglog(f[1:], s[1:], lw=0.8, color="tab:purple")
    a.set(xlabel="frequency [1 / skip]", ylabel="ADU per sqrt(bin)", title="spectrum of the skip sequence")
    a = ax[1, 0]
    a.plot(dg["row_levels"], ".", ms=3)
    a.set(xlabel="row", ylabel="median pixel level [ADU]", title=f"level along the rows: slope {dg['row_slope_adu_per_row']:.3g} ADU/row")
    a = ax[1, 1]
    a.plot(dg["col_levels"], lw=0.7)
    a.set(xlabel="column", ylabel="mean pixel level [ADU]", title=f"level along the columns (rms {dg['col_rms_adu']:.3g} ADU)")
    a = ax[0, 3]
    if dg.get("skip_variance"):
        kk = np.array(sorted(int(x) for x in dg["skip_variance"]))
        vv = np.array([dg["skip_variance"][str(x)] for x in kk])
        a.plot(kk, vv, "o-", ms=4)
        a.axhspan(vv[-1] * 0.98, vv[-1] * 1.02, color="0.85")
        if dg.get("suggested_ndcmpre") is not None:
            a.axvline(dg["suggested_ndcmpre"], ls=":", color="tab:red")
    a.set(xlabel="first skips left out (NDCMPRE)", ylabel="mean variance of a pixel's skips [ADU^2]",
          title=f"skip variance: unbiased from {dg.get('suggested_ndcmpre')} skips left out")
    ax[1, 3].axis("off")
    a = ax[1, 2]
    a.text(0.02, 0.95, "\n".join([f"pixels: {dg['pixels']}", f"sigma_1 (single skip): {dg['sigma1_adu']:.3f} ADU",
                                   f"settles after: {dg['settle_skips']} skips (|transient| < {dg['transient_limit']:.3g} ADU)",
                                   f"drift 2nd - 1st half of a pixel's skips: median {dg['drift_median_adu']:.3g}, rms {dg['drift_rms_adu']:.3g} ADU",
                                   f"Allan / white at the largest N: {dg['allan_white_ratio_at_max']:.2f} (1 = white noise)",
                                   f"row levels: rms {dg['row_rms_adu']:.3g} ADU, slope {dg['row_slope_adu_per_row']:.3g} ADU/row",
                                   f"CDS: {dg.get('cds', 'standard')}; skip variance within 2 % from NDCMPRE = {dg.get('suggested_ndcmpre')}"]),
           va="top", family="monospace", fontsize=9, transform=a.transAxes)
    a.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def fits_header(meta):
    """Primary FITS header from a .meta JSON: the keywords the DAQ writes into its images (upper case; longer names
    as HIERARCH)."""
    from astropy.io import fits
    h = fits.Header()
    for k, v in meta.items():
        key = k.upper()
        if isinstance(v, (list, dict)) or v is None:
            continue
        try:
            if len(key) > 8 or not re.fullmatch(r"[A-Z0-9_-]+", key):
                h[f"HIERARCH {k}"] = v
            else:
                h[key] = v
        except (ValueError, TypeError):
            pass
    return h


def l1_to_fits(base, chans, ns_text, skip_first, outdir, cds="standard"):
    """One level-1 image (its channel files chans {ch: path}) -> outdir/avg_<name with N skips>.fits for every N of
    --l1-skips. Missing channels become all-zero extensions (dropped later as 'no CCD signal'), so the extension
    numbers keep matching the channels. Returns ([(N, fits path)], summary lines)."""
    import warnings
    from astropy.io import fits
    from astropy.io.fits.verify import VerifyWarning
    import decode_l1 as L1
    warnings.simplefilter("ignore", VerifyWarning)        # long .meta values: the comment is cut, not the value
    stem = os.path.basename(base)
    lines = [f"  {stem}: level-1 image, channels {', '.join(str(c) for c in sorted(chans))}"]
    m = re.search(r"_(\d+)x(\d+)x(\d+)_(\d+)x(\d+)_L1_", stem)
    if m is None:
        lines.append("    not read: no <rows>x<cols>x<skips>_<binning>_L1_ in the name")
        return [], lines
    nrow, ncol, nskip = (int(v) for v in m.groups()[:3])         # columns: binned columns, as the DAQ's NCOL
    ns, dropped = parse_skips(ns_text, nskip, skip_first)
    if dropped:
        lines.append(f"    skip counts not possible ({nskip} skips, first {skip_first} left out): {dropped}")
    if not ns:
        return [], lines
    means, rows, probs = {}, {}, []
    ddir = os.path.join(outdir, stem + "_diagnostics")
    os.makedirs(ddir, exist_ok=True)
    diag = {}
    if cds == "auto":
        cds, s1 = choose_cds(chans[min(chans)], ncol, nskip, skip_first)
        lines.append(f"    per-skip value (--l1-cds auto): {cds} (pixel spread of the averaged first rows of ch{min(chans)}: "
                     + ", ".join(f"{k} {v:.3g} ADU" for k, v in s1.items()) + ")")
    for ch, p in sorted(chans.items()):
        m, nr, pr, D = l1_skip_means(p, ncol, nskip, skip_first, ns, cds)
        means[ch], rows[ch] = m, nr
        probs += [f"ch{ch} {x}" for x in pr]
        if D["n_pix"]:
            dg = l1_diagnostics(D, skip_first, nskip)
            diag[ch] = dg
            plot_l1_diagnostics(dg, os.path.join(ddir, f"ch{ch}.png"), f"{stem} channel {ch}")
            lines.append(f"    ch{ch} diagnostics ({cds} CDS): sigma_1 {dg['sigma1_adu']:.2f} ADU, skip variance unbiased "
                         f"from NDCMPRE = {dg['suggested_ndcmpre']}, transient settles after "
                         f"{dg['settle_skips']} skips, Allan/white at N={max((int(b) for b in dg['allan']), default=0)}: "
                         f"{dg['allan_white_ratio_at_max']:.2f}, pixel drift rms {dg['drift_rms_adu']:.3g} ADU, row slope "
                         f"{dg['row_slope_adu_per_row']:.3g} ADU/row")
    with open(os.path.join(ddir, "diagnostics.json"), "w") as fh:
        json.dump({str(c): v for c, v in diag.items()}, fh)
    if diag:
        lines.append(f"    diagnostics (plots per channel, numbers): {ddir}/")
    nr = min(rows.values())
    lines += [f"    {x}" for x in probs[:12]] + ([f"    ... {len(probs) - 12} more"] if len(probs) > 12 else [])
    if nr == 0:
        lines.append(f"    no complete row (of {nrow}) in the files: no image made")
        return [], lines
    lines.append(f"    {nr} of {nrow} rows complete, {nskip} skips; images with N = {', '.join(map(str, ns))} skips "
                 f"(skips {skip_first}..{skip_first}+N-1)")
    meta = read_meta(base)
    os.makedirs(outdir, exist_ok=True)
    made = []
    for n in ns:
        hdr = fits_header(meta)
        hdr["NDCM"] = n
        hdr["NROW"] = nr
        hdr["L1SRC"] = (stem[:60], "level-1 image this was made from")
        hdr["L1SKIP0"] = (skip_first, "first skip used (0-based)")
        hdr["L1NSKIP"] = (n, "skips averaged")
        hdr["L1ALLSK"] = (nskip, "skips in the level-1 image")
        hdr["L1CDS"] = (cds, "per-skip value: standard P-S, or cts (P_k+P_k+1)/2-S")
        hdus = [fits.PrimaryHDU(header=hdr)]
        for ch in range(max(4, max(chans) + 1)):
            img = means[ch][n][:nr] if ch in means else np.zeros((nr, ncol))
            if np.isnan(img).any():                        # a pixel that failed the checks: its row's median
                med = np.nanmedian(img, axis=1, keepdims=True)
                img = np.where(np.isnan(img), np.nan_to_num(med), img)
            hdus.append(fits.ImageHDU(img.astype(np.float32), name=str(ch)))
        name = "avg_" + re.sub(r"^(\w*?)(\d+)x(\d+)x(\d+)_", lambda mm: f"{mm.group(1)}{nr}x{mm.group(3)}x{n}_", stem, 1)
        path = os.path.join(outdir, name + ".fits")
        fits.HDUList(hdus).writeto(path, overwrite=True)
        made.append((n, path))
    return made, lines


def convert_l1(paths, ns_text, skip_first, outdir, cds="standard"):
    """Every level-1 image among paths (channel files grouped by name) -> FITS images. Returns ([fits paths],
    summary lines)."""
    groups = {}
    for p in paths:
        groups.setdefault(base_of(p), {})[int(RAW_RE.search(p).group(1))] = p
    made, lines = [], []
    for base, chans in sorted(groups.items()):
        try:
            m, ls = l1_to_fits(base, chans, ns_text, skip_first, outdir, cds)
        except Exception as e:                          # report and go on with the other images
            m, ls = [], [f"  {os.path.basename(base)}: FAILED ({type(e).__name__}: {e})"]
        made += [p for _, p in m]
        lines += ls
    return made, lines


def skips_of(stem):
    """N of an image name ..._<rows>x<cols>x<N>_..."""
    m = re.search(r"_?(\d+)x(\d+)x(\d+)_", stem)
    return int(m.group(3)) if m else None


def l1_noise_summary(rows, out_dir, fits_paths):
    """After the pipeline: noise and gain of every CCD against N for the images made from level-1 data.
    rows: the fit_quality rows (image, ext, gain, noise [e-], ...). Writes out_dir/noise_vs_skips.csv / .png;
    returns summary lines."""
    stems = {os.path.basename(p)[:-5] for p in fits_paths}
    sel = [q for q in rows if q["image"] in stems]
    if not sel:
        return []
    src = lambda s: re.sub(r"_(\d+)x(\d+)x(\d+)_", "_", s, 1)       # the level-1 image a FITS came from
    table = {}
    for q in sel:
        table.setdefault((src(q["image"]), q["ext"]), []).append((skips_of(q["image"]), q["noise"], q["gain"],
                                                                  q["chi2ndf"]))
    import csv
    with open(os.path.join(out_dir, "noise_vs_skips.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["level1_image", "ext", "skips", "noise_e", "noise_adu", "gain", "chi2ndf"])
        for (s, e), v in sorted(table.items()):
            for n, noise, g, c in sorted(v):
                wr.writerow([s, e, n, round(noise, 5), round(noise * g, 5), round(g, 5), round(c, 3)])
    lines = ["noise vs number of skips (images made from level-1 data; "
             f"{os.path.join(out_dir, 'noise_vs_skips.csv')}, .png):"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for (s, e), v in sorted(table.items()):
        v = sorted(v)
        n = np.array([a[0] for a in v], float)
        y = np.array([a[1] for a in v])
        ax.plot(n, y, "o-", ms=4, lw=1.3, label=f"{e}" + ("" if len({k[0] for k in table}) == 1 else f" {s[-20:]}"))
        ref = n >= max(10, n.min())
        if ref.any():                                   # white-noise line through the points with >= 10 skips
            k0 = np.exp(np.mean(np.log(y[ref] * np.sqrt(n[ref]))))
            ax.plot(n, k0 / np.sqrt(n), ":", lw=0.9, color=ax.lines[-1].get_color())
        lines.append(f"  {s} {e}: " + ", ".join(f"N={int(a[0])} {a[1]:.3f} e-" for a in v))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("skips N")
    ax.set_ylabel("noise [e-]")
    ax.set_title("noise vs skips from level-1 data (dotted: 1/sqrt(N))", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_vs_skips.png"), dpi=120)
    plt.close(fig)
    return lines


def compare_skips(run_out, fits_paths, out_dir, python=sys.executable):
    """The panaSKImg-style plots of the images made from one level-1 image, side by side by N
    (compare_dcfit_vs_skips.py: DC fit, baseline, sigma). Returns summary lines."""
    tool = os.path.join(HERE, "compare_dcfit_vs_skips.py")
    groups = {}
    for p in fits_paths:
        stem = os.path.basename(p)[:-5]
        groups.setdefault(re.sub(r"_(\d+)x(\d+)x(\d+)_", "_", stem, 1), []).append(stem)
    lines = []
    for src, stems in sorted(groups.items()):
        stage = os.path.join(out_dir, "compare_input", src)
        for stem in stems:
            d = os.path.join(stage, str(skips_of(stem)))
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(os.path.join(run_out, "plots", f"{stem}_*.pdf")):
                shutil.copy(f, d)
        dest = os.path.join(out_dir, "compare", src)
        for plot in ("FitDarkCurrentProcess_DCfit", "PedestalSubtractionProcess_Baseline",
                     "PedestalSubtractionProcess_Sigma"):
            subprocess.run([python, tool, stage, "-o", dest, "--plot", plot], capture_output=True)
        n = len(glob.glob(os.path.join(dest, "*.pdf")))
        lines.append(f"  {src}: fits of every N side by side: {n} PDFs in {dest}")
    return lines


# =============================================================================
# L0: traces
# =============================================================================
def l0_report(path, out_dir, html=True, python=sys.executable):
    """Decode one trace, check it and plot it into out_dir/<name>/. Pixel traces (with skip windows):
    plot_trace.py's overview (raw cycles, per-skip window means, folded cycle, noise spectrum), view_trace's
    interactive viewer (.html), and the numbers of decode_trace. psd_ traces (no windows): the raw samples and their
    noise spectrum. Returns (summary lines, dict of the numbers)."""
    from decode_trace import SAMPLE_RATE_HZ, decode_trace
    name = os.path.basename(path)
    t = decode_trace(path)
    if len(t.values) == 0 and not len(t.l1_sum):        # only the keyword words: channel not recorded
        return [], dict(file=path, empty=True)
    d = os.path.join(out_dir, name.replace(".", "_"))
    os.makedirs(d, exist_ok=True)
    problems = t.quality_problems()
    info = dict(file=path, samples=int(len(t.values)), duration_ms=len(t.values) / SAMPLE_RATE_HZ * 1e3,
                windows=bool(t.rd.any() or t.ru.any()), quality="OK" if not problems else "; ".join(problems))
    if info["windows"]:
        cycles, period, cpix = t.skip_cycles()
        sk = t.skips()
        info.update(skip_cycles=int(len(cycles)), cycle_us=period / SAMPLE_RATE_HZ * 1e6,
                    pixels=int(len(np.unique(sk["pixel"]))), skips_per_pixel=int(len(sk["cds"]) // max(len(np.unique(sk["pixel"])), 1)),
                    inline_vs_raw=int(t.check_l1()), cds_rms_adu=float(np.std(sk["cds"])))
        r = subprocess.run([python, os.path.join(LEVELS, "plot_trace.py"), path, os.path.join(d, "overview.png")],
                           capture_output=True, text=True)
        if r.returncode:
            info["plot_error"] = (r.stderr.strip().splitlines() or ["?"])[-1]
        if html:
            try:
                from view_trace import build_html
                with open(os.path.join(d, "viewer.html"), "w") as fh:
                    fh.write(build_html(path))
            except Exception as e:                        # the overview still exists
                info["viewer_error"] = f"{type(e).__name__}: {e}"
        line = (f"  {name}: {info['samples']} samples ({info['duration_ms']:.1f} ms), {info['pixels']} pixels x "
                f"{info['skips_per_pixel']} skips, skip cycle {info['cycle_us']:.1f} us, inline vs raw sums "
                f"{'agree' if info['inline_vs_raw'] == 0 else 'differ by ' + str(info['inline_vs_raw'])}, quality "
                f"{info['quality']}; CDS rms per skip {info['cds_rms_adu']:.1f} ADU (uncalibrated)")
    else:
        problems = [x for x in problems if "window" not in x]   # a noise trace has no windows by design
        info["quality"] = "OK" if not problems else "; ".join(problems)
        psd_plot(t, os.path.join(d, "overview.png"), name)
        info["rms_adu"] = float(np.std(t.values))
        line = (f"  {name}: {info['samples']} samples ({info['duration_ms']:.1f} ms), no skip windows (noise "
                f"trace), rms {info['rms_adu']:.1f} ADU, quality {info['quality']}")
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return [line + f"  -> {d}/"], info


def psd_plot(t, out, title):
    """Raw samples of a trace without windows: the first 2 ms, the whole trace (min/max per block) and the
    averaged noise spectrum (plot_trace.averaged_psd)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from decode_trace import SAMPLE_RATE_HZ
    from plot_trace import averaged_psd
    plt.rcParams["text.usetex"] = False
    v = t.values.astype(float)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    n2 = min(len(v), int(2e-3 * SAMPLE_RATE_HZ))
    ax[0].plot(np.arange(n2) / SAMPLE_RATE_HZ * 1e3, v[:n2], lw=0.5, color="0.25")
    ax[0].set(title="first 2 ms", xlabel="time [ms]", ylabel="ADC value [ADU]")
    blk = max(len(v) // 2000, 1)
    nb = len(v) // blk
    vb = v[:nb * blk].reshape(nb, blk)
    tb = np.arange(nb) * blk / SAMPLE_RATE_HZ * 1e3
    ax[1].fill_between(tb, vb.min(1), vb.max(1), color="0.6", lw=0)
    ax[1].plot(tb, vb.mean(1), lw=0.6, color="0.1")
    ax[1].set(title="whole trace (min / mean / max per block)", xlabel="time [ms]", ylabel="ADC value [ADU]")
    f, a = averaged_psd(v - v.mean(), segment=min(8192, len(v)))
    ax[2].loglog(f[1:], a[1:], lw=0.8, color="tab:purple")
    ax[2].set(title="noise spectrum", xlabel="frequency [Hz]", ylabel="ADU / sqrt(Hz)")
    ax[2].grid(True, which="both", alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def _l0_one(a):
    """l0_report(*a), or the failure line (also in the worker processes)"""
    try:
        return l0_report(*a)
    except Exception as e:                              # report and go on with the other traces
        return [f"  {os.path.basename(a[0])}: FAILED ({type(e).__name__}: {e})"], {}


def report_l0(paths, out_dir, html=True):
    """l0_report on every trace; returns summary lines."""
    lines = ["level-0 traces (decoded, checked and plotted; raw_levels/ = ccd_opt_ml's decoder and plots):"]
    empty = []
    todo = sorted(paths)
    jobs = max(1, min(int(os.environ.get("CICERO_JOBS", "1") or 1), len(todo)))
    if jobs > 1:                                        # traces in parallel (one process each; same output, same order)
        import concurrent.futures as cf
        from multiprocessing import get_context
        with cf.ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
            res = list(ex.map(_l0_one, [(p, out_dir, html) for p in todo]))
    else:
        res = [_l0_one((p, out_dir, html)) for p in todo]
    for p, (ls, info) in zip(todo, res):
        if info.get("empty"):
            empty.append(os.path.basename(p))
        lines += ls
    if empty:
        lines.append(f"  no samples (channel not recorded in that acquisition; a trace of ch<k> is in .RJ45ADCDATA<k>): "
                     f"{len(empty)} file(s): " + ", ".join(empty[:6]) + (" ..." if len(empty) > 6 else ""))
    return lines
