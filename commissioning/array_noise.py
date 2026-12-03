"""Correlated noise and crosstalk over a whole CCD array: every channel against every other (26 modules x 4 CCDs =
104 channels; any number works). Standalone:  python array_noise.py OUT_DIR FILES_OR_FOLDERS... [--gains gains.json]

Readout sets: the modules read at the same time with the same clock (one ACM per module, 4 CCDs = extensions /
channels; label '<ACM>/EXT<n>', as the CCD keys of the campaign records). Averaged images (avg_*.fits): files whose
DATEINI are within SYNC_S of each other and that have the same NROW, NCOL, NDCM. Level-1 images (*_L1_*.RJ45ADCDATA<ch>
+ .meta, every skip of every pixel): the name's start time within SYNC_S and the same geometry. Pixel k (and in level 1
skip s of pixel k) of every channel of a set was read at the same moment; the alignment check below tests that.
Sums are added over all sets (a channel missing from a set adds nothing), so weak effects build up with more data.

Averaged images. Per CCD the pipeline's first measurement (autoconfig analyse_extension): channels without a CCD
are left out; pedestal per row = overscan median; gain from --gains / the campaign records, else (resolved peaks, low
occupancy) a likelihood fit of the 0 / 1 / 2 e- peaks near the pipeline's comb gain, else the comb gain (high
occupancy), else none (ADU); noise from the 0 e- peak's left side (its -1 and -0.5 sigma points: charge only adds to
the right). The 0 e- peak measures (below zero, few-e coincidences) only for resolved, low-occupancy CCDs. Pixels
with |value| > CHARGE_NSIG sigma (charge, grown by one pixel) are left out of the noise measures, pair by pair; with
fewer than 1000 pixels left (high occupancy, no overscan) a correlation is not measured (level 1 needs no masking).
  pixel correlation      104 x 104, of the noise in pixels read at the same time (all columns: prescan, active,
                         overscan); 'hf': after each row's mean, so only changes within a row (faster than a row)
  null                   the same between DIFFERENT readouts (set n against set n+1): no correlation is possible, so
                         its spread is the real uncertainty of a correlation (it includes the noise's own time
                         structure, which 1 / sqrt(N) does not); flags are FLAG_NSIG x that spread
  baseline correlation   of the row-to-row changes of the per-row pedestals (overscan median)
  modes                  eigenvectors of the correlation matrix: a shared noise source is a pattern over channels;
                         modes above the largest a random matrix would give (1 + 2 sqrt(k) x null spread) are real.
                         Per channel the share of its noise in those modes ('common share')
  modules                module x module (mean over their CCD pairs), raw and after its array-wide level u_a u_b
                         (rank-1 fit to a robust floor of the between-module pairs: a linked group, even half the
                         array, is not taken for the array-wide level); groups = modules linked by a residual above
                         max(FLAG_NSIG x null / 2, MOD_LINK_MIN), at 1, 2, 4, 8 x that (a group inside a group shows
                         at the higher one): what shares a supply, a cable, a crate (compare with the hardware);
                         noisy ACMs = modules whose CCDs share noise beyond the array level and their strongest link,
                         standing out from the typical module
  noise reduction        per channel, from the covariance: the noise after subtracting its module's other CCDs'
                         mean, and the least possible after the best linear combination of all other channels (what
                         a common-mode subtraction could gain)
  alignment              per module, correlation of its mean noise with the other modules' at lags of -MAX_LAG..MAX_LAG
                         pixels: a clear peak (> FLAG_NSIG) away from 0 = that module is read out of step (lag > 0:
                         it reads later); needs common noise faster than a pixel (slow noise hardly tells lags)
  spectra                per channel noise spectrum along the readout (segments of a row, Hann) and the coherence
                         of every pair; lines = frequencies where module pairs are coherent above the neighbouring
                         frequencies (cycles / pixel; Hz from DATEINI / DATEEND)
  crosstalk              every ordered pair (source, victim, also between modules): the victim's value where the
                         source has charge, in source-charge bins (XT_BINS_E), the victim's own events left out (a
                         charged neighbour where the source has none; > EVENT_E + XT_MAX_COEF x source charge; > 5
                         robust sigma from the bin's median); coefficient = weighted line through the bin means of
                         the bins > XT_FIT_MIN_E (e- per e-; a bin off the line is dropped), at the same pixel and
                         at the victim's NEXT pixel (source pixels whose next pixel is empty); and the 'below zero'
                         measure: victim pixels below -NEG_NSIG sigma where the source has > XT_NEG_MIN_E, against
                         the victim's own rate (negative crosstalk shows there before a slope is significant).
                         Significances per victim scaled by the typical |z| of all sources into it; a pair is flagged
                         only when it stays above FLAG_NSIG with any one half-image (top / bottom half of a readout)
                         left out: crosstalk is the same everywhere, a chance coincidence happens once (one readout
                         finds the strong pairs only, more readouts the weak ones; candidates: avg_crosstalk.csv)
  negative tail          per channel, the fraction of active pixels below -NEG_NSIG sigma against a Gaussian 0 e- peak
                         (excess = undershoots, negative glitches, a non-Gaussian noise tail); negative coincidences:
                         such pixels in two channels at the same time, against chance (a common baseline dip)
  coincidences           few-electron pixels (FEW_E, not next to more charge in the same CCD; channels with a gain
                         and resolved peaks) at the same pixel time in two channels, against chance (product of the
                         rates); per pixel time the number of channels with one, against the Poisson-binomial
                         expectation (fake events from correlated noise / crosstalk; a dark-charge pattern that is
                         the same in every CCD, e.g. glow, also adds some)
Level-1 images (every skip; the per-skip value as raw_data, --l1-cds). The pixel's mean over its skips is
subtracted, so its charge drops out and nothing needs masking:
  skip correlation       104 x 104 of the per-skip residuals, and of the means of N consecutive skips (N = 1, 2, 4,
                         ...): a correlation that grows with N is slow (low-frequency) common noise, which averaging
                         the skips does not remove
  noise vs N             per channel: the residual noise of N-skip means against white noise (sigma_1^2 (1/N - 1/S)),
                         before and after module / best common-mode subtraction
  alignment, spectra     as above, in skips (lags; frequencies in cycles / skip)
At most L1_MAX_SAMPLES skips per channel are read (the first rows; a file cut inside a row: its complete pixels).
Channels the averaged images found without a CCD are left out. One image geometry per run (the one with the most
module readouts; the others are listed).
Outputs (out_dir/, avg_* and l1_*): channels.csv, pairs.csv, crosstalk.csv, modules.csv, lines.csv, alignment.csv,
the matrices (*.csv), figures (*.png), summary.json, study.json (shown on campaign/studies.html).
Checked on simulated arrays with known effects: sim_array.py OUT; array_noise.py RES OUT; sim_array.py OUT --check RES.
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import re
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SW_DIR = os.path.dirname(HERE)

SYNC_S = 10.0
CHARGE_NSIG = 4.0             # |value| above this many sigma: charge (left out of the noise measures)
EVENT_E = 20.0                # a victim pixel above this has an event of its own (crosstalk)
XT_MIN_E = 3.0                # source pixels used for crosstalk [e-]
XT_BINS_E = (3, 10, 30, 100, 300, 1000, 3000, 1e4, 3e4, 1e9)
XT_FIT_MIN_E = 100.0          # source pixels in the crosstalk slope [e-]
XT_NEG_MIN_E = 30.0           # source pixels for the below-zero crosstalk measure [e-]
XT_MAX_COEF = 0.01            # a victim pixel above EVENT_E + this x the source charge is its own event
XT_MIN_BIN_N = 3              # source pixels in a charge bin (one half-image) needed to use it (robust clipping)
NEG_NSIG = 3.0                # 'below zero': below -NEG_NSIG sigma
FEW_E = (0.5, 2.5)            # few-electron pixel [e-]
FEW_E_MAX_SIGMA = 0.3         # coincidences only with noise below this [e-] (resolved peaks)
FLAG_NSIG = 5.0
MAX_LAG = 3                   # alignment search [pixels / skips]
SEG = 512                     # spectrum segment [pixels]; level 1: min(skips, SEG_L1)
SEG_L1 = 256
L1_MAX_SAMPLES = 4_000_000    # skips read per level-1 channel
MOD_LINK_MIN = 0.01           # a module link needs a residual correlation above this too
LINE_MIN_COH = 0.05


def _paths():
    for p in ("engine", "clustering", "commissioning", os.path.join("commissioning", "raw_levels")):
        p = os.path.join(SW_DIR, p)
        if p not in sys.path:
            sys.path.insert(0, p)


def _t(s):
    try:
        return datetime.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


NAME_RE = re.compile(r"_(\d+)_(\d{8})_(\d{6})_(\d+)$")


def _name_time(stem):
    m = NAME_RE.search(stem)
    return (m.group(1), datetime.datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")) if m else (None, None)


# ---- readout sets ------------------------------------------------------------------------------------------------
def find_inputs(paths):
    """(averaged FITS files, level-1 bases) under the given files / folders"""
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "**", "*"), recursive=True)) if os.path.isdir(p) else [p]
    avg, seen = [], set()
    for f in sorted(files, key=lambda f: (len(os.path.basename(f)), f)):     # one copy per image (x.fits before
        b = os.path.basename(f)                                               # x.fits.bz2)
        if re.match(r"avg_.*\.(fits|fz|fits\.gz|fits\.bz2)$", b) and b.split(".")[0] not in seen:
            seen.add(b.split(".")[0])
            avg.append(f)
    l1 = sorted({re.sub(r"\.RJ45ADCDATA\d$", "", f) for f in files if re.search(r"_L1_.*\.RJ45ADCDATA\d$", f)})
    return avg, l1


def _cluster(items, key):
    """items with 't' sorted into sets: start within SYNC_S of the set's first and the same key; one per ACM"""
    out = []
    for it in sorted([i for i in items if i["t"]], key=lambda i: i["t"]):
        for g in out:
            if key(g[0]) == key(it) and abs((it["t"] - g[0]["t"]).total_seconds()) <= SYNC_S \
                    and all(x["acm"] != it["acm"] for x in g):
                g.append(it)
                break
        else:
            out.append([it])
    return [sorted(g, key=lambda i: int(i["acm"]) if str(i["acm"]).isdigit() else 0) for g in out]


def avg_sets(files):
    from astropy.io import fits
    items = []
    for p in files:
        h0 = fits.getheader(p, 0)
        stem = os.path.basename(p).split(".")[0]
        acm, tn = _name_time(stem)
        items.append(dict(path=p, stem=stem, acm=str(h0.get("ACMID", acm)), h0=h0, t=_t(h0.get("DATEINI")) or tn,
                          shape=(h0.get("NROW"), h0.get("NCOL"), h0.get("NDCM"))))
    return _cluster(items, lambda i: i["shape"])


def l1_sets(bases):
    items = []
    for b in bases:
        stem = os.path.basename(b)
        acm, tn = _name_time(stem)
        m = re.search(r"_(\d+)x(\d+)x(\d+)_\d+x\d+_L1_", stem)
        if not m:
            continue
        meta = json.load(open(b + ".meta")) if os.path.isfile(b + ".meta") else {}
        chans = sorted(int(f[-1]) for f in glob.glob(glob.escape(b) + ".RJ45ADCDATA*"))
        items.append(dict(base=b, stem=stem, acm=str(meta.get("ACMID", acm)), meta=meta, chans=chans,
                          t=_t(meta.get("DATEINI")) or tn, shape=tuple(int(v) for v in m.groups())))
    return _cluster(items, lambda i: i["shape"])


def _pixel_time(h, nrow, ncol):
    t0, t1 = _t(h.get("DATEINI")), _t(h.get("DATEEND"))
    if not (t0 and t1):
        return None
    dt = (t1 - t0).total_seconds() - float(h.get("EXPOSURE", 0) or 0)
    return dt / (nrow * ncol) if dt > 0 else None


# ---- calibration ---------------------------------------------------------------------------------------------------
def zero_peak(v):
    """(centre, sigma) of the 0 e- peak from the left side of the pixel distribution (charge only adds to the right):
    its -1 and -0.5 sigma points, the quantiles f0 x 15.9 % and f0 x 30.9 % (f0: the share of pixels in the peak,
    twice the share below its centre); near the centre, so a tail of negative pixels (undershoots, negative
    crosstalk) hardly moves them"""
    v = v[np.isfinite(v)]
    if v.size < 100:
        return 0.0, float("nan")
    f0 = 1.0
    for _ in range(3):
        q1, q2 = np.quantile(v, [f0 * 0.15866, f0 * 0.30854])
        s = 2 * (q2 - q1)
        mu = q2 + 0.5 * s
        f0 = min(1.0, 2 * float(np.mean(v < mu)))
    return float(mu), float(s)


def estimate_gain(v, s, g0=None, min_dll=25.0):
    """ADU / e- of pixels v [ADU, 0 e- peak at 0] with noise s [ADU]: binned likelihood of 0, 1, 2 e- peaks (width s)
    and a flat continuum over a grid of gains (weights by EM), within +-35 % of g0 (the pipeline's first gain, which
    is never far off but a few % rough) when given; None if the 1 e- peak is not resolved (likelihood gain below
    min_dll over no peaks, or the gain below 3.5 s: closer peaks are not resolved; a peak there takes the 0 e- tail)"""
    v = v[np.isfinite(v)]
    if not (s > 0) or v.size < 1000:
        return None
    lo, hi, bw = -5 * s, 45 * s, s / 10
    h, e = np.histogram(v, bins=np.arange(lo, hi, bw))
    c = 0.5 * (e[1:] + e[:-1])
    n = h.sum()
    gauss = lambda m: np.exp(-0.5 * ((c - m) / s) ** 2) * bw / (s * math.sqrt(2 * math.pi))
    flat = np.full_like(c, bw / (hi - lo))

    def fit(g):
        comps = np.array([gauss(0), flat] + ([gauss(g), gauss(2 * g)] if g else []))
        w = np.full(len(comps), 1.0 / len(comps))
        for _ in range(60):
            m = np.maximum((w[:, None] * comps).sum(0), 1e-300)
            w = (comps * w[:, None] / m * h).sum(1) / n
        m = np.maximum((w[:, None] * comps).sum(0), 1e-300)
        if g and w[2] < w[3]:        # half the gain: its '2 e-' peak takes the real 1 e- peak and fits as well;
            return -np.inf, w        # a real 1 e- peak is stronger than the 2 e- one
        return float((h * np.log(m)).sum()), w

    ll0, _ = fit(None)
    grid = np.arange(3.5 * s, 20 * s, s / 10)
    if g0:
        grid = grid[(grid > 0.65 * g0) & (grid < 1.35 * g0)]
        if not len(grid):
            return None
    lls = [fit(g)[0] for g in grid]
    j = int(np.argmax(lls))
    fine = np.linspace(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)], 21)
    llf = [fit(g)[0] for g in fine]
    g = float(fine[int(np.argmax(llf))])
    ll, w = fit(g)
    if ll - ll0 < min_dll or w[2] * n < 30 or g < 3.5 * s:
        return None
    return g


def load_avg(group, gains=None, log=print):
    """one averaged-image set -> dict(labels, acm, ccd, X (k, rows, ncol) e- [ADU without gain], act (ncol), base_e
    (k, rows), sigma (k), gain (k, nan = none), gain_src, low_occ (k: resolved peaks and low occupancy: the 0 e- peak
    measures apply), pixel_time, dead (labels without a CCD)). Per CCD the pipeline's first measurement
    (autoconfig analyse_extension: dead channel, resolved, comb gain, high occupancy); with resolved peaks at low
    occupancy the gain is refined by estimate_gain near it and the noise taken from the 0 e- peak's left side."""
    _paths()
    import contextlib
    import io
    import autoconfig_panaSKImg as A
    import native_pipeline as NP
    gains = gains or {}
    labels, acms, ccds, X, base, sig, gain, src, low, pt, dead = [], [], [], [], [], [], [], [], [], [], []
    act_cols = None
    for f in group:
        img = NP.read_image(f["path"])
        geo, h0 = img["geo"], img["h0"]
        pt.append(_pixel_time(h0, *img["exts"][0][1].shape))
        gp = A.gain_priors(img["ref"], [f"EXT{n}" for n, _ in img["exts"]], img["args"])
        for n, raw in img["exts"]:
            lab = f"{f['acm']}/EXT{n}"
            with contextlib.redirect_stdout(io.StringIO()):
                m = A.analyse_extension(raw, f"EXT{n}", geo, img["args"], gp.get(f"EXT{n}", 1.0))
            if m["dead"]:
                dead.append(lab)
                continue
            act, ovs = NP.regions(raw.shape, geo)
            act[:geo.get("id_row_start", 0), :] = False
            rows = np.flatnonzero(act.any(1))
            a = act.any(0)
            oc = ovs[0]
            has_ovs = oc.sum() >= 3
            b = np.median(raw[:, oc], axis=1) if has_ovs else np.median(raw[:, a], axis=1)
            y = raw[rows] - b[rows, None]
            lo = bool(m.get("resolved")) and not m.get("high_occupancy")
            if lo:
                mu, s = zero_peak(y[:, a].ravel())
                y -= mu
                b = b + mu
            else:
                s = float(m.get("sigma", np.nan))
            g, gs = gains.get(lab), "given"
            if g is None and lo:
                g, gs = estimate_gain(y[:, a].ravel(), s, m.get("gain")), "1 e- peak fit"
            if g is None and m.get("resolved"):
                g, gs = float(m["gain"]), "comb (pipeline)" + (" high occupancy" if m.get("high_occupancy") else "")
            if g is None:
                g, gs = float("nan"), "none (ADU)"
            u = g if np.isfinite(g) else 1.0
            labels.append(lab)
            acms.append(f["acm"])
            ccds.append(str(h0.get(f"CH{n - 1}", "")).strip())
            X.append(y / u)
            base.append(b[rows] / u)
            sig.append(s / u)
            gain.append(g)
            src.append(gs)
            low.append(lo)
            act_cols = a
    if dead:
        log(f"    no CCD behind {', '.join(dead)} (left out)")
    pts = [p for p in pt if p]
    return dict(labels=labels, acm=acms, ccd=ccds, X=np.array(X), act=act_cols, base=np.array(base),
                sigma=np.array(sig), gain=np.array(gain), gain_src=src, low_occ=np.array(low, bool), dead=dead,
                pixel_time=float(np.median(pts)) if pts else None)


def l1_rows(path, ncol, nskip, cds="standard"):
    """per-skip values [ADU] of one level-1 channel file, one row at a time ((ncol, nskip), nan where a pixel fails
    the layout checks); the layout and checks of raw_data.l1_skip_means"""
    _paths()
    import decode_l1 as L1
    import raw_data as RD
    w = np.memmap(path, dtype=">u4", mode="r")
    pix = 4 * nskip + 2 + L1.TRAILER
    first = np.flatnonzero(np.asarray(w[:256], np.int64) == L1.LINE)
    if not len(first):
        return
    o = int(first[0])
    while o < len(w) and int(w[o]) == L1.LINE:
        while o < len(w) and int(w[o]) == L1.LINE:
            o += 1
        npx = min(ncol, (len(w) - o) // pix)            # a file cut inside a row: its complete pixels
        if npx <= 0:
            return
        p = np.asarray(w[o:o + npx * pix], np.int64).reshape(npx, pix)
        o += npx * pix
        hdr = p[:, 0:4 * nskip:2]
        counts = hdr & 0xFFFFF
        n = int(np.median(counts))
        good = (p[:, -1] == L1.EPIX) & ((hdr >> 28) == 5).all(1) & (np.abs(counts - n) <= 1).all(1)
        ped, sig = L1.s31(p[:, 1:4 * nskip:4]), L1.s31(p[:, 3:4 * nskip:4])
        tot = L1.s31(p[:, 4 * nskip + 3]) * (1 << 31) + (p[:, 4 * nskip + 4] & 0x7FFFFFFF)
        good &= tot == (sig - ped).sum(axis=1)
        v = RD.skip_values(ped / np.maximum(counts[:, 0::2], 1), sig / np.maximum(counts[:, 1::2], 1), cds)
        v[~good] = np.nan
        yield v


# ---- sums -------------------------------------------------------------------------------------------------------
def cov_sums(Y, M):
    """pairwise-complete sums of zero-mean data Y (k, T; 0 where M = 0): (sum y_i y_j, sum y_i^2 [j valid], n)"""
    return Y @ Y.T, (Y * Y) @ M.T, M @ M.T


def corr_of(S, S2, N, n_min=1000):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = S / np.sqrt(S2 * S2.T)
    r[N < n_min] = np.nan                     # too few pixels without charge (high occupancy): not measured
    return r


def cross_spec(Z, P):
    """Z (k, n_seg, L): adds the sum over segments of F_i F_j^* (Hann, segment mean removed) to P (k, k, L // 2 + 1)"""
    L = Z.shape[2]
    w = np.hanning(L)
    for a in range(0, Z.shape[1], 2048):
        z = Z[:, a:a + 2048]
        F = np.fft.rfft((z - z.mean(axis=2, keepdims=True)) * w, axis=2).astype(np.complex64)
        Ft = np.ascontiguousarray(F.transpose(2, 0, 1))                  # (f, k, s)
        P += np.matmul(Ft, Ft.conj().transpose(0, 2, 1)).transpose(1, 2, 0)
    return Z.shape[1]


def lag_sums(a, b, acc):
    """a, b (m, streams, T): adds sum a[t] b[t + l], a^2, b^2 and the number of terms for l = -MAX_LAG..MAX_LAG to
    acc (4, m, 2 MAX_LAG + 1)"""
    T = a.shape[2]
    for j, l in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
        x, y = (a[..., :T - l], b[..., l:]) if l >= 0 else (a[..., -l:], b[..., :T + l])
        acc[0][:, j] += (x * y).sum((1, 2))
        acc[1][:, j] += (x * x).sum((1, 2))
        acc[2][:, j] += (y * y).sum((1, 2))
        acc[3][:, j] += x[0].size


def module_means(Z, M, acm):
    """per module: mean of its channels (a) and of all other modules' channels (b), (m, ...) arrays"""
    mods = list(dict.fromkeys(acm))
    idx = [[i for i, x in enumerate(acm) if x == m] for m in mods]
    tot, cnt = Z.sum(0), M.sum(0)
    a = np.array([Z[i].sum(0) / np.maximum(M[i].sum(0), 1) for i in idx])
    b = np.array([(tot - Z[i].sum(0)) / np.maximum(cnt - M[i].sum(0), 1) for i in idx])
    return mods, a, b


def poisson_binomial(p):
    d = np.zeros(len(p) + 1)
    d[0] = 1.0
    for q in p:
        d[1:] = d[1:] * (1 - q) + d[:-1] * q
        d[0] *= 1 - q
    return d


def avg_sums(D, prev=None):
    """sums of one averaged-image set (D from load_avg); prev: the previous set's (labels, Y, M) for the null"""
    from scipy.ndimage import binary_dilation
    X, act, sig, gain = D["X"], D["act"], D["sigma"], D["gain"]
    k, R, C = X.shape
    charge = np.zeros_like(X, bool)
    for i in range(k):
        charge[i] = binary_dilation(X[i] > CHARGE_NSIG * sig[i], np.ones((3, 3), bool)) | (X[i] < -CHARGE_NSIG * sig[i])
    M = (~charge & np.isfinite(X)).astype(float)
    Yr = np.where(M > 0, X, 0.0)
    mu = Yr.sum((1, 2)) / np.maximum(M.sum((1, 2)), 1)
    Y = (Yr - mu[:, None, None]) * M
    rm = Y.sum(2, keepdims=True) / np.maximum(M.sum(2, keepdims=True), 1)
    Yh = (Y - rm) * M
    out = dict(labels=D["labels"], acm=D["acm"], ccd=D["ccd"], sigma=sig, gain=gain, gain_src=D["gain_src"], low_occ=D["low_occ"],
               pixel_time=D["pixel_time"], n_sets=1)
    Yf, Mf = Y.reshape(k, -1), M.reshape(k, -1)
    out["pix"] = cov_sums(Yf, Mf)
    out["hf"] = cov_sums(Yh.reshape(k, -1), Mf)
    if prev is not None:
        common = [l for l in D["labels"] if l in prev[0]]
        if len(common) > 1 and prev[1].shape[1] == Yf.shape[1]:
            ia = [D["labels"].index(l) for l in common]
            ib = [prev[0].index(l) for l in common]
            A, B, MA, MB = Yf[ia], prev[1][ib], Mf[ia], prev[2][ib]
            out["null"] = (common, A @ B.T, (A * A) @ MB.T, MA @ (B * B).T, MA @ MB.T)
    dB = np.diff(D["base"], axis=1)
    dB = dB - dB.mean(1, keepdims=True)
    out["base"] = cov_sums(dB, np.ones_like(dB))
    q = max(D["base"].shape[1] // 10, 1)
    out["drift"] = D["base"][:, -q:].mean(1) - D["base"][:, :q].mean(1)
    # alignment and spectra on noise in sigma units
    Z = Y / sig[:, None, None]
    mods, a, b = module_means(Z, M, D["acm"])
    acc = np.zeros((4, len(mods), 2 * MAX_LAG + 1))
    lag_sums(a, b, acc)
    out["lag"] = (mods, acc)
    L = min(C, SEG)
    nseg = C // L
    P = np.zeros((k, k, L // 2 + 1), np.complex64)
    n = cross_spec(Z[:, :, :nseg * L].reshape(k, R * nseg, L), P)
    out["spec"] = (L, "pixel", P, n)
    # crosstalk, negative tail, coincidences on the active columns
    Q = X[:, :, act]
    own_thr = np.where(np.isfinite(gain), EVENT_E, 100 * sig)
    Qf = Q.reshape(k, -1)
    own = Qf > own_thr[:, None]
    neg = (Qf < -NEG_NSIG * sig[:, None]) & D["low_occ"][:, None]     # the 0 e- peak measures: resolved, low occupancy
    out["victim0"] = np.array([(~own).sum(1), np.where(own, 0, Qf).sum(1), (neg & ~own).sum(1)], float)
    src_thr = np.where(np.isfinite(gain), XT_MIN_E, 10 * sig)
    h = Q.shape[1] // 2                                # halves of the image: crosstalk is the same in both, a chance
    out["xt_parts"] = [xt_sums(q, src_thr, sig, own_thr, D["low_occ"]) for q in (Q[:, :h], Q[:, h:])]   # coincidence not
    out["xt_bins"] = out["xt_parts"][0] + out["xt_parts"][1]
    Na = Qf.shape[1]
    out["neg"] = np.array([np.isfinite(Qf).sum(1) * D["low_occ"], neg.sum(1)], float)
    Fn = neg.astype(float)
    out["negco"] = (Fn @ Fn.T, Fn.sum(1), Na)
    resolved = np.isfinite(gain) & (sig < FEW_E_MAX_SIGMA) & D["low_occ"]
    big = np.zeros_like(Q, bool)
    for i in range(k):
        big[i] = binary_dilation(Q[i] >= FEW_E[1], np.ones((3, 3), bool))
    F = ((Q >= FEW_E[0]) & (Q < FEW_E[1]) & ~big & resolved[:, None, None]).reshape(k, -1).astype(float)
    nfe = F.sum(1)
    mult = np.bincount(F.sum(0).astype(int), minlength=k + 1)[:k + 1].astype(float)
    out["coinc"] = (F @ F.T, nfe, Na, mult, poisson_binomial(nfe / Na) * Na, resolved)
    out["_null_state"] = (D["labels"], Yf, Mf)
    return out


def xt_sums(Q, src_thr, sig, own_thr, low_occ):
    """crosstalk sums of every source into every victim, Q (k, rows, cols) e- of the active area: per source-charge
    bin (2 lags: the victim pixel read at the same time / the next one, k, k, nb, [n, sum v, sum v^2, n below zero,
    sum q]). A victim pixel is left out when it is part of an event of the victim's own: a neighbour (3 x 3) with
    charge (> CHARGE_NSIG sigma) where the source has none (crosstalk only puts charge where the source has some), a
    value above own_thr + XT_MAX_COEF x the source charge, or more than 5 robust sigma from its bin's median; else
    one coincident track pixel next to a bright source pixel would set the slope."""
    k = len(Q)
    nb = len(XT_BINS_E) - 1
    xb = np.zeros((2, k, k, nb, 5))
    pad = np.pad(Q, ((0, 0), (1, 1), (1, 2)), constant_values=np.nan)
    charged = (pad > CHARGE_NSIG * sig[:, None, None]) & low_occ[:, None, None]   # high occupancy: charge everywhere,
                                                                                 # only the clipping applies
    offs = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    for s in range(k):
        r, c = np.nonzero(Q[s] > src_thr[s])
        if not len(r):
            continue
        qs = Q[s, r, c]
        bi = np.clip(np.digitize(qs, XT_BINS_E) - 1, 0, nb - 1)
        cap = own_thr[:, None] + XT_MAX_COEF * qs[None, :]
        flat = (np.arange(k)[:, None] * nb + bi[None, :]).ravel()
        for lag in (0, 1):                              # the victim's pixel read at the same time / the next one
            own = np.zeros((k, len(r)), bool)
            for dr, dc in offs:
                rr, cc = r + 1 + dr, c + 1 + lag + dc
                empty = ~(pad[s, rr, cc] > src_thr[s])
                own |= charged[:, rr, cc] & empty[None, :]
            V = pad[:, r + 1, c + 1 + lag]
            ok = ~own & (V <= cap) & np.isfinite(V)
            if lag:                                     # only source pixels whose next pixel has no charge: else
                ok &= ~(pad[s, r + 1, c + 2] > src_thr[s])[None, :]   # the track's next pixel's crosstalk shows
            for b in np.unique(bi):                     # clip around each charge bin's median (crosstalk moves the
                j = np.flatnonzero(bi == b)             # median; a stray coincident event is an outlier from it);
                if len(j) < XT_MIN_BIN_N:               # a bin too sparse to tell is left out
                    ok[:, j] = False
                    continue
                Vb = np.where(ok[:, j], V[:, j], np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(Vb, axis=1, keepdims=True)
                    mad = 1.4826 * np.nanmedian(np.abs(Vb - med), axis=1, keepdims=True)
                lim = np.maximum(5 * mad, 5 * sig[:, None])
                ok[:, j] &= ~(np.abs(Vb - med) > lim)
            Vz = np.where(ok, V, 0.0)
            ng = ok & (V < -NEG_NSIG * sig[:, None]) & low_occ[:, None]
            for ci, w in enumerate((ok, Vz, Vz * Vz, ng, ok * qs[None, :])):
                xb[lag, s, :, :, ci] += np.bincount(flat, weights=np.asarray(w, float).ravel(),
                                                    minlength=k * nb).reshape(k, nb)
    return xb


def bin_fit(b):
    """crosstalk coefficient from the bins of one pair (nb, [n, sum v, sum v^2, n below, sum q]): weighted line
    (intercept: the victim's offset) through the bin means against the bins' mean source charge, bins with at least
    XT_MIN_BIN_N pixels; real crosstalk is the same line in every bin, a coincidence moves one bin: the bin with the
    largest pull is dropped while it is > 4 (at least 3 bins kept; 2 bins give a line without that test); error x
    sqrt(chi2 / ndf) when that is > 1.
    Returns (coefficient, error, bins used, bins dropped)."""
    n = b[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = b[:, 1] / n
        var = b[:, 2] / n - m * m
        q = b[:, 4] / n
        w = n / var
    use = (n >= XT_MIN_BIN_N) & (var > 0) & np.isfinite(w) & (np.asarray(XT_BINS_E[:-1]) >= XT_FIT_MIN_E)
    dropped = 0
    while use.sum() >= 2:
        W, x, y = w[use], q[use], m[use]
        S, Sx, Sxx, Sy, Sxy = W.sum(), (W * x).sum(), (W * x * x).sum(), (W * y).sum(), (W * x * y).sum()
        det = S * Sxx - Sx * Sx
        if det <= 0:
            break
        c = (S * Sxy - Sx * Sy) / det
        a = (Sxx * Sy - Sx * Sxy) / det
        pull = (y - a - c * x) * np.sqrt(W)
        j = int(np.argmax(np.abs(pull)))
        if abs(pull[j]) > 4 and use.sum() > 3:
            use[np.flatnonzero(use)[j]] = False
            dropped += 1
            continue
        ndf = use.sum() - 2
        err = math.sqrt(S / det) * math.sqrt(max(1.0, (pull ** 2).sum() / ndf if ndf > 0 else 1.0))
        return float(c), float(err), int(use.sum()), dropped
    return float("nan"), float("nan"), int(use.sum()), dropped


def xt_stats(bins, bins0, pneg0):
    """(coefficient, error, |z|, bins used, bins dropped) of one lag's bins, and (observed, expected, z, source pixels)
    of the below-zero count from the same-time bins"""
    c, err, nu, nd = bin_fit(bins)
    z = abs(c / err) if np.isfinite(err) and err > 0 else 0.0
    neg_from = int(np.searchsorted(XT_BINS_E, XT_NEG_MIN_E))
    nn, obs = bins0[neg_from:, 0].sum(), bins0[neg_from:, 3].sum()
    exp = nn * pneg0
    return c, err, z, nu, nd, int(obs), float(exp), float((obs - exp) / math.sqrt(max(exp, 1))), int(nn)


def l1_sums(group, gains=None, cds="standard", max_samples=L1_MAX_SAMPLES, skip=()):
    """sums of one level-1 set (all channels read row by row together)"""
    gains = gains or {}
    nrow, ncol, S = group[0]["shape"]
    labels, acm, gens, ccds = [], [], [], []
    for it in group:
        for ch in it["chans"]:
            if f"{it['acm']}/EXT{ch + 1}" in skip:
                continue
            labels.append(f"{it['acm']}/EXT{ch + 1}")
            acm.append(it["acm"])
            ccds.append(str(it["meta"].get(f"ch{ch}", "")))
            gens.append(l1_rows(f"{it['base']}.RJ45ADCDATA{ch}", ncol, S, cds))
    k = len(labels)
    if cds == "auto" and gens:                         # the per-skip formula with the smaller pixel spread
        import raw_data as RD
        cds = RD.choose_cds(f"{group[0]['base']}.RJ45ADCDATA{group[0]['chans'][0]}", ncol, S, 0)[0]
        gens = [l1_rows(f"{it['base']}.RJ45ADCDATA{ch}", ncol, S, cds) for it in group for ch in it["chans"]
                if f"{it['acm']}/EXT{ch + 1}" not in skip]
    blocks = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048) if 2 * b <= S]
    cov = {b: [np.zeros((k, k)) for _ in range(3)] for b in blocks}
    L = min(S, SEG_L1)
    P = np.zeros((k, k, L // 2 + 1), np.complex64)
    nseg, rows_read = 0, 0
    mods = list(dict.fromkeys(acm))
    lag = np.zeros((4, len(mods), 2 * MAX_LAG + 1))
    s1 = None
    n_pix = 0
    while n_pix * S < max_samples:
        try:
            parts = [next(g) for g in gens]
        except StopIteration:
            break
        nc = min(len(x) for x in parts)                 # a file cut inside a row: the pixels every channel has
        if nc == 0:
            break
        V = np.array([x[:nc] for x in parts])           # (k, nc, S)
        rows_read += 1
        n_pix += nc
        Rz = V - V.mean(axis=2, keepdims=True)
        M = np.isfinite(Rz).all(2).astype(float)                           # (k, nc)
        Rz = np.nan_to_num(Rz)
        for b in blocks:
            nb = S // b
            Bm = Rz[:, :, :nb * b].reshape(k, nc, nb, b).mean(3)
            Mb = np.repeat(M, nb, axis=1)
            for acc, x in zip(cov[b], cov_sums(Bm.reshape(k, -1), Mb)):
                acc += x
        if s1 is None:
            s1 = np.maximum(np.sqrt((Rz ** 2).sum((1, 2)) / np.maximum(M.sum(1) * S, 1)), 1e-12)
        Z = Rz / s1[:, None, None]
        _, a, bb = module_means(Z.reshape(k, 1, -1), np.repeat(M, S, axis=1).reshape(k, 1, -1), acm)
        lag_sums(a, bb, lag)
        ns = S // L
        nseg += cross_spec(Z[:, :, :ns * L].reshape(k, nc * ns, L), P)
        if nc < ncol:
            break
    meta = group[0]["meta"]
    pt = _pixel_time({k_.upper(): v for k_, v in meta.items()}, nrow, ncol)
    return dict(labels=labels, acm=acm, ccd=ccds, S=S, blocks=blocks, cov=cov, rows=rows_read, ncol=ncol, n_pix=n_pix,
                lag=(mods, lag), spec=(L, "skip", P, nseg), skip_time=(pt / S if pt else None),
                gain=np.array([gains.get(l, np.nan) for l in labels], float), n_sets=1)


# ---- combining sets ------------------------------------------------------------------------------------------------
def _order(labels):
    def key(l):
        a, e = l.split("/EXT")
        return (int(a) if a.isdigit() else 0, a, int(e))
    return sorted(set(labels), key=key)


class Total:
    """sums of many sets in one channel order"""

    def __init__(self, labels):
        self.labels = _order(labels)
        self.ix = {l: i for i, l in enumerate(self.labels)}
        self.k = len(self.labels)
        self.d = {}
        self.info = {}

    def add(self, name, labels, arr, nlab=2):
        """adds arr (first nlab axes over labels) at the labels' places"""
        idx = [self.ix[l] for l in labels]
        if name not in self.d:
            self.d[name] = np.zeros((self.k,) * nlab + arr.shape[nlab:], arr.dtype)
        self.d[name][np.ix_(*([idx] * nlab))] += arr

    def add_mod(self, name, mods, arr):
        """arr (..., m, lags) per module (module axis -2)"""
        allm = list(dict.fromkeys(l.split("/")[0] for l in self.labels))
        idx = [allm.index(m) for m in mods]
        if name not in self.d:
            self.d[name] = np.zeros(arr.shape[:-2] + (len(allm), arr.shape[-1]))
        self.d[name][..., idx, :] += arr

    @property
    def acm(self):
        return [l.split("/")[0] for l in self.labels]

    @property
    def modules(self):
        return list(dict.fromkeys(self.acm))


def combine_avg(results):
    T = Total([l for r in results for l in r["labels"]])
    T.info = dict(sigma=np.full(T.k, np.nan), gain=np.full(T.k, np.nan), gain_src=[""] * T.k, low_occ=np.zeros(T.k, bool), ccd=[""] * T.k,
                  drift=np.zeros(T.k), n_drift=np.zeros(T.k), pixel_time=[], n_sets=0, spec_L=None, null_n=0)
    for r in results:
        L = r["labels"]
        idx = [T.ix[l] for l in L]
        T.info["sigma"][idx] = r["sigma"]
        T.info["gain"][idx] = r["gain"]
        for i, j in enumerate(idx):
            T.info["gain_src"][j], T.info["ccd"][j] = r["gain_src"][i], r["ccd"][i]
            T.info["low_occ"][j] = r["low_occ"][i]
        T.info["drift"][idx] += r["drift"]
        T.info["n_drift"][idx] += 1
        T.info["n_sets"] += 1
        if r["pixel_time"]:
            T.info["pixel_time"].append(r["pixel_time"])
        for key in ("pix", "hf", "base"):
            for c, a in zip("abc", r[key]):
                T.add(f"{key}_{c}", L, a)
        if "null" in r:
            cl, *mats = r["null"]
            for c, a in zip("abcd", mats):
                T.add(f"null_{c}", cl, a)
            T.info["null_n"] += 1
        T.add_mod("lag", r["lag"][0], r["lag"][1])
        Ls, _, P, n = r["spec"]
        if T.info["spec_L"] in (None, Ls):
            T.info["spec_L"] = Ls
            T.add("spec", L, P)
            T.info["spec_n"] = T.info.get("spec_n", 0) + n
        T.add("xt_bins0", L, r["xt_bins"][0])
        T.add("xt_bins1", L, r["xt_bins"][1])
        T.info.setdefault("xt_sets", []).extend((L, part) for part in r["xt_parts"])
        T.add("victim0", L, r["victim0"].T, 1)
        T.add("neg", L, r["neg"].T, 1)
        co, nn, na = r["negco"]
        T.add("negco", L, co)
        T.add("negco_n", L, nn, 1)
        T.info["negco_N"] = T.info.get("negco_N", 0) + na
        cc, nfe, na, mult, multexp, res = r["coinc"]
        T.add("coinc", L, cc)
        T.add("coinc_exp", L, np.outer(nfe, nfe) / na)
        T.add("coinc_n", L, nfe, 1)
        T.add("coinc_res", L, res.astype(float), 1)
        m = np.zeros(T.k + 1)
        m[:len(mult)] += mult
        e = np.zeros(T.k + 1)
        e[:len(multexp)] += multexp
        T.d["mult"] = T.d.get("mult", 0) + m
        T.d["mult_exp"] = T.d.get("mult_exp", 0) + e
    return T


def combine_l1(results):
    T = Total([l for r in results for l in r["labels"]])
    T.info = dict(ccd=[""] * T.k, gain=np.full(T.k, np.nan), n_sets=0, S=None, skip_time=[], rows=0)
    for r in results:
        if T.info["S"] not in (None, r["S"]):
            continue                                   # one number of skips per study (the first set's)
        T.info["S"], T.info["blocks"] = r["S"], r["blocks"]
        L = r["labels"]
        idx = [T.ix[l] for l in L]
        T.info["gain"][idx] = np.where(np.isfinite(r["gain"]), r["gain"], T.info["gain"][idx])
        for i, j in enumerate(idx):
            T.info["ccd"][j] = r["ccd"][i]
        T.info["n_sets"] += 1
        T.info["rows"] += r["rows"]
        T.info["n_pix"] = T.info.get("n_pix", 0) + r["n_pix"]
        if r["skip_time"]:
            T.info["skip_time"].append(r["skip_time"])
        for b in r["blocks"]:
            for c, a in zip("abc", r["cov"][b]):
                T.add(f"cov{b}_{c}", L, a)
        T.add_mod("lag", r["lag"][0], r["lag"][1])
        Ls, _, P, n = r["spec"]
        T.add("spec", L, P)
        T.info["spec_L"] = Ls
        T.info["spec_n"] = T.info.get("spec_n", 0) + n
    return T


# ---- results ------------------------------------------------------------------------------------------------------
def noise_reduction(Cv, acm):
    """per channel: (sigma, after the module's other channels' mean is subtracted, after the best linear combination
    of all others) from a covariance matrix"""
    k = len(Cv)
    sig = np.sqrt(np.diag(Cv))
    mod = np.full(k, np.nan)
    for i in range(k):
        o = [j for j in range(k) if acm[j] == acm[i] and j != i]
        if o:
            mod[i] = math.sqrt(max(Cv[i, i] - 2 * Cv[i, o].mean() + Cv[np.ix_(o, o)].mean(), 0))
    ok = np.isfinite(np.diag(Cv)) & (np.diag(Cv) > 0)
    best = np.full(k, np.nan)
    if ok.sum() > 1:
        C2 = np.nan_to_num(Cv[np.ix_(ok, ok)])
        C2 = C2 + 1e-9 * np.trace(C2) / len(C2) * np.eye(len(C2))
        best[ok] = np.sqrt(1 / np.diag(np.linalg.inv(C2)))
    return sig, mod, best


def modes(Rm, null_sd):
    """eigen-analysis of a correlation matrix: (values, vectors, threshold, number significant, common share)"""
    R = np.nan_to_num(Rm)
    np.fill_diagonal(R, 1.0)
    w, v = np.linalg.eigh(R)
    w, v = w[::-1], v[:, ::-1]
    thr = 1 + 2 * math.sqrt(len(R)) * null_sd * 1.2
    nsig = int((w > thr).sum())
    share = (v[:, :nsig] ** 2 * w[:nsig]).sum(1) if nsig else np.zeros(len(R))
    return w, v, thr, nsig, share


def module_matrix(Rm, acm):
    mods = list(dict.fromkeys(acm))
    idx = [[i for i, x in enumerate(acm) if x == m] for m in mods]
    M = np.full((len(mods), len(mods)), np.nan)
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            sub = Rm[np.ix_(ia, ib)]
            if a == b:
                sub = sub[~np.eye(len(ia), dtype=bool)]
            if np.isfinite(sub).any():
                M[a, b] = np.nanmean(sub)
    return mods, M


def _rank1(M, off, link, force, u):
    for _ in range(200):
        r = M - np.outer(u, u)
        low = np.array([r[a] <= np.median(r[a][off[a]]) if off[a].any() else np.zeros(len(M), bool)
                        for a in range(len(M))])
        w = off * ((r < link) | low | force)
        u_old = u.copy()
        for a in range(len(M)):
            d = (w[a] * u * u).sum()
            u[a] = max((w[a] * M[a] * u).sum() / d, 0) if d > 0 else 0
        if np.allclose(u, u_old, atol=1e-7):
            break
    return u


def global_residual(MM, link):
    """module x module correlation minus its array-wide part u_a u_b: rank-1 fit to the between-module entries,
    started low (a low quantile of each module's correlations) and leaving out the pairs above it by more than link,
    so that a group of linked modules (even half the array) is a link and not the array-wide level; the lower half
    of each module's pairs is always used (else a start below the level by more than link would exclude every pair
    and never move). Two halves of the array fit their cross pairs equally well with u scaled up on one side and
    down on the other, so each group found is tried as array-wide level (its pairs forced into the fit) and the fit
    with the fewest links is kept (pairs below the level count 10 x: it is a floor): (residual, u)"""
    n = len(MM)
    off = ~np.eye(n, dtype=bool) & np.isfinite(MM)
    M = np.nan_to_num(MM)
    u0 = np.sqrt(np.maximum([np.quantile(M[a][off[a]], 0.2) if off[a].any() else 0 for a in range(n)], 0))
    none = np.zeros((n, n), bool)
    best = _rank1(M, off, link, none, u0.copy())
    n_links = lambda u: int(((M - np.outer(u, u)) > link)[off].sum() + 10 * ((M - np.outer(u, u)) < -link)[off].sum())
    mods = list(range(n))
    for _ in range(4):
        tried = False
        for g in groups_of(mods, M - np.outer(best, best), link):
            force = np.zeros((n, n), bool)
            force[np.ix_(g, g)] = True
            u = _rank1(M, off, link, force & off, best.copy())
            if n_links(u) < n_links(best):
                best, tried = u, True
                break
        if not tried:
            break
    return MM - np.outer(best, best), best


def own_excess(Mres):
    """per module: correlation of its CCDs with each other beyond the array-wide level and beyond its strongest
    link to another module (noise of its own ACM)"""
    ex = np.full(len(Mres), np.nan)
    for a in range(len(Mres)):
        o = np.delete(Mres[a], a)
        top = max(float(np.nanmax(o)), 0.0) if np.isfinite(o).any() else 0.0
        ex[a] = Mres[a, a] - top
    return ex


def noisy_of(mods, Mres, thr):
    """modules whose own-ACM correlation (own_excess) stands out from the typical module's by more than
    max(thr, 5 robust sigma)"""
    ex = own_excess(Mres)
    med = float(np.nanmedian(ex))
    cut = med + max(thr, 5 * 1.4826 * float(np.nanmedian(np.abs(ex - med))))
    return [m for m, e in zip(mods, ex) if np.isfinite(e) and e > cut]


def nested_groups(mods, Mres, link):
    """[(threshold, groups)] at link x 1, 2, 4, 8 (each partition once): a group inside a larger one shows at the
    higher threshold"""
    out, seen = [], set()
    for f in (1, 2, 4, 8):
        g = groups_of(mods, Mres, f * link)
        key = tuple(tuple(x) for x in g)
        if g and key not in seen:
            seen.add(key)
            out.append((round(f * link, 4), g))
    return out


def module_rows(res):
    """modules.csv: every module pair (and each module with itself) with its correlation and residual"""
    rows, mods = [], res["mods"]
    for a in range(len(mods)):
        for b in range(a, len(mods)):
            rows.append(dict(module_a=mods[a], module_b=mods[b], corr=float(res["MM"][a, b]),
                             residual=float(res["MP"][a, b]), linked=bool(a != b and res["MP"][a, b] > res["link_thr"]),
                             own_acm_excess=float(res["own"][a]) if a == b else None))
    return rows


def groups_of(mods, Mres, thr):
    """connected modules: residual module correlation above thr"""
    n = len(mods)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in range(n):
        for b in range(a + 1, n):
            if np.isfinite(Mres[a, b]) and Mres[a, b] > thr:
                parent[find(a)] = find(b)
    out = {}
    for a in range(n):
        out.setdefault(find(a), []).append(mods[a])
    return [g for g in out.values() if len(g) > 1]


def lines_of(P, n, acm, unit_to_hz=None, unit="pixel"):
    """coherence lines: (rows for lines.csv, freqs, module coherence (m, m, f), mean coherence (f), psd (k, f))"""
    k, _, F = P.shape
    psd = np.real(np.einsum("iif->if", P)) / max(n, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = np.abs(P) ** 2 / np.maximum(np.real(np.einsum("iif->if", P))[:, None, :] *
                                          np.real(np.einsum("iif->if", P))[None, :, :], 1e-30)
    L = 2 * (F - 1)
    f = np.arange(F) / L
    mods = list(dict.fromkeys(acm))
    idx = [[i for i, x in enumerate(acm) if x == m] for m in mods]
    MC = np.zeros((len(mods), len(mods), F))
    for a, ia in enumerate(idx):
        for b, ib in enumerate(idx):
            sub = coh[np.ix_(ia, ib)]
            if a == b:
                sub = sub[~np.eye(len(ia), dtype=bool)]
            MC[a, b] = sub.reshape(-1, F).mean(0) if sub.size else 0
    off = ~np.eye(k, dtype=bool)
    mean_coh = coh[off].mean(0)
    thr = max(LINE_MIN_COH, 20.0 / max(n, 1))
    rows = []
    for j in range(2, F - 1):
        lo, hi = max(1, j - 12), min(F, j + 13)
        hot = []
        for a in range(len(mods)):
            for b in range(a, len(mods)):
                c = MC[a, b]
                nb = np.r_[c[lo:j - 1], c[j + 2:hi]]
                if len(nb) < 8:
                    continue
                base = np.median(nb)
                spread = 1.4826 * np.median(np.abs(nb - base)) + 1.0 / max(n, 1)
                if c[j] > thr and c[j] > 2 * base and c[j] - base > 8 * spread \
                        and c[j] >= c[j - 1] and c[j] >= c[j + 1]:
                    hot.append((a, b, float(c[j])))
        if hot:
            ms = sorted({mods[a] for a, b, _ in hot} | {mods[b] for a, b, _ in hot}, key=lambda x: int(x) if x.isdigit() else 0)
            rows.append(dict(freq=float(f[j]), unit=f"cycles/{unit}", hz=(f[j] / unit_to_hz if unit_to_hz else None),
                             modules=" ".join(ms), n_pairs=len(hot), max_coherence=max(h[2] for h in hot),
                             within_module_only=all(a == b for a, b, _ in hot)))
    return rows, f, MC, mean_coh, psd


def lag_table(T):
    acc = T.d["lag"]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = acc[0] / np.sqrt(acc[1] * acc[2])
    rows = []
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    for m, cm, n in zip(T.modules, c, acc[3]):
        if not np.isfinite(cm).any():
            continue
        j = int(np.nanargmax(cm))
        j0 = MAX_LAG
        N = max(float(n[j0]), 1.0)
        z = (cm[j] - cm[j0]) * math.sqrt(N / 2) if j != j0 else 0.0           # conservative: the two correlate
        peak = float(cm[j]) * math.sqrt(N)                 # the peak itself has to be a clear correlation
        rows.append(dict(module=m, lag=int(-lags[j]), corr_at_lag=float(cm[j]), corr_at_0=float(cm[j0]), nsig=float(z),
                         peak_nsig=peak, flagged=bool(j != j0 and z > FLAG_NSIG and peak > FLAG_NSIG),
                         curve=[float(x) for x in cm]))
    return rows


def persistence(T, s, vv, xb, xb1, pneg0, scale):
    """crosstalk is a property of the hardware, a chance coincidence happens once, in one place: the smallest
    significance of the pair with any one half-image (top / bottom half of a readout) left out ({persistent: True /
    False, min_nsig_loo})"""
    sets = T.info.get("xt_sets", [])
    ls, lv = T.labels[s], T.labels[vv]
    if len(sets) < 2:
        return dict(persistent=None, min_nsig_loo=None)
    worst = float("inf")
    for L, b in sets:
        if ls not in L or lv not in L:
            continue
        i, j = L.index(ls), L.index(lv)
        a0 = xb[s, vv] - b[0][i, j]
        a1 = xb1[s, vv] - b[1][i, j]
        st0, st1 = xt_stats(a0, a0, pneg0), xt_stats(a1, a0, pneg0)
        z = max(st0[2] / scale[0], st1[2] / scale[1], st0[7] / scale[2] if st0[5] >= 5 else 0.0)
        worst = min(worst, z)
    if not np.isfinite(worst):
        return dict(persistent=None, min_nsig_loo=None)
    return dict(persistent=bool(worst > FLAG_NSIG), min_nsig_loo=round(worst, 2))


def finish_avg(T):
    """matrices, tables and flags of the averaged-image study"""
    d, k = T.d, T.k
    res = dict(labels=T.labels, acm=T.acm, modules=T.modules, info=T.info)
    R = corr_of(d["pix_a"], d["pix_b"], d["pix_c"])
    Rh = corr_of(d["hf_a"], d["hf_b"], d["hf_c"])
    Rb = corr_of(d["base_a"], d["base_b"], d["base_c"], 20)
    res.update(R=R, Rh=Rh, Rb=Rb, n_pix=d["pix_c"])
    if "null_a" in d:
        with np.errstate(invalid="ignore", divide="ignore"):
            Rn = d["null_a"] / np.sqrt(d["null_b"] * d["null_c"])
        Rn[d["null_d"] < 10] = np.nan
        v = Rn[np.isfinite(Rn)]               # robust: a periodic line (same frequency, any phase) correlates across
        null_sd = float(1.4826 * np.median(np.abs(v - np.median(v))))         # readouts too
        res["null_src"] = "different readouts"
    else:
        Rn = None
        null_sd = float(1 / math.sqrt(max(np.nanmedian(d["pix_c"]), 1)))
        res["null_src"] = "1/sqrt(N) (one readout only: no null measured)"
    res["null_sd"], res["Rn"] = null_sd, Rn
    res["base_sd"] = float(1 / math.sqrt(max(np.nanmedian(d["base_c"]), 1)))
    Cv = d["pix_a"] / np.maximum(d["pix_c"], 1)
    sig, smod, sbest = noise_reduction(Cv, T.acm)
    w, v, thr, nsig, share = modes(R, null_sd)
    res.update(eig=w, vec=v, eig_thr=thr, n_modes=nsig, share=share)
    mods, MM = module_matrix(R, T.acm)
    link = max(FLAG_NSIG * null_sd / 2, MOD_LINK_MIN)
    MP, _ = global_residual(MM, link)
    nest = nested_groups(mods, MP, link)
    res.update(mods=mods, MM=MM, MP=MP, groups=nest[0][1] if nest else [], nested=nest, link_thr=link,
               own=own_excess(MP), noisy_modules=noisy_of(mods, MP, link))
    pt = float(np.median(T.info["pixel_time"])) if T.info["pixel_time"] else None
    res["lines"], res["freq"], res["MC"], res["mean_coh"], res["psd"] = lines_of(d["spec"], T.info.get("spec_n", 0),
                                                                              T.acm, pt, "pixel")
    res["alignment"] = lag_table(T)
    # crosstalk
    xs = []
    v0 = d["victim0"]
    mean0 = v0[:, 1] / np.maximum(v0[:, 0], 1)
    pneg0 = v0[:, 2] / np.maximum(v0[:, 0], 1)
    xb, xb1 = d["xt_bins0"], d["xt_bins1"]
    gain = T.info["gain"]
    # The bin errors assume independent victim pixels; source pixels come in tracks (neighbouring pixel times) and
    # the victim's noise is correlated in time (slow common modes, lines), so they can be too small for a victim.
    # Almost no source couples into a given victim, so the typical |z| over all sources into it measures by how much:
    # per victim, the significances are divided by max(1, median |z| / 0.674) (below-zero: robust spread of z).
    st = {(s, vv): (xt_stats(xb[s, vv], xb[s, vv], pneg0[vv]), xt_stats(xb1[s, vv], xb[s, vv], pneg0[vv]))
          for s in range(k) for vv in range(k) if s != vv}
    scale = np.ones((3, k))
    for vv in range(k):
        z = np.array([[st[s, vv][0][2], st[s, vv][1][2], st[s, vv][0][7]] for s in range(k) if s != vv and
                      st[s, vv][0][8] > 0])
        if len(z) >= 8:
            scale[0, vv] = max(1.0, np.median(z[:, 0]) / 0.674)
            scale[1, vv] = max(1.0, np.median(z[:, 1]) / 0.674)
            scale[2, vv] = max(1.0, 1.4826 * np.median(np.abs(z[:, 2] - np.median(z[:, 2]))))
    res["xt_scale"] = scale
    for s in range(k):
        for vv in range(k):
            if s == vv:
                continue
            (b0, e0, z0, nu0, nd0, obs, exp, zn, nn), (b1, e1, z1, nu1, nd1, *_) = st[s, vv]
            c0, c1, cn = scale[:, vv]
            row = dict(source=T.labels[s], victim=T.labels[vv], same_module=T.acm[s] == T.acm[vv],
                       unit="e-/e-" if np.isfinite(gain[s]) and np.isfinite(gain[vv]) else "ADU/ADU",
                       coef=b0, err=e0 * c0, nsig=z0 / c0, bins=nu0, bins_dropped=nd0,
                       coef_next=b1, err_next=e1 * c1, nsig_next=z1 / c1, bins_next=nu1, bins_dropped_next=nd1,
                       neg_obs=obs, neg_exp=exp, neg_nsig=zn / cn, n_source=nn)
            row["flagged"] = bool(row["nsig"] > FLAG_NSIG or row["nsig_next"] > FLAG_NSIG
                                  or (row["neg_nsig"] > FLAG_NSIG and obs >= 5))
            if row["flagged"]:
                row.update(persistence(T, s, vv, xb, xb1, pneg0[vv], (c0, c1, cn)))
                row["flagged"] = row["persistent"] is not False
            xs.append(row)
    res["crosstalk"] = xs
    res["xt_mean0"], res["xt_bins"] = mean0, xb
    # per channel
    na, nn = d["neg"][:, 0], d["neg"][:, 1]
    from scipy.stats import norm
    pexp = norm.cdf(-NEG_NSIG)
    co, cn, N = d["negco"], d["negco_n"], T.info["negco_N"]
    ch = []
    for i in range(k):
        e = na[i] * pexp
        ch.append(dict(channel=T.labels[i], module=T.acm[i], ccd=T.info["ccd"][i], gain=float(gain[i]),
                       gain_from=T.info["gain_src"][i], noise=float(T.info["sigma"][i]),
                       noise_unit="e-" if np.isfinite(gain[i]) else "ADU", noise_cov=float(sig[i]),
                       noise_after_module_cm=float(smod[i]), noise_after_best_cm=float(sbest[i]),
                       common_share=float(share[i]),
                       neg_frac=float(nn[i] / na[i]) if na[i] else float("nan"), neg_frac_gauss=float(pexp),
                       neg_excess_nsig=float((nn[i] - e) / math.sqrt(max(e, 1))) if na[i] else float("nan"),
                       drift=float(T.info["drift"][i] / max(T.info["n_drift"][i], 1)),
                       few_e_pixels=int(d["coinc_n"][i]), few_e_used=bool(d["coinc_res"][i] > 0)))
    res["channels"] = ch
    # pairs: correlations, coincidences
    cexp = d["coinc_exp"]
    nexp = np.outer(cn, cn) / max(N, 1)
    res["coinc"], res["coinc_exp"], res["negco"], res["negco_exp"] = d["coinc"], cexp, co, nexp
    res["mult"], res["mult_exp"] = d["mult"], d["mult_exp"]
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            r = dict(a=T.labels[i], b=T.labels[j], same_module=T.acm[i] == T.acm[j], pixel_corr=float(R[i, j]),
                     pixel_corr_hf=float(Rh[i, j]), baseline_corr=float(Rb[i, j]),
                     pixel_nsig=float(R[i, j] / null_sd) if null_sd > 0 else np.nan,
                     baseline_nsig=float(Rb[i, j] / res["base_sd"]),
                     coinc_obs=int(d["coinc"][i, j]), coinc_exp=float(cexp[i, j]),
                     coinc_nsig=float((d["coinc"][i, j] - cexp[i, j]) / math.sqrt(max(cexp[i, j], 1))),
                     negco_obs=int(co[i, j]), negco_exp=float(nexp[i, j]),
                     negco_nsig=float((co[i, j] - nexp[i, j]) / math.sqrt(max(nexp[i, j], 1))))
            r["flags"] = " ".join(n for n, z in (("pixel", r["pixel_nsig"]), ("baseline", r["baseline_nsig"]),
                                                  ("coincidence", r["coinc_nsig"]), ("negative", r["negco_nsig"]))
                                  if np.isfinite(z) and abs(z) > FLAG_NSIG)
            pairs.append(r)
    res["pairs"] = pairs
    return res


def finish_l1(T):
    d, S = T.d, T.info["S"]
    res = dict(labels=T.labels, acm=T.acm, modules=T.modules, info=T.info, S=S, blocks=T.info["blocks"])
    Rs, sig, smod, sbest = {}, {}, {}, {}
    for b in T.info["blocks"]:
        Rs[b] = corr_of(d[f"cov{b}_a"], d[f"cov{b}_b"], d[f"cov{b}_c"], 30)
        Cv = d[f"cov{b}_a"] / np.maximum(d[f"cov{b}_c"], 1)
        sig[b], smod[b], sbest[b] = noise_reduction(Cv, T.acm)
    res.update(Rs=Rs, sig=sig, smod=smod, sbest=sbest)
    s1 = sig[1] / math.sqrt(1 - 1 / S)
    res["sigma1"] = s1
    res["white"] = {b: s1 * math.sqrt(1 / b - 1 / S) for b in T.info["blocks"]}
    n1 = float(np.nanmedian(d["cov1_c"]))
    res["null_sd"] = 1 / math.sqrt(max(n1, 1))
    st = float(np.median(T.info["skip_time"])) if T.info["skip_time"] else None
    res["lines"], res["freq"], res["MC"], res["mean_coh"], res["psd"] = lines_of(d["spec"], T.info["spec_n"], T.acm, st, "skip")
    res["alignment"] = lag_table(T)
    w, v, thr, nsig, share = modes(Rs[1], res["null_sd"])
    res.update(eig=w, vec=v, eig_thr=thr, n_modes=nsig, share=share)
    mods, MM = module_matrix(Rs[1], T.acm)
    link = max(FLAG_NSIG * res["null_sd"] / 2, MOD_LINK_MIN)
    MP, _ = global_residual(MM, link)
    nest = nested_groups(mods, MP, link)
    res.update(mods=mods, MM=MM, MP=MP, groups=nest[0][1] if nest else [], nested=nest, link_thr=link,
               own=own_excess(MP), noisy_modules=noisy_of(mods, MP, link))
    bmax = T.info["blocks"][-1]
    _, MMx = module_matrix(Rs[bmax], T.acm)
    res["MMx"] = MMx
    return res


# ---- report --------------------------------------------------------------------------------------------------------
def _bounds(acm):
    return [i for i in range(1, len(acm)) if acm[i] != acm[i - 1]]


def heat(ax, M, acm, title, lim=None, cmap="coolwarm", diag0=True):
    M = np.array(M, float)
    if diag0 and M.shape[0] == M.shape[1]:
        np.fill_diagonal(M, np.nan)
    lim = lim or max(float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 0.1, 1e-6)
    im = ax.imshow(M, cmap=cmap, vmin=-lim if cmap == "coolwarm" else 0, vmax=lim, interpolation="nearest")
    for b in _bounds(acm):
        ax.axhline(b - 0.5, color="k", lw=0.3)
        ax.axvline(b - 0.5, color="k", lw=0.3)
    mods = list(dict.fromkeys(acm))
    cen = [np.mean([i for i, x in enumerate(acm) if x == m]) for m in mods]
    step = max(1, len(mods) // 26)
    ax.set_xticks(cen[::step], mods[::step], rotation=90, fontsize=6)
    ax.set_yticks(cen[::step], mods[::step], fontsize=6)
    ax.set_title(title, fontsize=8)
    return im


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _csv(path, rows, keys=None):
    if not rows:
        return
    keys = keys or [k for k in rows[0] if k != "curve"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([round(v, 6) if isinstance(v, float) else v for v in (r.get(k) for k in keys)])


def _matrix_csv(path, M, labels):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([""] + labels)
        for l, r in zip(labels, M):
            w.writerow([l] + [round(float(x), 5) for x in r])


def array_map(ax, vals, acm, title, cmap="viridis", lim=None):
    """channels as a CCD x module grid"""
    mods = list(dict.fromkeys(acm))
    G = np.full((4, len(mods)), np.nan)
    for i, (a, v) in enumerate(zip(acm, vals)):
        G[min(sum(1 for x in acm[:i] if x == a), 3), mods.index(a)] = v
    if cmap == "coolwarm":
        lim = lim or float(np.nanmax(np.abs(G)))
        im = ax.imshow(G, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(G, cmap=cmap, aspect="auto", vmin=0 if lim is None else None, vmax=lim)
    ax.set_xticks(range(len(mods)), mods, rotation=90, fontsize=6)
    ax.set_yticks(range(4), [f"EXT{i + 1}" for i in range(4)], fontsize=6)
    ax.set_title(title, fontsize=8)
    return im


def report_avg(res, out):
    plt = _plt()
    figs = []
    acm, lab = res["acm"], res["labels"]
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.3))
    lim = max(6 * res["null_sd"], float(np.nanpercentile(np.abs(res["R"] - np.diag(np.diag(res["R"]))), 99.5)))
    for a, M, t in ((ax[0], res["R"], "pixel noise correlation"), (ax[1], res["Rh"], "pixel correlation within rows (hf)"),
                    (ax[2], res["Rb"], "row-to-row baseline change correlation")):
        fig.colorbar(heat(a, M, acm, t, lim if a is not ax[2] else None), ax=a, fraction=0.046)
    fig.suptitle(f"averaged images: {len(lab)} channels, {res['info']['n_sets']} readouts; null spread "
                 f"{res['null_sd']:.4f} ({res['null_src']})", fontsize=9)
    fig.tight_layout()
    figs.append(_save(fig, out, "avg_correlation.png"))
    fig, ax = plt.subplots(2, 3, figsize=(19, 8))
    ax[0, 0].semilogy(np.arange(1, len(res["eig"]) + 1), np.maximum(res["eig"], 1e-3), ".-")
    ax[0, 0].axhline(res["eig_thr"], color="r", ls="--", lw=0.8, label=f"random-matrix bound {res['eig_thr']:.2f}")
    ax[0, 0].set(xlabel="mode", ylabel="eigenvalue", title=f"{res['n_modes']} shared noise mode(s)")
    ax[0, 0].legend(fontsize=7)
    for j, a in enumerate([ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]]):
        if j < max(res["n_modes"], 1) and j < len(res["eig"]):
            fig.colorbar(array_map(a, res["vec"][:, j] * math.sqrt(max(res["eig"][j], 0)), acm,
                                   f"mode {j + 1} (eigenvalue {res['eig'][j]:.2f}): loading", "coolwarm"), ax=a)
        else:
            a.axis("off")
    fig.colorbar(array_map(ax[1, 2], res["share"], acm, "common share of each channel's noise", lim=None), ax=ax[1, 2])
    fig.tight_layout()
    figs.append(_save(fig, out, "avg_modes.png"))
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.3))
    for a, M, t in ((ax[0], res["MM"], "module x module (mean over CCD pairs; diagonal: within the module)"),
                    (ax[1], res["MP"], "after the array-wide level (robust rank-1 fit); groups: " +
                     "; ".join(" ".join(g) for g in res["groups"])[:90])):
        lim = float(np.nanmax(np.abs(M))) or 0.1
        im = a.imshow(M, cmap="coolwarm", vmin=-lim, vmax=lim)
        a.set_xticks(range(len(res["mods"])), res["mods"], rotation=90, fontsize=6)
        a.set_yticks(range(len(res["mods"])), res["mods"], fontsize=6)
        a.set_title(t, fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    figs.append(_save(fig, out, "avg_modules.png"))
    figs.append(spectra_fig(res, out, "avg", "pixel"))
    figs.append(crosstalk_fig(res, out))
    figs.append(coinc_fig(res, out))
    figs.append(alignment_fig(res, out, "avg", "pixels"))
    fig, ax = plt.subplots(2, 2, figsize=(16, 7))
    ch = res["channels"]
    fig.colorbar(array_map(ax[0, 0], [c["noise"] for c in ch], acm, "noise (e-, ADU where no gain)"), ax=ax[0, 0])
    fig.colorbar(array_map(ax[0, 1], [1 - c["noise_after_best_cm"] / c["noise_cov"] if c["noise_cov"] > 0 else np.nan
                                      for c in ch], acm, "noise reduction possible by common-mode subtraction (fraction)"),
                 ax=ax[0, 1])
    fig.colorbar(array_map(ax[1, 0], [c["neg_excess_nsig"] for c in ch], acm,
                           f"pixels below -{NEG_NSIG:g} sigma: excess over a Gaussian [sigma]", "coolwarm"), ax=ax[1, 0])
    fig.colorbar(array_map(ax[1, 1], [c["drift"] for c in ch], acm, "baseline drift over the image (e-)", "coolwarm"),
                 ax=ax[1, 1])
    fig.tight_layout()
    figs.append(_save(fig, out, "avg_channels.png"))
    _matrix_csv(os.path.join(out, "avg_pixel_corr.csv"), res["R"], lab)
    _matrix_csv(os.path.join(out, "avg_pixel_corr_hf.csv"), res["Rh"], lab)
    _matrix_csv(os.path.join(out, "avg_baseline_corr.csv"), res["Rb"], lab)
    _csv(os.path.join(out, "avg_channels.csv"), ch)
    _csv(os.path.join(out, "avg_pairs.csv"), res["pairs"])
    _csv(os.path.join(out, "avg_crosstalk.csv"), sorted(res["crosstalk"], key=lambda r: -max(r["nsig"], r["nsig_next"], r["neg_nsig"])))
    _csv(os.path.join(out, "avg_lines.csv"), res["lines"])
    _csv(os.path.join(out, "avg_alignment.csv"), res["alignment"])
    _csv(os.path.join(out, "avg_modules.csv"), module_rows(res))
    return figs


def _save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=90)
    _plt().close(fig)
    return p


def spectra_fig(res, out, pre, unit):
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    f = res["freq"]
    psd = res["psd"]
    ax[0].semilogy(f[1:], np.median(psd[:, 1:], 0), label="median channel")
    ax[0].semilogy(f[1:], np.max(psd[:, 1:], 0), lw=0.6, label="largest")
    ax[0].set(xlabel=f"frequency [cycles/{unit}]", ylabel="noise power (sigma units)", title="noise spectrum")
    ax[0].legend(fontsize=7)
    ax[1].plot(f[1:], res["mean_coh"][1:])
    for ln in res["lines"]:
        ax[1].axvline(ln["freq"], color="r", lw=0.5, alpha=0.5)
    ax[1].set(xlabel=f"frequency [cycles/{unit}]", ylabel="coherence", title="mean coherence of all pairs; lines (red)")
    mc = np.array([res["MC"][a][[b for b in range(len(res["mods"])) if b != a]].mean(0) for a in range(len(res["mods"]))])
    im = ax[2].imshow(mc[:, 1:], aspect="auto", extent=[f[1], f[-1], len(res["mods"]) - 0.5, -0.5], cmap="magma")
    ax[2].set_yticks(range(len(res["mods"])), res["mods"], fontsize=6)
    ax[2].set(xlabel=f"frequency [cycles/{unit}]", title="coherence of each module with the others")
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    return _save(fig, out, f"{pre}_spectra.png")


def alignment_fig(res, out, pre, unit):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4))
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    for r in res["alignment"]:
        c = np.array(r["curve"])
        ax.plot(lags, c / max(np.nanmax(c), 1e-12), lw=1.5 if r["flagged"] else 0.4,
                label=f"{r['module']} (lag {r['lag']:+d})" if r["flagged"] else None)
    ax.set(xlabel=f"lag of the other modules [{unit}]", ylabel="correlation / its maximum",
           title="each module's noise against the other modules' (peak at 0 = read in step)")
    if any(r["flagged"] for r in res["alignment"]):
        ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out, f"{pre}_alignment.png")


def crosstalk_fig(res, out):
    plt = _plt()
    k = len(res["labels"])
    ix = {l: i for i, l in enumerate(res["labels"])}
    Mz = np.zeros((k, k))
    Mc = np.full((k, k), np.nan)
    for r in res["crosstalk"]:
        i, j = ix[r["source"]], ix[r["victim"]]
        Mz[i, j] = r["flagged"]
        Mc[i, j] = r["coef"]
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    Mshow = np.where(Mz > 0, Mc, np.nan)
    fig.colorbar(heat(ax[0], Mshow, res["acm"], f"crosstalk coefficient where > {FLAG_NSIG:g} sigma (row = source)"),
                 ax=ax[0], fraction=0.046)
    top = sorted([r for r in res["crosstalk"] if r["flagged"]], key=lambda r: -max(r["nsig"], r["neg_nsig"]))[:8]
    xb = res["xt_bins"]
    for r in top:
        i, j = ix[r["source"]], ix[r["victim"]]
        b = xb[i, j]
        m = b[:, 1] / np.maximum(b[:, 0], 1) - res["xt_mean0"][j]
        nf = b[:, 3] / np.maximum(b[:, 0], 1)
        ok = b[:, 0] >= XT_MIN_BIN_N
        q = np.where(ok, b[:, 4] / np.maximum(b[:, 0], 1), np.nan)
        ax[1].plot(q[ok], m[ok], ".-", label=f"{r['source']} -> {r['victim']}")
        ok2 = ok & (b[:, 3] > 0)
        ax[2].plot(q[ok2], nf[ok2], ".-", label=f"{r['source']} -> {r['victim']}")
    ax[1].set(xscale="symlog", xlabel="source charge [e-]", ylabel="victim shift [e-]",
              title="victim mean shift against source charge (flagged pairs)")
    ax[2].set(xscale="log", yscale="log", xlabel="source charge [e-]",
              ylabel=f"fraction below -{NEG_NSIG:g} sigma", title="victim pixels below zero against source charge")
    ax[2].axhline(0.00135, color="k", ls=":", lw=0.7)
    for a in ax[1:]:
        if top:
            a.legend(fontsize=6)
    fig.tight_layout()
    return _save(fig, out, "avg_crosstalk.png")


def coinc_fig(res, out):
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (res["coinc"] - res["coinc_exp"]) / np.sqrt(np.maximum(res["coinc_exp"], 1))
        zn = (res["negco"] - res["negco_exp"]) / np.sqrt(np.maximum(res["negco_exp"], 1))
    fig.colorbar(heat(ax[0], z, res["acm"], f"few-e coincidences: excess [sigma] ({FEW_E[0]:g}-{FEW_E[1]:g} e-)"),
                 ax=ax[0], fraction=0.046)
    fig.colorbar(heat(ax[1], zn, res["acm"], f"pixels below -{NEG_NSIG:g} sigma together: excess [sigma]"),
                 ax=ax[1], fraction=0.046)
    m, e = res["mult"], res["mult_exp"]
    n = np.arange(len(m))
    top = max(int(np.max(np.flatnonzero((m > 0) | (e > 0.5)), initial=1)) + 1, 3)
    ax[2].bar(n[:top] - 0.2, m[:top], 0.4, label="observed")
    ax[2].bar(n[:top] + 0.2, e[:top], 0.4, label="chance (Poisson-binomial)")
    ax[2].set(yscale="log", xlabel="channels with a few-e pixel at the same pixel time", ylabel="pixel times")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out, "avg_coincidences.png")


def report_l1(res, out):
    plt = _plt()
    figs = []
    acm, lab, B = res["acm"], res["labels"], res["blocks"]
    bmax = B[-1]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.3))
    for a, b in zip(ax, (1, bmax)):
        fig.colorbar(heat(a, res["Rs"][b], acm, f"per-skip residual correlation, means of {b} skip(s)"), ax=a, fraction=0.046)
    fig.suptitle(f"level 1: {len(lab)} channels, {res['info']['n_sets']} readouts, {res['S']} skips, "
                 f"{res['info']['n_pix']} pixels", fontsize=9)
    fig.tight_layout()
    figs.append(_save(fig, out, "l1_correlation.png"))
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    mods = res["mods"]
    for a, m in enumerate(mods):
        ia = [i for i, x in enumerate(acm) if x == m]
        within = [np.nanmean(res["Rs"][b][np.ix_(ia, ia)][~np.eye(len(ia), dtype=bool)]) if len(ia) > 1 else np.nan for b in B]
        ax[0].plot(B, within, lw=0.6)
    others = [np.nanmean(np.where(np.equal.outer(acm, acm), np.nan, res["Rs"][b])) for b in B]
    ax[0].plot(B, others, "k-", lw=2, label="between modules (mean)")
    ax[0].set(xscale="log", xlabel="skips averaged N", ylabel="correlation",
              title="correlation vs N: within each module (thin) and between modules")
    ax[0].legend(fontsize=7)
    ratio = np.array([res["sig"][b] / res["white"][b] for b in B])
    rb = np.array([res["sbest"][b] / res["white"][b] for b in B])
    rm = np.array([res["smod"][b] / res["white"][b] for b in B])
    ax[1].plot(B, np.nanmedian(ratio, 1), "k-", label="median channel")
    ax[1].plot(B, np.nanmax(ratio, 1), "k:", label="worst channel")
    ax[1].plot(B, np.nanmedian(rm, 1), "b-", label="after module common mode (median)")
    ax[1].plot(B, np.nanmedian(rb, 1), "g-", label="after best common mode (median)")
    ax[1].axhline(1, color="gray", lw=0.6)
    ax[1].set(xscale="log", xlabel="skips averaged N", ylabel="noise / white expectation",
              title="noise of N-skip means against white noise")
    ax[1].legend(fontsize=7)
    fig.colorbar(array_map(ax[2], 1 - res["sbest"][bmax] / res["sig"][bmax], acm,
                           f"noise reduction possible by common-mode subtraction at N={bmax}"), ax=ax[2])
    fig.tight_layout()
    figs.append(_save(fig, out, "l1_noise_vs_skips.png"))
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    ax[0].semilogy(np.arange(1, len(res["eig"]) + 1), np.maximum(res["eig"], 1e-3), ".-")
    ax[0].axhline(res["eig_thr"], color="r", ls="--", lw=0.8)
    ax[0].set(xlabel="mode", ylabel="eigenvalue", title=f"{res['n_modes']} shared mode(s) (per skip)")
    lim = float(np.nanmax(np.abs(res["MP"]))) or 0.1
    im = ax[1].imshow(res["MP"], cmap="coolwarm", vmin=-lim, vmax=lim)
    ax[1].set_xticks(range(len(mods)), mods, rotation=90, fontsize=6)
    ax[1].set_yticks(range(len(mods)), mods, fontsize=6)
    ax[1].set_title("module x module after the array-wide level (per skip); groups: " +
                    "; ".join(" ".join(g) for g in res["groups"])[:70], fontsize=8)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.colorbar(array_map(ax[2], res["share"], acm, "common share of the per-skip noise"), ax=ax[2])
    fig.tight_layout()
    figs.append(_save(fig, out, "l1_modes.png"))
    figs.append(spectra_fig(res, out, "l1", "skip"))
    figs.append(alignment_fig(res, out, "l1", "skips"))
    for b in (1, bmax):
        _matrix_csv(os.path.join(out, f"l1_skip_corr_N{b}.csv"), res["Rs"][b], lab)
    rows = []
    for i, l in enumerate(lab):
        r = dict(channel=l, module=acm[i], ccd=res["info"]["ccd"][i], sigma1_adu=float(res["sigma1"][i]),
                 gain=float(res["info"]["gain"][i]), common_share=float(res["share"][i]))
        for b in B:
            r[f"noise_ratio_N{b}"] = float(res["sig"][b][i] / res["white"][b][i])
            r[f"after_best_ratio_N{b}"] = float(res["sbest"][b][i] / res["white"][b][i])
        rows.append(r)
    res["channels"] = rows
    _csv(os.path.join(out, "l1_channels.csv"), rows)
    _csv(os.path.join(out, "l1_lines.csv"), res["lines"])
    _csv(os.path.join(out, "l1_alignment.csv"), res["alignment"])
    _csv(os.path.join(out, "l1_modules.csv"), module_rows(res))
    pairs = []
    for i in range(len(lab)):
        for j in range(i + 1, len(lab)):
            r = dict(a=lab[i], b=lab[j], same_module=acm[i] == acm[j])
            for b in B:
                r[f"corr_N{b}"] = float(res["Rs"][b][i, j])
            r["nsig_N1"] = r["corr_N1"] / res["null_sd"]
            pairs.append(r)
    _csv(os.path.join(out, "l1_pairs.csv"), pairs)
    return figs


def summary(avg, l1):
    s = {}
    if avg:
        s["averaged"] = dict(
            channels=len(avg["labels"]), readouts=avg["info"]["n_sets"], null_spread=avg["null_sd"],
            shared_modes=avg["n_modes"], module_groups=avg["nested"], noisy_modules=avg["noisy_modules"],
            crosstalk_error_scale_median=[float(np.median(x)) for x in avg["xt_scale"]],
            flagged_pairs=sum(1 for p in avg["pairs"] if p["flags"]),
            crosstalk_flagged=[(r["source"], r["victim"], r["coef"], r["nsig"], r["neg_nsig"], r["coef_next"], r["nsig_next"],
                                r.get("min_nsig_loo"))
                               for r in avg["crosstalk"] if r["flagged"]],
            high_occupancy_or_unresolved=[c["channel"] for c, lo in zip(avg["channels"], avg["info"]["low_occ"]) if not lo],
            lines=[(ln["freq"], ln["hz"], ln["modules"]) for ln in avg["lines"]],
            misaligned=[(r["module"], r["lag"], r["nsig"]) for r in avg["alignment"] if r["flagged"]],
            negative_tail=[(c["channel"], c["neg_frac"], c["neg_excess_nsig"]) for c in avg["channels"]
                           if c["neg_excess_nsig"] > FLAG_NSIG],
            coincidence_pairs=[(p["a"], p["b"], p["coinc_obs"], round(p["coinc_exp"], 2), round(p["coinc_nsig"], 1))
                               for p in avg["pairs"] if p["coinc_nsig"] > FLAG_NSIG],
            gains_from={g: avg["info"]["gain_src"].count(g) for g in set(avg["info"]["gain_src"])})
    if l1:
        b = l1["blocks"][-1]
        s["level1"] = dict(channels=len(l1["labels"]), readouts=l1["info"]["n_sets"], skips=l1["S"],
                           shared_modes=l1["n_modes"], module_groups=l1["nested"], noisy_modules=l1["noisy_modules"],
                           lines=[(ln["freq"], ln["hz"], ln["modules"]) for ln in l1["lines"]],
                           misaligned=[(r["module"], r["lag"], r["nsig"]) for r in l1["alignment"] if r["flagged"]],
                           median_noise_ratio=float(np.nanmedian(l1["sig"][b] / l1["white"][b])),
                           median_after_best=float(np.nanmedian(l1["sbest"][b] / l1["white"][b])), at_N=b)
    return s


def one_geometry(sets, log, kind):
    """the sets of the image geometry with the most module-readouts (sums of different sizes / binnings / skips
    are not added); the others are listed"""
    by = {}
    for g in sets:
        by.setdefault(g[0]["shape"], []).append(g)
    if len(by) <= 1:
        return sets
    best = max(by, key=lambda sh: sum(len(g) for g in by[sh]))
    for sh, gs in by.items():
        if sh != best:
            log(f"  {kind} images {'x'.join(map(str, sh))}: {len(gs)} set(s) left out (one geometry per run: "
                f"{'x'.join(map(str, best))}; give the others in a run of their own)")
    return by[best]


def run(out, avg_files=(), l1_bases=(), gains=None, cds="standard", log=print):
    """the whole study -> out/; returns summary lines"""
    _paths()
    os.makedirs(out, exist_ok=True)
    gains = dict(gains or {})
    avg_res = l1_res = None
    dead = set()                                       # channels without a CCD (from the averaged images)
    figs, lines = [], []
    if avg_files:
        sets = one_geometry(avg_sets(avg_files), log, "averaged")
        results, prev, est = [], None, {}
        for i, g in enumerate(sets):
            log(f"  averaged set {i + 1}/{len(sets)}: {len(g)} module(s), {g[0]['t']}")
            D = load_avg(g, gains, log)
            dead.update(D["dead"])
            r = avg_sums(D, prev)
            prev = r.pop("_null_state")
            results.append(r)
            for l, gg in zip(D["labels"], D["gain"]):
                if np.isfinite(gg):
                    est.setdefault(l, []).append(float(gg))
        gains.update({l: float(np.median(v)) for l, v in est.items() if l not in gains})   # for level 1
        avg_res = finish_avg(combine_avg(results))
        figs += report_avg(avg_res, out)
    if l1_bases:
        sets = one_geometry(l1_sets(l1_bases), log, "level-1")
        results = []
        for i, g in enumerate(sets):
            log(f"  level-1 set {i + 1}/{len(sets)}: {len(g)} module(s), {g[0]['t']}")
            results.append(l1_sums(g, gains, cds, skip=dead))
        if results:
            l1_res = finish_l1(combine_l1(results))
            figs += report_l1(l1_res, out)
    s = summary(avg_res, l1_res)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=1, default=str)
    try:
        import report_page as RP
        secs = [(os.path.basename(f).replace(".png", "").replace("_", " "), RP.images([f], out)) for f in figs]
        RP.write(out, "Array noise and crosstalk", [
            "Every channel of the array against every other, for modules read at the same time (see "
            "commissioning/array_noise.py for the measures). Numbers: summary.json and the CSV files."], secs)
    except Exception:                                  # the figures and CSVs are written anyway
        pass
    if avg_res:
        a = s["averaged"]
        lines.append(f"array noise (averaged): {a['channels']} channels, {a['readouts']} readouts; "
                     f"{a['shared_modes']} shared mode(s); module groups {a['module_groups']}; "
                     f"{len(a['crosstalk_flagged'])} crosstalk pair(s); {len(a['lines'])} line(s); "
                     f"{len(a['misaligned'])} misaligned module(s); {len(a['coincidence_pairs'])} coincidence pair(s)")
    if l1_res:
        b = s["level1"]
        lines.append(f"array noise (level 1): {b['channels']} channels, {b['skips']} skips; {b['shared_modes']} "
                     f"shared mode(s); groups {b['module_groups']}; noise of {b['at_N']}-skip means "
                     f"{b['median_noise_ratio']:.2f} x white ({b['median_after_best']:.2f} after common-mode subtraction)")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+", help="averaged FITS / level-1 files or folders")
    ap.add_argument("--gains", help="JSON {'<ACM>/EXT<n>': ADU per e-}")
    ap.add_argument("--l1-cds", default="auto", choices=("auto", "standard", "cts"))
    a = ap.parse_args(argv)
    avg, l1 = find_inputs(a.inputs)
    gains = json.load(open(a.gains)) if a.gains else None
    for ln in run(a.out, avg, l1, gains, a.l1_cds):
        print(ln)


if __name__ == "__main__":
    main()
