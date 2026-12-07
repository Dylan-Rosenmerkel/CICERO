"""Cluster topology tag and lateral spread (2026-12-06). Statistical rules from the charge-weighted second moments of each
cluster; no training. Written by native_pipeline.cluster_table as branches:

  topo_class      0 point-like      long-axis sigma <= POINT_SIGMA px (+ 2.5 x its statistical scatter for N
                                    electrons): a diffusion-limited deposit. Electron and nuclear
                                    recoils (X-rays, low-energy gammas, neutron recoils) look the same here: their charge
                                    starts within ~1 um, so the size gives the depth, not the particle.
                  1 extended        neither point-like nor straight: electron tracks (curly, branched, delta rays),
                                    overlapping deposits
                  2 straight track  long-axis sigma >= TRACK_SIGMA px and transverse sigma <= STRAIGHT_SIGMA px:
                                    minimum-ionising (muon-like) or other straight tracks
                  3 faint line      straight, but < FAINT_E_PER_PX e- per pixel of length: not an ionising track
                                    (hot-column segments, charge-transfer trails); 16 % of Fe-55 clusters < 1 keV
                 -1 undetermined    fewer than MIN_E electrons
  topo_sigma_long / topo_sigma_trans   charge-weighted sigma along / across the long axis [px], pixel-size corrected
  sigma_lat       lateral spread of a point-like cluster [px]: sqrt(N/(N-1) * (var_x + var_y) / 2 - 1/12), N = electrons
                  (unbiased moment estimator for N electrons scattered by a 2D Gaussian and binned on unit pixels); NaN
                  for other classes
  sigma_lat_err   its statistical error, sigma_lat / sqrt(2 (N - 1)) (plus the pixelisation floor)
  depth_um        depth from sigma_lat with a diffusion model sigma^2 = -A ln(1 - b z) [CICERO_DIFFUSION="A,b": A in px^2,
                  b in 1/um]; NaN when no model is given (the model is a property of each CCD and its bias voltage)
Checks (data/miner_hfir/pid, work/topo_test): sigma_lat bias <= 0.05 px for N >= 4 e- on simulated diffusion-limited points;
MINER sims: muons above 110 keVee 96 % straight, everything below ~110 keVee point-like (electron and nuclear recoils
alike); Fe-55 K-alpha on production CCDs point-like (see the report in data/miner_hfir/pid).
"""
import os
import numpy as np

POINT_SIGMA = float(os.environ.get("CICERO_POINT_SIGMA", "1.7"))   # px: largest diffusion sigma plus margin. Fe-55 on
#   the 670 um production CCDs reaches 1.4-1.5 px (back-side X-rays, 2026-12-06); the MINER sims ~1.2 px
TRACK_SIGMA = 4.0       # px: long-axis sigma of a straight track (length ~16 px and more)
STRAIGHT_SIGMA = 0.85   # px: transverse sigma of a straight track (diffusion only)
MIN_E = 3.5             # electrons (4 e- minus read-noise margin)
FAINT_E_PER_PX = 50.0  # e- per pixel of length below which a straight cluster is called a faint line (class 3)
CODES = {"undetermined": -1, "point": 0, "extended": 1, "straight": 2, "faint line": 3}


def _diffusion():
    s = os.environ.get("CICERO_DIFFUSION", "")
    if not s:
        return None
    a, b = (float(v) for v in s.split(","))
    return a, b


def topology(x, y, q, off):
    """x, y: pixel coordinates; q: electrons per pixel (>= 0 used); off: cluster offsets. Returns dict of arrays."""
    n = off.size - 1
    out = {k: np.full(n, np.nan) for k in ("topo_sigma_long", "topo_sigma_trans", "sigma_lat", "sigma_lat_err", "depth_um")}
    out["topo_class"] = np.full(n, -1, np.int64)
    if n == 0:
        return out
    w = np.clip(q, 0, None)
    seg = np.repeat(np.arange(n), np.diff(off))
    W = np.bincount(seg, w, n)
    npx = np.bincount(seg, minlength=n)
    ok = W >= MIN_E                                       # one pixel: point-like, sigma_lat 0 (unresolved, < ~0.3 px)
    Ws = np.where(W > 0, W, 1.0)
    mx, my = np.bincount(seg, w * x, n) / Ws, np.bincount(seg, w * y, n) / Ws
    dx, dy = x - mx[seg], y - my[seg]
    cxx, cyy, cxy = (np.bincount(seg, w * a, n) / Ws for a in (dx * dx, dy * dy, dx * dy))
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 0)
    corr = W / np.maximum(W - 1, 1)                       # N / (N - 1), N = electrons
    sl = np.sqrt(np.maximum(corr * l1 - 1 / 12, 0))
    st = np.sqrt(np.maximum(corr * l2 - 1 / 12, 0))
    # point-like: long-axis sigma compatible with POINT_SIGMA within its statistical scatter (the larger eigenvalue of N
    # electrons' sample covariance fluctuates up by ~ sigma * sqrt(2 / (N - 1)); 2.5 of that is allowed)
    pcut = POINT_SIGMA * (1 + 2.5 / np.sqrt(2 * np.maximum(W - 1, 1)))
    cls = np.where(sl <= pcut, 0, np.where((sl >= TRACK_SIGMA) & (st <= STRAIGHT_SIGMA), 2, 1))
    # a straight line with too little charge per pixel of length for any ionising track (a minimum-ionising particle
    # leaves hundreds of e- per pixel): hot-column segments, charge-transfer trails, other readout artefacts
    cls = np.where((cls == 2) & (W / np.maximum(4 * sl, 1) < FAINT_E_PER_PX), 3, cls)
    out["topo_class"] = np.where(ok, cls, -1).astype(np.int64)
    out["topo_sigma_long"] = np.where(ok, sl, np.nan)
    out["topo_sigma_trans"] = np.where(ok, st, np.nan)
    pt = ok & (cls == 0)
    s2 = corr * tr / 2 - 1 / 12
    sig = np.sqrt(np.maximum(s2, 0))
    out["sigma_lat"] = np.where(pt, sig, np.nan)
    out["sigma_lat_err"] = np.where(pt, np.sqrt(sig ** 2 / (2 * np.maximum(W - 1, 1)) + (0.05) ** 2), np.nan)
    dm = _diffusion()
    if dm is not None:
        A, b = dm
        z = (1 - np.exp(-np.maximum(s2, 0) / A)) / b
        out["depth_um"] = np.where(pt, z, np.nan)
    return out
