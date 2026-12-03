"""Simulated synchronous readouts of a CCD array, to test the array noise study (array_noise.py) before real data
from many modules exist:  python sim_array.py OUT_DIR [--modules 26] [--readouts 3] [--no-l1] [--seed 1]

Every module (one ACM, 4 CCDs, extensions / channels 0..3) is read with the same clock: pixel k of every channel is
read at the same moment (one module can be given a lag to test the alignment check). Written per readout:
  averaged images  avg_img_<R>x<C>x<N>_1x1_L2_<ACM>_<date>_<time>_<n>.fits (header as the DAQ's: PRESCAN, PHYSCOL,
                   NCOLPRE, NDCM, DATEINI, ...; pixel = mean over the skips of pedestal - signal, ADU, charge positive)
  level-1 images   img_<R>x<C>x<S>_1x1_L1_<ACM>_<date>_<time>_<n>.RJ45ADCDATA<ch> + .meta (decode_l1 layout: the
                   pedestal and signal window sums of every skip), smaller (every skip is kept)
  truth.json       every effect put in (below), for checking what the study finds
Injected (module = position 0.. in the array, channel = 4 x module + CCD):
  white noise      per channel, sigma in e- (avg images) / per skip (level 1)
  global mode      one slow common series (AR(1)) on every channel with its own coupling; one module immune
  ACM modes        one series per module (all its 4 CCDs); two noisy ACMs have a large one
  power line       a sine on a group of modules (shared supply)
  crate            per-row baseline offsets shared by a block of modules (baseline correlation; the per-row
                   pedestal subtraction removes them from the pixels); in level 1 also a fast common white noise
  lag              one module read 1 pixel (avg) / LAG_SKIPS skips (level 1) after the others
  crosstalk        victim += coefficient x source charge at the same pixel (within modules, one between modules)
  bursts           pixel times at which the CCDs of two modules get 1 e- together (coincident few-electron events)
  negative glitch  one channel whose pixels sometimes get -1 e- (a non-Gaussian negative tail of its own)
Charge: dark charge (Poisson) and straight tracks / blobs (the crosstalk sources); none in prescan / overscan.
The layout is made for the real array (26 modules); below ~12 modules the groups overlap so much (the line covers
most modules) that there is no array-wide level left to tell them from.
Check what array_noise.py found against truth.json:  python sim_array.py OUT_DIR --check RESULTS_DIR
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "raw_levels"))

CCD_NAMES = ("CCD_D", "CCD_C", "CCD_A", "CCD_B")
PRESCAN = 8
SKIP_S = 40e-6                # time of one skip [s] (sets the pixel time in DATEINI / DATEEND)
LAG_SKIPS = 3


def scenario(n_mod):
    """the injected effects (module positions scaled to the array size)"""
    m = lambda f: min(n_mod - 1, int(round(f * (n_mod - 1))))
    return dict(
        immune_module=n_mod - 1,
        noisy_acms=sorted({m(0.25), m(0.55)}),
        line_modules=sorted({m(0.33), m(0.33) + 1, m(0.33) + 2, m(0.33) + 3} & set(range(n_mod))),
        line_freq_per_pixel=0.11, line_freq_per_skip=0.05,
        crate_modules=list(range(0, max(2, n_mod // 2))),
        lag_module=m(0.2),
        burst_modules=sorted({m(0.86), m(0.86) + 1} & set(range(n_mod))),
        glitch_channel=4 * m(0.08) + 3,
        crosstalk=[[4 * m(0.12) + 0, 4 * m(0.12) + 1, 5e-4], [4 * m(0.12) + 1, 4 * m(0.12) + 0, 5e-4],
                   [4 * m(0.2) + 2, 4 * m(0.2) + 3, -1e-3], [4 * m(0.48) + 0, 4 * m(0.48) + 2, -2e-4],
                   [4 * m(0.8) + 1, 4 * min(m(0.8) + 1, n_mod - 1) + 1, 3e-4]])


def ar1(rng, n, tau, amp):
    """AR(1) series of length n, correlation time tau samples, rms amp"""
    a = np.exp(-1.0 / tau)
    e = rng.normal(0, amp * np.sqrt(1 - a * a), n)
    e[0] = rng.normal(0, amp)
    from scipy.signal import lfilter
    return lfilter([1.0], [1.0, -a], e)


def shifted(x, lag):
    """x read lag samples later (x[t - lag]; the first samples repeat)"""
    if lag <= 0:
        return x
    return np.concatenate([np.repeat(x[:1], lag), x[:-lag]])


def tracks(rng, rows, cols, n_tracks, n_blobs):
    """charge [e-] of straight tracks and round blobs in a (rows, cols) active area"""
    q = np.zeros((rows, cols))
    for _ in range(n_tracks):
        r0, c0 = rng.uniform(0, rows), rng.uniform(0, cols)
        ang, ln = rng.uniform(0, np.pi), rng.uniform(5, 60)
        dedx = rng.lognormal(np.log(80), 0.8)
        n = int(ln * 2)
        rr = (r0 + np.cos(ang) * np.linspace(0, ln, n)).astype(int)
        cc = (c0 + np.sin(ang) * np.linspace(0, ln, n)).astype(int)
        ok = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        np.add.at(q, (rr[ok], cc[ok]), dedx / 2 * rng.exponential(1, ok.sum()))
    for _ in range(n_blobs):
        r0, c0, s = rng.uniform(0, rows), rng.uniform(0, cols), rng.uniform(0.6, 1.5)
        y, x = np.mgrid[0:rows, 0:cols]
        q += rng.uniform(5e3, 3e4) * np.exp(-((y - r0) ** 2 + (x - c0) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)
    return np.round(q)


def channel_params(rng, n_mod, sc):
    """per-channel constants"""
    k = 4 * n_mod
    p = dict(gain=rng.uniform(1.15, 1.45, k),                  # ADU / e-, as the DAQ's images
             coupling=rng.uniform(0.5, 1.5, k), pedestal=rng.uniform(-50, 50, k), sigma_e=rng.uniform(0.12, 0.22, k))
    p["coupling"][4 * sc["immune_module"]:4 * sc["immune_module"] + 4] = 0.0
    p["acm_amp"] = np.array([0.10 if mm in sc["noisy_acms"] else 0.02 for mm in range(n_mod)])
    return p


def header(acm, rows, ncol, nskip, active, t0, n):
    """the DAQ's header keywords for one module's image"""
    t1 = t0 + datetime.timedelta(seconds=rows * ncol * nskip * SKIP_S + 1.0)
    h = dict(ACMID=acm, ACQCOUNT=n, PRESCAN=PRESCAN, PHYSROW=rows, PHYSCOL=active, NDCM=nskip, NROW=rows, NCOL=ncol,
             NPBIN=1, NSBIN=1, NDCMPRE=0, NROWPRE=0, NROWPOST=0, NCOLPRE=0, NCOLPOST=0, EXPOSURE=1,
             DATEINI=t0.isoformat(), DATEEND=t1.isoformat(), SIMULATE="sim_array.py")
    h.update({f"CH{i}": c for i, c in enumerate(CCD_NAMES)})
    return h


def name_time(t):
    return t.strftime("%Y%m%d_%H%M%S")


def simulate_avg(out, rng, n_mod, readout, t0, p, sc, rows, active, overscan, nskip):
    """one averaged-image readout of every module -> FITS files; returns the injected per-readout truth"""
    from astropy.io import fits
    ncol = PRESCAN + active + overscan
    npx = rows * ncol
    a0, a1 = PRESCAN, PRESCAN + active
    glob_cm = ar1(rng, npx + 2, 20, 0.05)
    t = np.arange(npx + 2)
    line = 0.08 * np.sin(2 * np.pi * sc["line_freq_per_pixel"] * t + rng.uniform(0, 2 * np.pi))
    crate_rows = rng.normal(0, 0.06, rows)
    crate_fast = rng.normal(0, 0.04, npx + 2)
    bursts = rng.choice(rows * active, 150, replace=False)
    q = {}
    for i in range(4 * n_mod):
        c = np.zeros((rows, ncol))
        c[:, a0:a1] = rng.poisson(0.005, (rows, active)) + tracks(rng, rows, active, 40, 3)
        q[i] = c
    xq = {i: np.zeros((rows, ncol)) for i in q}
    for s, v, coef in sc["crosstalk"]:
        xq[v] += coef * q[s]
    for mm in range(n_mod):
        lag = 1 if mm == sc["lag_module"] else 0
        acm = 101 + mm
        acm_cm = ar1(rng, npx + 2, 5, p["acm_amp"][mm])
        hdus = []
        for k in range(4):
            i = 4 * mm + k
            noise = (rng.normal(0, p["sigma_e"][i], npx) + p["coupling"][i] * shifted(glob_cm, lag)[:npx]
                     + shifted(acm_cm, lag)[:npx] + (shifted(line, lag)[:npx] if mm in sc["line_modules"] else 0)
                     + (shifted(crate_fast, lag)[:npx] if mm in sc["crate_modules"] else 0))
            e = q[i] + xq[i] + noise.reshape(rows, ncol)
            if mm in sc["burst_modules"]:
                b = bursts[rng.uniform(size=len(bursts)) < 0.5]
                e[b // active, a0 + b % active] += 1
            if i == sc["glitch_channel"]:
                g = rng.uniform(size=(rows, active)) < 0.005
                e[:, a0:a1][g] -= 1
            base = p["pedestal"][i] + p["gain"][i] * (rng.normal(0, 0.02, rows)
                                                       + (crate_rows if mm in sc["crate_modules"] else 0))
            img = base[:, None] + p["gain"][i] * e
            hdus.append(fits.ImageHDU(img.astype(np.float32), name=str(k)))
        tm = t0 + datetime.timedelta(seconds=float(rng.integers(0, 3)))       # the modules start within 2 s
        h = fits.Header()
        for kk, vv in header(acm, rows, ncol, nskip, active, tm, readout).items():
            h[kk] = vv
        name = f"avg_img_{rows}x{ncol}x{nskip}_1x1_L2_{acm}_{name_time(tm)}_{readout}.fits"
        fits.HDUList([fits.PrimaryHDU(header=h)] + hdus).writeto(os.path.join(out, name), overwrite=True)
    return dict(n_bursts=len(bursts))


def write_l1_fast(path, values, ncol, n=150, baseline=1.0e5):
    """decode_l1 layout from per-skip values (pixels x skips, ADU), whole rows at a time"""
    import decode_l1 as L1
    npx, nskip = values.shape
    rec = 4 * nskip + 2 + L1.TRAILER
    px = np.zeros((npx, rec), np.int64)
    ped = np.full((npx, nskip), int(baseline * n), np.int64)
    sig = ped - np.round(values * n).astype(np.int64)
    px[:, 0:4 * nskip:4] = 0x50000000 | n
    px[:, 1:4 * nskip:4] = ped & 0x7FFFFFFF
    px[:, 2:4 * nskip:4] = 0x58000000 | n
    px[:, 3:4 * nskip:4] = sig & 0x7FFFFFFF
    px[:, 4 * nskip] = 0x50000000 | n
    px[:, 4 * nskip + 1] = int(baseline * n) & 0x7FFFFFFF
    tot = (sig - ped).sum(axis=1)
    px[:, 4 * nskip + 2] = 0x70000000 | (n * nskip & 0xFFFFF)
    px[:, 4 * nskip + 3] = (tot >> 31) & 0x7FFFFFFF
    px[:, 4 * nskip + 4] = tot & 0x7FFFFFFF
    px[:, -1] = L1.EPIX
    rows = px.reshape(npx // ncol, ncol * rec)
    words = np.concatenate([np.array([L1.START, 0xC2555359, 0xE0B503E8], np.int64),
                            np.hstack([np.full((len(rows), 1), L1.LINE, np.int64), rows]).ravel()])
    words.astype(np.uint64).astype(">u4").tofile(path)


def simulate_l1(out, rng, n_mod, readout, t0, p, sc, rows, active, overscan, nskip):
    """one level-1 readout of every module -> RJ45ADCDATA<ch> + .meta files"""
    ncol = PRESCAN + active + overscan
    npx = rows * ncol
    ns = npx * nskip
    a0, a1 = PRESCAN, PRESCAN + active
    glob_cm = ar1(rng, ns + LAG_SKIPS, 30, 0.5)
    t = np.arange(ns + LAG_SKIPS)
    line = 0.8 * np.sin(2 * np.pi * sc["line_freq_per_skip"] * t + rng.uniform(0, 2 * np.pi))
    fast = rng.normal(0, 0.6, ns + LAG_SKIPS)
    for mm in range(n_mod):
        lag = LAG_SKIPS if mm == sc["lag_module"] else 0
        acm = 101 + mm
        acm_cm = ar1(rng, ns + LAG_SKIPS, 20, 10 * p["acm_amp"][mm])
        tm = t0 + datetime.timedelta(seconds=float(rng.integers(0, 3)))
        base = f"img_{rows}x{ncol}x{nskip}_1x1_L1_{acm}_{name_time(tm)}_{readout}"
        for k in range(4):
            i = 4 * mm + k
            sig1 = p["sigma_e"][i] * np.sqrt(nskip)
            noise = (rng.normal(0, sig1, ns) + p["coupling"][i] * shifted(glob_cm, lag)[:ns]
                     + shifted(acm_cm, lag)[:ns] + (shifted(line, lag)[:ns] if mm in sc["line_modules"] else 0)
                     + (shifted(fast, lag)[:ns] if mm in sc["crate_modules"] else 0))
            q = np.zeros((rows, ncol))
            q[:, a0:a1] = rng.poisson(0.005, (rows, active))
            v = p["gain"][i] * (q.reshape(-1, 1) + noise.reshape(npx, nskip))
            write_l1_fast(os.path.join(out, f"{base}.RJ45ADCDATA{k}"), v, ncol)
        meta = header(acm, rows, ncol, nskip, active, tm, readout)
        meta.update(binname=base, ch0=CCD_NAMES[0], ch1=CCD_NAMES[1], ch2=CCD_NAMES[2], ch3=CCD_NAMES[3])
        with open(os.path.join(out, base + ".meta"), "w") as fh:
            json.dump(meta, fh, indent=1)


def simulate(out, n_mod=26, n_readouts=3, l1=True, seed=1, rows=200, active=500, overscan=52, nskip=500,
             l1_rows=12, l1_active=72, l1_overscan=20, l1_skips=128):
    """write the simulated data set into out/ (avg/ and l1/) and out/truth.json; returns the truth"""
    rng = np.random.default_rng(seed)
    sc = scenario(n_mod)
    p = channel_params(rng, n_mod, sc)
    os.makedirs(os.path.join(out, "avg"), exist_ok=True)
    t0 = datetime.datetime(2026, 12, 1, 12, 0, 0)
    for r in range(n_readouts):
        tr = t0 + datetime.timedelta(hours=r)
        simulate_avg(os.path.join(out, "avg"), rng, n_mod, r, tr, p, sc, rows, active, overscan, nskip)
        print(f"  averaged readout {r + 1}/{n_readouts}", flush=True)
    if l1:
        os.makedirs(os.path.join(out, "l1"), exist_ok=True)
        for r in range(n_readouts):
            tr = t0 + datetime.timedelta(hours=r, minutes=30)
            simulate_l1(os.path.join(out, "l1"), rng, n_mod, r, tr, p, sc, l1_rows, l1_active, l1_overscan, l1_skips)
            print(f"  level-1 readout {r + 1}/{n_readouts}", flush=True)
    truth = dict(sc, n_modules=n_mod, acm_ids=[101 + mm for mm in range(n_mod)], ccd_names=list(CCD_NAMES),
                 gain=p["gain"].round(3).tolist(), sigma_e=p["sigma_e"].round(4).tolist(),
                 coupling=p["coupling"].round(3).tolist(), acm_amp=p["acm_amp"].tolist(),
                 global_amp_e=0.05, line_amp_e=0.08, crate_row_amp_e=0.06, own_row_amp_e=0.02,
                 l1=dict(global_amp_e=0.5, acm_amp_scale=10, line_amp_e=0.8, fast_amp_e=0.6, lag_skips=LAG_SKIPS,
                         sigma1_e=(p["sigma_e"] * np.sqrt(l1_skips)).round(3).tolist()),
                 geometry=dict(rows=rows, active=active, overscan=overscan, nskip=nskip, l1_rows=l1_rows,
                               l1_active=l1_active, l1_overscan=l1_overscan, l1_skips=l1_skips),
                 seed=seed, n_readouts=n_readouts)
    with open(os.path.join(out, "truth.json"), "w") as fh:
        json.dump(truth, fh, indent=1)
    return truth


def check(sim_dir, res_dir):
    """what array_noise.py found (res_dir) against what was put in (sim_dir/truth.json): [(item, ok, detail)]"""
    import csv
    t = json.load(open(os.path.join(sim_dir, "truth.json")))
    s = json.load(open(os.path.join(res_dir, "summary.json")))
    acm = lambda m: str(101 + m)
    lab = lambda i: f"{acm(i // 4)}/EXT{i % 4 + 1}"
    out = []
    a, l1 = s.get("averaged", {}), s.get("level1", {})
    ch = list(csv.DictReader(open(os.path.join(res_dir, "avg_channels.csv"))))
    err = [abs(float(c["gain"]) / t["gain"][i] - 1) for i, c in enumerate(ch)]
    out.append(("gains within 5 %", max(err) < 0.05, f"median {np.median(err):.3f}, max {max(err):.3f}"))
    want = {(lab(sv), lab(v)): c for sv, v, c in t["crosstalk"]}
    got = {(r[0], r[1]): r[2] for r in a["crosstalk_flagged"]}
    coef_ok = all(k in got and abs(got[k] / c - 1) < 0.25 for k, c in want.items())
    out.append(("crosstalk: exactly the injected pairs", set(got) == set(want),
                f"injected {sorted(want)}, flagged {sorted(got)}"))
    out.append(("crosstalk coefficients within 25 %", coef_ok,
                ", ".join(f"{k[0]}->{k[1]} {got.get(k, float('nan')):.2e} (in {c:.1e})" for k, c in want.items())))
    lag = acm(t["lag_module"])
    for name, sec, lines_unit, f_true, lag_true in (("averaged", a, "pixel", t["line_freq_per_pixel"], 1),
                                                     ("level 1", l1, "skip", t["line_freq_per_skip"], t["l1"]["lag_skips"])):
        if not sec:
            continue
        mods = " ".join(acm(m) for m in t["line_modules"])
        hit = [ln for ln in sec["lines"] if abs(ln[0] - f_true) < 0.01 and ln[2] == mods]
        out.append((f"{name}: the line at {f_true} cycles/{lines_unit} on modules {mods}, nothing else",
                    bool(hit) and len(sec["lines"]) == 1, f"found {sec['lines']}"))
        out.append((f"{name}: module {lag} read {lag_true} late, no other", [m[:2] for m in sec["misaligned"]] == [[lag, lag_true]],
                    f"found {sec['misaligned']}"))
        crate = [acm(m) for m in t["crate_modules"] if acm(m) != lag]
        groups = [g for _, gs in sec["module_groups"] for g in gs]       # groups that overlap (crate and line on
        out.append((f"{name}: crate (without the lagged module) linked in one group",   # a small array) merge
                    any(set(crate) <= set(g) for g in groups), f"groups {sec['module_groups']}"))
        noisy = sorted(acm(m) for m in t["noisy_acms"])
        out.append((f"{name}: noisy ACMs {noisy} found (the lagged module may come too)",
                    set(noisy) <= set(sec["noisy_modules"]) <= set(noisy) | {lag}, f"found {sec['noisy_modules']}"))
    line_g = sorted(acm(m) for m in t["line_modules"])
    out.append(("averaged: line modules a group inside the crate (higher threshold)",
                line_g in [sorted(g) for _, gs in a["module_groups"] for g in gs], f"{a['module_groups']}"))
    neg = {c[0] for c in a["negative_tail"]}
    victims = {lab(v) for sv, v, c in t["crosstalk"] if c < 0}
    out.append(("negative tail: the glitch channel (+ negative-crosstalk victims only)",
                lab(t["glitch_channel"]) in neg and neg <= {lab(t["glitch_channel"])} | victims, f"found {sorted(neg)}"))
    burst = {acm(m) for m in t["burst_modules"]}
    between = sorted([p for p in a["coincidence_pairs"] if p[0][:3] != p[1][:3]], key=lambda p: -p[4])[:10]
    out.append(("coincidences: the strongest between-module pairs are in the burst modules (within a module, "
                "noisy ACMs make some too)",
                all(p[0][:3] in burst and p[1][:3] in burst for p in between),
                f"top between-module: {[(p[0], p[1], p[4]) for p in between]}"))
    imm = [float(c["common_share"]) for c in ch if c["module"] == acm(t["immune_module"])]
    out.append(("immune module: no common share", max(imm) < 0.05, f"common share {np.round(imm, 3).tolist()}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--modules", type=int, default=26)
    ap.add_argument("--readouts", type=int, default=3)
    ap.add_argument("--no-l1", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check", metavar="RESULTS", help="compare array_noise.py's results in RESULTS with out/truth.json")
    a = ap.parse_args(argv)
    if a.check:
        res = check(a.out, a.check)
        for item, ok, detail in res:
            print(f"{'ok  ' if ok else 'FAIL'} {item}: {detail}")
        print(f"{sum(ok for _, ok, _ in res)} of {len(res)} checks passed")
        return
    simulate(a.out, a.modules, a.readouts, not a.no_l1, a.seed)
    print(f"simulated {a.modules} modules x 4 CCDs, {a.readouts} readouts -> {a.out}/ (truth.json)")


if __name__ == "__main__":
    main()
