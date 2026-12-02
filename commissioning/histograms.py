"""Histograms with automatically chosen binning in given ranges (run_CICERO --hist): pixel charge [e-] and cluster
energy [keV] per image and CCD.

    --hist pixels:LO:HI      calibrated pixel charge of the CCD's active area (no prescan / overscan / rows read after
                             the last CCD row / masked columns), LO..HI electrons
    --hist clusters:LO:HI    cluster energies of the image's CCD, LO..HI keV (the g(n)-corrected files when
                             --gain-correction made them)

Binning (written with every histogram):
  'comb'   pixel charge of a CCD whose electron peaks are resolved: edges halfway between whole electrons (the range is
           widened to the half-integers around LO and HI), k bins per electron with k odd (so a bin is centred on every
           whole electron and each peak sits in the middle of it), k in COMB_K chosen by Knuth's rule
  'knuth'  everything else: M equal-width bins over LO..HI, M chosen by Knuth's rule (the maximum of the posterior of
           a piecewise-constant density, Knuth 2006, arXiv:physics/0605197) among the divisors of FINE up to MAX_BINS

Outputs (write_all): hist/<image>_EXT<n>_<kind>_<LO>-<HI>.csv (low edge, high edge, count; '#' header lines with the
method), a PNG of each (shown on the image pages and the module's Clusters & gain tab).
"""
import csv
import math
import os

import numpy as np
from scipy.special import gammaln

KINDS = {"pixels": "e-", "clusters": "keV"}
COMB_K = (1, 3, 5, 9, 15, 45)               # bins per electron tried on resolved CCDs: odd (a bin centred on every
                                            # whole electron, edges still on the half-integers) and all divide 45
FINE = 5040                                  # fine bins for Knuth's rule (highly composite: many divisors)
MAX_BINS = 1000


# ---- the ranges --------------------------------------------------------------------------------------------------
def parse_spec(text):
    """'pixels:-1:5' / 'clusters:5:7' -> dict(kind, lo, hi, unit, tag). Raises ValueError."""
    parts = text.split(":")
    if len(parts) != 3 or parts[0] not in KINDS:
        raise ValueError(f"--hist {text}: expected pixels:LO:HI (electrons) or clusters:LO:HI (keV)")
    lo, hi = float(parts[1]), float(parts[2])
    if not hi > lo:
        raise ValueError(f"--hist {text}: HI must be larger than LO")
    return dict(kind=parts[0], lo=lo, hi=hi, unit=KINDS[parts[0]], tag=f"{parts[0]}_{_num(lo)}-{_num(hi)}")


def _num(v):
    return f"{v:g}".replace("-", "m")


# ---- binning -----------------------------------------------------------------------------------------------------
def knuth_logp(counts):
    """log posterior (up to a constant) of M equal-width bins with these counts (Knuth 2006, eq. 29)"""
    counts = np.asarray(counts, float)
    n, m = counts.sum(), counts.size
    return (n * math.log(m) + gammaln(m / 2.0) - m * gammaln(0.5) - gammaln(n + m / 2.0)
            + float(np.sum(gammaln(counts + 0.5))))


def _pick(fine, groups):
    """the grouping (fine bins per bin) with the largest Knuth posterior; fine counts must divide evenly"""
    best = None
    for g in groups:
        c = fine.reshape(-1, g).sum(1)
        lp = knuth_logp(c)
        if best is None or lp > best[0]:
            best = (lp, g, c)
    return best[1], best[2]


def comb_histogram(x, lo, hi):
    """resolved electron peaks: edges at n - 1/2 + j/k; returns (edges, counts, info)"""
    a = math.floor(lo - 0.5) + 0.5
    b = math.ceil(hi - 0.5) + 0.5
    kmax = max(COMB_K)
    nfine = int(round((b - a) * kmax))
    fine, _ = np.histogram(x, bins=nfine, range=(a, b))
    groups = [kmax // k for k in COMB_K if (b - a) * k <= MAX_BINS]
    g, counts = _pick(fine, groups or [kmax])
    k = kmax // g
    edges = a + np.arange(counts.size + 1) / k
    return edges, counts, dict(method="comb", bins_per_unit=k, width=1.0 / k, range=[a, b],
                               note=f"{k} bin(s) per electron, centred on whole electrons (Knuth)")


def knuth_histogram(x, lo, hi):
    """equal-width bins over lo..hi, the number of bins by Knuth's rule; returns (edges, counts, info)"""
    fine, _ = np.histogram(x, bins=FINE, range=(lo, hi))
    if fine.sum() == 0:
        m = 1
        counts = np.zeros(1, int)
    else:
        groups = [FINE // m for m in range(1, MAX_BINS + 1) if FINE % m == 0]
        g, counts = _pick(fine, groups)
        m = counts.size
    edges = np.linspace(lo, hi, m + 1)
    return edges, counts, dict(method="knuth", bins=m, width=(hi - lo) / m, range=[lo, hi],
                               note=f"{m} equal-width bins (Knuth)")


def histogram(x, spec, resolved=False):
    """dict(edges, counts, n, method, note, width, range) of the values x in the spec's range"""
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    if spec["kind"] == "pixels" and resolved:
        edges, counts, info = comb_histogram(x, spec["lo"], spec["hi"])
    else:
        edges, counts, info = knuth_histogram(x, spec["lo"], spec["hi"])
    return dict(info, edges=[float(e) for e in edges], counts=[int(c) for c in counts], n=int(np.sum(counts)))


# ---- inputs from a run -------------------------------------------------------------------------------------------
def pixel_part(s, geo, specs):
    """{EXTn: [histogram per pixel spec]} from a native summary with its arrays (worker, keep_arrays=True)"""
    import native_pipeline as NP
    out = {}
    for e, c in sorted(s["ccds"].items()):
        img = c.get("e_img")
        if img is None:
            continue
        act, _ = NP.regions(img.shape, geo)
        act[:geo.get("id_row_start", 0), :] = False
        for col in c.get("masked_columns") or []:
            act[:, col] = False
        x = img[act]
        out[e] = [dict(histogram(x, sp, bool(c.get("resolved"))), spec=sp["tag"]) for sp in specs]
    return out


def cluster_part(path, specs):
    """[histogram per cluster spec] of one panaSKImg-format cluster file (branch Energy, keV)"""
    import ROOT
    f = ROOT.TFile.Open(path)
    t = f.Get("clustersRec")
    e = []
    for ev in t:
        e.extend(list(ev.Energy))
    f.Close()
    return [dict(histogram(e, sp), spec=sp["tag"]) for sp in specs]


# ---- outputs -----------------------------------------------------------------------------------------------------
def write_all(out_dir, items, specs):
    """items: [dict(image, ext, histogram fields, spec)] -> CSV + PNG per item; returns summary lines"""
    os.makedirs(out_dir, exist_ok=True)
    by_tag = {sp["tag"]: sp for sp in specs}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for it in items:
        sp = by_tag[it["spec"]]
        name = f"{it['image']}_{it['ext']}_{sp['tag']}"
        it["file"] = name
        with open(os.path.join(out_dir, name + ".csv"), "w", newline="") as fh:
            fh.write(f"# {it['image']} {it['ext']}: {sp['kind']} {sp['lo']:g} to {sp['hi']:g} {sp['unit']}\n")
            fh.write(f"# binning: {it['method']} ({it['note']}); bin width {it['width']:.6g} {sp['unit']}; "
                     f"range {it['range'][0]:g} to {it['range'][1]:g}; {it['n']} entries\n")
            w = csv.writer(fh)
            w.writerow([f"low_{sp['unit']}", f"high_{sp['unit']}", "count"])
            for a, b, c in zip(it["edges"][:-1], it["edges"][1:], it["counts"]):
                w.writerow([f"{a:.6g}", f"{b:.6g}", c])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.stairs(it["counts"], it["edges"], color="#2a6fb0")
        if any(it["counts"]):
            ax.set_yscale("log")
        ax.set_xlabel(f"{'pixel charge' if sp['kind'] == 'pixels' else 'cluster energy'} [{sp['unit']}]")
        ax.set_ylabel("count per bin")
        ax.set_title(f"{it['image']} {it['ext']}\n{it['n']} entries; {it['note']}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name + ".png"), dpi=110)
        plt.close(fig)
    lines = [f"histograms (--hist): {len(items)} in {out_dir} (one CSV and PNG each):"]
    for sp in specs:
        sel = [it for it in items if it["spec"] == sp["tag"]]
        meth = sorted({it["method"] for it in sel})
        lines.append(f"  {sp['kind']} {sp['lo']:g} to {sp['hi']:g} {sp['unit']}: {len(sel)} histogram(s), binning "
                     f"{', '.join(meth) or '-'}")
    return lines

