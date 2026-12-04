"""Plots of the level-0 traces and PSD traces, as the basic-test script draws them (adc_plotter_compare_RURD.py):

  trace_plots/<file>.png   trace: the samples of the first 2.5 ms with the pedestal (RD) and signal (RU) windows
                           coloured, and one pixel's skip cycles below
                           PSD trace: 2x2 - the samples (sigma and sigma_CDS in the title), the full-resolution
                           spectrum, the averaged spectrum (log and linear)

Binary (.RJ45ADCDATA<ch>) and .csv traces alike (raw_data.load_trace). Made once per file (png(...) skips files
already plotted).
"""
import os

import numpy as np

FS = 15e6


def png_path(root, path):
    return os.path.join(root, "trace_plots", os.path.basename(path).replace(".", "_") + ".png")


def png(root, path, redo=False):
    """the plot of one trace file (made if missing); None when the file cannot be read"""
    out = png_path(root, path)
    if os.path.isfile(out) and not redo:
        return out
    if not os.path.isfile(path):
        return None
    import raw_data as RD
    t = RD.load_trace(path)
    if not len(t.values):
        return None
    os.makedirs(os.path.dirname(out), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": False, "font.size": 10})
    name = os.path.basename(path)
    if name.startswith("psd_"):
        fig = _psd(t, plt, name)
    else:
        fig = _trace(t, plt, name)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


def _trace(t, plt, name):
    v = t.values.astype(float)
    us = np.arange(len(v)) / (FS / 1e6)
    n = min(len(v), int(2500 * FS / 1e6))
    fig, ax = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw=dict(height_ratios=[3, 2]))
    a = ax[0]
    a.scatter(us[:n], v[:n], s=2, color="dimgrey", label="trace")
    a.scatter(us[:n][t.rd[:n]], v[:n][t.rd[:n]], s=2, color="peru", label="pedestal (RD)")
    a.scatter(us[:n][t.ru[:n]], v[:n][t.ru[:n]], s=2, color="forestgreen", label="signal (RU)")
    a.set(xlabel="time [µs]", ylabel="ADC value [ADU]", title="first 2.5 ms")
    a.legend(fontsize=9, markerscale=4)
    seg = t.pixel_segments()                           # one pixel's skips, zoomed in
    st, en = t.window_slices()
    if len(seg) > 2 and len(st):
        i0, i1 = seg[len(seg) // 2]
        rec = np.flatnonzero(~t.l1_is_signal)
        k = np.searchsorted(rec, i0)
        s0 = st[min(k, len(st) - 1)]
        s1 = min(len(v), s0 + int(np.median(np.diff(st))) * max((i1 - i0) // 2, 1) + 300)
        b = ax[1]
        x = us[s0:s1]
        b.plot(x, v[s0:s1], lw=0.6, color="dimgrey")
        b.scatter(x[t.rd[s0:s1]], v[s0:s1][t.rd[s0:s1]], s=3, color="peru")
        b.scatter(x[t.ru[s0:s1]], v[s0:s1][t.ru[s0:s1]], s=3, color="forestgreen")
        b.set(xlabel="time [µs]", ylabel="ADC value [ADU]", title="one pixel (all its skips)")
    else:
        ax[1].axis("off")
    probs = t.quality_problems()
    fig.suptitle(name + ("" if not probs else "\nquality: " + "; ".join(probs)), fontsize=10)
    fig.tight_layout()
    return fig


def _logbin(f, a, n=3000):
    if len(f) <= n:
        return f, a
    e = np.unique(np.geomspace(max(f[1], 1e-9), f[-1], n))
    i = np.digitize(f, e)
    m = np.bincount(i, a, len(e) + 1) / np.maximum(np.bincount(i, None, len(e) + 1), 1)
    c = np.bincount(i, f, len(e) + 1) / np.maximum(np.bincount(i, None, len(e) + 1), 1)
    k = np.bincount(i, None, len(e) + 1) > 0
    return c[k], m[k]


def _psd(t, plt, name, nw=150):
    from scipy import signal
    v = t.values.astype(float)
    x = v - v.mean()
    n = len(x)
    fp = np.fft.rfftfreq(n, 1 / FS)
    ap = np.sqrt(2 * np.abs(np.fft.rfft(x)) ** 2 / (FS * n))
    fp, ap = _logbin(fp[1:], ap[1:])
    fw, pw = signal.welch(x, FS, nperseg=min(n, 5000))
    aw = np.sqrt(pw)
    m = n // nw
    means = x[:m * nw].reshape(m, nw).mean(axis=1)
    cds = means[1::2][:len(means[0::2])] - means[0::2][:len(means[1::2])]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    k = min(n, 200000)
    ax[0, 0].plot(v[:k], ".", ms=1, color="tab:blue")
    ax[0, 0].set(xlabel="N sample", ylabel="sample value [ADU]")
    ax[0, 0].set_title(f"σ = {np.std(x):.2f} ADU;  σ_CDS = {np.std(cds):.3f} ADU ({nw}-sample windows)", loc="left",
                       fontsize=10)
    ax[0, 1].loglog(fp, ap, lw=0.7, color="tab:blue")
    ax[0, 1].set(xlabel="frequency [Hz]", ylabel="ADU/√Hz", title="full resolution")
    ax[1, 0].loglog(fw[1:], aw[1:], lw=0.9, color="tab:blue")
    ax[1, 0].set(xlabel="frequency [Hz]", ylabel="ADU/√Hz", title="averaged (5000-sample segments)")
    ax[1, 1].plot(fw[1:], aw[1:], lw=0.9, color="tab:blue")
    ax[1, 1].set(xlabel="frequency [Hz]", ylabel="ADU/√Hz", title="averaged, linear")
    for a in ax.ravel()[1:]:
        a.grid(True, which="both", alpha=0.3)
    fig.suptitle(name, fontsize=10)
    fig.tight_layout()
    return fig
