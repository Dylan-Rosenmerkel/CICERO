"""The picture of each CCD for the image pages' ds9-like viewer (image/<stem>.html), made by the worker while the
calibrated image is in memory.

Per CCD: the calibrated image in electrons (every column and row: prescan, active area, overscan), averaged down by
an integer factor when it has more than MAX_PIX pixels, stored as an 8-bit grey PNG (image/data/<stem>_EXTn.png) on an
asinh scale from LO to HI electrons; the page turns a pixel's code back into electrons with the 256-entry table
'lut' (approximate: one code spans a fraction of an electron near 0 and more at high charge). Also kept: the active
area (rows / columns) to outline it.
"""
import math
import os
import struct
import zlib

import numpy as np

MAX_PIX = 3_000_000
SOFT = 0.5          # e-: the asinh scale is linear below about this charge


def png_gray8(path, a):
    """write a 2-D uint8 array as a greyscale PNG (no dependencies)"""
    h, w = a.shape
    raw = b"".join(b"\x00" + a[r].tobytes() for r in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def worker_part(s, geo, stem, out_dir):
    """{EXTn: dict(file, w, h, bin, lo, hi, lut, active=[r0, r1, c0, c1])} (files relative to the run folder)"""
    import native_pipeline as NP
    d = os.path.join(out_dir, "image", "data")
    os.makedirs(d, exist_ok=True)
    out = {}
    for e, c in sorted(s["ccds"].items()):
        img = c.get("e_img")
        if img is None:
            continue
        x = np.nan_to_num(np.asarray(img, float))
        k = int(math.ceil(math.sqrt(x.size / MAX_PIX))) if x.size > MAX_PIX else 1
        if k > 1:
            H, W = x.shape[0] // k * k, x.shape[1] // k * k
            x = x[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
        lo = -1.0
        hi = float(max(np.percentile(x, 99.995), 10.0))
        span = math.asinh((hi - lo) / SOFT)
        code = np.clip(np.round(255 * np.arcsinh(np.clip(x - lo, 0, None) / SOFT) / span), 0, 255).astype(np.uint8)
        name = f"{stem}_{e}.png"
        png_gray8(os.path.join(d, name), code)
        lut = [round(lo + SOFT * math.sinh(i / 255 * span), 3) for i in range(256)]
        act, _ = NP.regions(img.shape, geo)
        rows, cols = np.flatnonzero(act.any(1)), np.flatnonzero(act.any(0))
        out[e] = dict(file=f"image/data/{name}", w=int(code.shape[1]), h=int(code.shape[0]), bin=k, lo=lo, hi=hi, lut=lut,
                      active=[int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1] if len(rows) and len(cols) else None)
    return out
