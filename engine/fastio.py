"""Fast reading of .fits.bz2 images.

astropy reads a .fits.bz2 file lazily through bz2.BZ2File; every backwards seek (one per extension) restarts the
decompression from the beginning of the file, so a 4-extension image is decompressed ~8 times per fits.open
(a 1600x6300 image: ~60 s instead of ~7 s). install() makes fits.open (and getdata / getheader) decompress a .bz2
file once, keep the bytes of the last few files in memory (per process), and hand astropy an in-memory FITS file.
The data read are identical; only the time changes. CICERO_FASTIO=0 switches it off.
"""
import bz2
import io
import os
from collections import OrderedDict

_CACHE = OrderedDict()            # (path, mtime, size) -> decompressed bytes
_CACHE_MAX_BYTES = int(float(os.environ.get("CICERO_FASTIO_CACHE_MB", "400")) * 1e6)
_installed = False
stats = dict(opens=0, decompress=0, hits=0)


def _key(path):
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def bz2_bytes(path):
    """the decompressed bytes of a .bz2 file (cached per process)"""
    k = _key(path)
    if k in _CACHE:
        _CACHE.move_to_end(k)
        stats["hits"] += 1
        return _CACHE[k]
    with open(path, "rb") as fh:
        raw = bz2.decompress(fh.read())
    stats["decompress"] += 1
    _CACHE[k] = raw
    while len(_CACHE) > 1 and sum(len(v) for v in _CACHE.values()) > _CACHE_MAX_BYTES:
        _CACHE.popitem(last=False)
    return raw


def _is_bz2_path(name):
    return isinstance(name, (str, os.PathLike)) and os.fspath(name).endswith(".bz2") and os.path.isfile(name)


def install():
    """patch astropy so .bz2 FITS files are decompressed once (idempotent)"""
    global _installed
    if _installed or os.environ.get("CICERO_FASTIO", "1") == "0":
        return
    from astropy.io import fits
    from astropy.io.fits import convenience
    from astropy.io.fits.hdu import hdulist

    orig = hdulist.fitsopen

    def fitsopen(name=None, mode="readonly", *args, **kw):
        if mode in ("readonly", "denywrite") and _is_bz2_path(name):
            stats["opens"] += 1
            kw.pop("memmap", None)
            return orig(io.BytesIO(bz2_bytes(name)), mode, *args, **kw)
        return orig(name, mode, *args, **kw)

    fitsopen.__doc__ = orig.__doc__
    hdulist.fitsopen = fitsopen
    convenience.fitsopen = fitsopen
    fits.open = fitsopen
    _installed = True


def read_headers(path, n=2):
    """The first n FITS headers of a file (.bz2 or plain) without reading the data: a .bz2 file is decompressed only
    up to the n-th header (a few blocks for a primary header without data), not the whole image. From the cache if
    the file is there."""
    from astropy.io.fits import Header
    k = None
    try:
        k = _key(path)
    except OSError:
        pass
    src = io.BytesIO(_CACHE[k]) if k in _CACHE else (bz2.open(path, "rb") if os.fspath(path).endswith(".bz2")
                                                    else open(path, "rb"))
    out = []
    with src as fh:
        for i in range(n):
            blocks = []
            while True:
                b = fh.read(2880)
                if len(b) < 2880:
                    raise EOFError(f"{path}: header {i} incomplete")
                blocks.append(b)
                if any(b[j:j + 80].rstrip() == b"END" for j in range(0, 2880, 80)):
                    break
            h = Header.fromstring(b"".join(blocks).decode("ascii", "replace"))
            out.append(h)
            if i + 1 < n:
                naxis = int(h.get("NAXIS", 0) or 0)
                size = 0
                if naxis:
                    size = 1
                    for a in range(1, naxis + 1):
                        size *= int(h[f"NAXIS{a}"])
                    size = abs(int(h["BITPIX"])) // 8 * int(h.get("GCOUNT", 1)) * (int(h.get("PCOUNT", 0)) + size)
                left = -(-size // 2880) * 2880
                while left > 0:                                  # skip the data (forward reads only)
                    got = len(fh.read(min(left, 1 << 22)))
                    if not got:
                        raise EOFError(f"{path}: data of HDU {i} incomplete")
                    left -= got
    return out


class hold:
    """with hold(paths, jobs): decompress the .bz2 files among paths in parallel (threads: bz2 releases the GIL) and
    keep them all in the cache for the block, up to budget_mb of decompressed bytes (the rest are read when opened,
    as usual). The cache limit is restored, and the cache trimmed to it, on exit."""
    def __init__(self, paths, jobs=1, budget_mb=None):
        self.paths = [p for p in dict.fromkeys(paths) if _is_bz2_path(p)]
        self.jobs = max(1, int(jobs))
        self.budget = int(float(budget_mb if budget_mb is not None else os.environ.get("CICERO_FASTIO_HOLD_MB", "4000")) * 1e6)

    def __enter__(self):
        global _CACHE_MAX_BYTES
        self.saved = _CACHE_MAX_BYTES
        if not _installed or not self.paths:
            return self
        _CACHE_MAX_BYTES = max(self.saved, self.budget)
        take, est = [], 0
        for p in self.paths:                         # decompressed size from the headers (2-D CCD images)
            try:
                hs = read_headers(p, 2)
                one = abs(int(hs[1]["BITPIX"])) // 8 * int(hs[1]["NAXIS1"]) * int(hs[1]["NAXIS2"])
                est += one * 5                       # ~4 CCD extensions + headers, rounded up
            except Exception:
                est += os.path.getsize(p) * 10
            if est > self.budget:
                break
            take.append(p)
        todo = [p for p in take if _key(p) not in _CACHE]
        if todo:
            import concurrent.futures as cf
            with cf.ThreadPoolExecutor(min(self.jobs, len(todo))) as ex:
                raws = list(ex.map(lambda p: (p, bz2.decompress(open(p, "rb").read())), todo))
            for p, raw in raws:                      # inserted here (one thread): the cache is not thread safe
                _CACHE[_key(p)] = raw
                stats["decompress"] += 1
        return self

    def __exit__(self, *exc):
        global _CACHE_MAX_BYTES
        _CACHE_MAX_BYTES = self.saved
        while len(_CACHE) > 1 and sum(len(v) for v in _CACHE.values()) > _CACHE_MAX_BYTES:
            _CACHE.popitem(last=False)


def release(paths):
    """drop these files from the cache (their data are in memory elsewhere already)"""
    for p in paths:
        try:
            _CACHE.pop(_key(p), None)
        except OSError:
            pass
