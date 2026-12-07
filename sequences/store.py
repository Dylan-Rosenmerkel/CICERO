"""Compact cluster store for decay-sequence searches.

Builds from CICERO / superWADERs / panaSKImg cluster files (panaSKImg_clustersRec_<stem>_ext<N>.root) or from raw data
(run_CICERO is run first). The store is a folder with a few chunk files (chunk_NNNN.npz, one per CHUNK catalogue files),
so data sets of any size are written as a handful of files and read back chunk by chunk.

Per image (CCD extension):  iid, ccd ('<acm>_ext<N>'), stem, rs, re (readout start/end, unix s), npbin
Per cluster:                iid, E [keV], npix, x, y, fsx (fSTD_X), and, for E > pix_emin, its pixels
                            (py, px, pe) in the catalogue's row/column units (rows are row-bins of npbin physical rows).
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

CHUNK = 2000
CAT_RE = re.compile(r"panaSKImg_clustersRec_(?P<stem>.+)_ext(?P<ext>\d+)\.root$")
ACM_RE = re.compile(r"_(?P<acm>\d{2,4})_(?P<date>\d{8})_(?P<time>\d{6})")


def ccd_key(stem, ext):
    m = ACM_RE.search(stem)
    return f"{m.group('acm') if m else stem}_ext{ext}"


def find_catalogues(inp):
    """INPUT: a folder (searched recursively for root/ catalogues), a .txt list of catalogue files, or a glob."""
    if os.path.isdir(inp):
        return sorted(glob.glob(os.path.join(inp, "**", "panaSKImg_clustersRec_*.root"), recursive=True))
    if inp.endswith(".txt"):
        return [l.strip() for l in open(inp) if l.strip().endswith(".root")]
    return sorted(glob.glob(inp))


def _safety_wait():
    s = os.path.expanduser("~/saturn_safety/saturn_safety.py")
    if os.path.exists(s):
        subprocess.run(["/usr/bin/python3", s, "wait-ok", "--level", "WARN"], check=False)


def build(inp, out, npbin=1, nsbin=1, pix_emin=1.0, emin=0.0, safe=True, log=print, binning=None, images=None):
    """Catalogues -> store folder `out`. Returns the number of images and clusters.
    npbin / nsbin: row / column binning of every image, unless binning = {stem: (npbin, nsbin)} (from the FITS headers)."""
    import ROOT
    ROOT.gErrorIgnoreLevel = ROOT.kError
    if images and binning is None:                       # read NPBIN / NSBIN from the image headers
        binning = {}
        for p in images:
            binning.update(header_binning(p))
        log(f"  store: binning from {len(binning)} image headers: "
            f"{sorted({v for v in binning.values()})}")
    files = find_catalogues(inp)
    if not files:
        raise SystemExit(f"no cluster files found in {inp}")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(source=os.path.abspath(inp), npbin=npbin, nsbin=nsbin, pix_emin=pix_emin, emin=emin, n_files=len(files),
                   built=time.strftime("%F %T")), open(os.path.join(out, "store.json"), "w"), indent=1)
    t0 = time.time(); nimg = ncl = 0
    for c0 in range(0, len(files), CHUNK):
        if safe:
            _safety_wait()
        imgs, cols, pix = [], {k: [] for k in ("iid", "E", "npix", "x", "y", "fsx", "poff", "plen")}, ([], [], [])
        npx = 0
        for fn in files[c0:c0+CHUNK]:
            m = CAT_RE.search(os.path.basename(fn))
            if not m:
                continue
            f = ROOT.TFile.Open(fn)
            if not f or f.IsZombie():
                continue
            inf, t = f.Get("info"), f.Get("clustersRec")
            if not inf or inf.GetEntries() == 0:               # no readout information: not usable
                f.Close(); continue
            inf.GetEntry(0)
            has_cl = bool(t) and t.GetEntries() > 0          # an image without clusters is still live time
            if has_cl:
                t.GetEntry(0)
            pc = f.Get("process_config"); thr = None
            if pc and pc.GetEntries():
                pc.GetEntry(0); thr = float(getattr(pc, "ClusterFinder_pixel_threshold_e", np.nan))
            iid = nimg; nimg += 1
            imgs.append(dict(iid=iid, ccd=ccd_key(m.group("stem"), m.group("ext")), stem=m.group("stem"),
                             rs=float(inf.readout_start), re=float(inf.readout_end),
                             npbin=(binning or {}).get(m.group("stem"), (npbin, nsbin))[0],
                             nsbin=(binning or {}).get(m.group("stem"), (npbin, nsbin))[1], thr_e=thr))
            E = np.array(t.Energy, np.float32) if has_cl else np.zeros(0, np.float32); keep = np.where(E > emin)[0]
            for i in keep:
                i = int(i)
                cols["iid"].append(iid); cols["E"].append(E[i]); cols["npix"].append(t.Npix[i])
                cols["x"].append(t.PosX[i]); cols["y"].append(t.PosY[i]); cols["fsx"].append(t.fSTD_X[i])
                if E[i] > pix_emin:
                    py = np.array(list(t.pixels_y[i]), np.int32); px = np.array(list(t.pixels_x[i]), np.int32)
                    pe = np.array(list(t.pixels_E[i]), np.float32)
                    cols["poff"].append(npx); cols["plen"].append(len(py)); npx += len(py)
                    pix[0].append(py); pix[1].append(px); pix[2].append(pe)
                else:
                    cols["poff"].append(-1); cols["plen"].append(0)
            ncl += len(keep)
            f.Close()
        cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)
        np.savez_compressed(os.path.join(out, f"chunk_{c0//CHUNK:04d}.npz"),
                            images=np.array(json.dumps(imgs)),
                            **{k: np.array(v) for k, v in cols.items()},
                            py=cat(pix[0], np.int32), px=cat(pix[1], np.int32), pe=cat(pix[2], np.float32))
        log(f"  store: {min(c0+CHUNK, len(files))}/{len(files)} catalogue files, {nimg} images, {ncl} clusters, "
            f"{time.time()-t0:.0f} s")
    return nimg, ncl


def header_binning(inp):
    """{stem: (NPBIN, NSBIN)} from the FITS headers of the images in INPUT (an image, folder or .txt list)."""
    from astropy.io import fits
    if os.path.isdir(inp):
        files = sorted(glob.glob(os.path.join(inp, "*.fz"))+glob.glob(os.path.join(inp, "*.fits")))
    elif inp.endswith(".txt"):
        files = [l.strip() for l in open(inp) if l.strip()]
    else:
        files = [inp]
    out = {}
    for f in files:
        try:
            h = fits.getheader(f, 0); stem = re.sub(r"\.(fits|fz)$", "", os.path.basename(f))
            out[stem] = (int(h.get("NPBIN", 1) or 1), int(h.get("NSBIN", 1) or 1))
        except Exception:
            pass
    return out


def build_from_raw(inp, out, cicero_args=(), jobs=4, scratch=None, **kw):
    """Raw data (an image, folder or .txt list) -> run_CICERO (output on local scratch) -> store -> scratch removed."""
    import shutil
    import tempfile
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch = scratch or tempfile.mkdtemp(prefix=f"{os.environ.get('USER', 'cicero')}_seq_", dir="/tmp")
    try:
        cmd = [os.path.join(here, "run_CICERO"), inp, "-o", scratch, "-j", str(jobs), "--overwrite",
               "--no-review-helper", *cicero_args]
        print("running:", " ".join(cmd)); r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"run_CICERO failed ({r.returncode})")
        kw.setdefault("binning", header_binning(inp))
        return build(scratch, out, **kw)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def split_by_mode(images, clusters):
    """Each (physical CCD, readout mode) is its own detector for the search: ccd = '<ccd_phys>|<npbin>x<nsbin>'
    (positions, chance-coincidence background, saturation and efficiency are then per readout mode). Idempotent."""
    images = images.copy()
    if "nsbin" not in images:
        images["nsbin"] = 1
    if "ccd_phys" not in images:
        images["ccd_phys"] = images.ccd.str.split("|").str[0]
    images["ccd"] = images.ccd_phys+"|"+images.npbin.astype(int).astype(str)+"x"+images.nsbin.astype(int).astype(str)
    if len(clusters) and "iid" in clusters:
        clusters = clusters.drop(columns=[c for c in ("ccd", "npbin", "nsbin") if c in clusters]).merge(
            images[["iid", "ccd", "npbin", "nsbin"]], on="iid", how="left")
    return images, clusters


class Store:
    """Loaded store: images (DataFrame) and clusters (DataFrame with a 'pix' accessor)."""

    def __init__(self, images, clusters, py, px, pe, meta=None):
        images, clusters = split_by_mode(images, clusters)
        self.images, self.cl, self.py, self.px, self.pe, self.meta = images, clusters, py, px, pe, meta or {}

    @classmethod
    def load(cls, path, emin=0.0):
        meta = json.load(open(os.path.join(path, "store.json")))
        ims, cls_, pys, pxs, pes = [], [], [], [], []; ioff = poff = 0
        for f in sorted(glob.glob(os.path.join(path, "chunk_*.npz"))):
            d = np.load(f, allow_pickle=False)
            im = pd.DataFrame(json.loads(str(d["images"])))
            if im.empty:
                continue
            c = pd.DataFrame({k: d[k] for k in ("iid", "E", "npix", "x", "y", "fsx", "poff", "plen")})
            c["poff"] = np.where(c.poff >= 0, c.poff+poff, -1)
            sel = c.E > emin
            ims.append(im); cls_.append(c[sel]); pys.append(d["py"]); pxs.append(d["px"]); pes.append(d["pe"])
            poff += len(d["py"])
        images = pd.concat(ims, ignore_index=True)
        if "nsbin" not in images:
            images["nsbin"] = 1
        cl = pd.concat(cls_, ignore_index=True).merge(images[["iid", "ccd", "rs", "re", "npbin", "nsbin"]], on="iid")
        cl["t"] = (cl.rs+cl.re)/2/86400
        return cls(images, cl, np.concatenate(pys), np.concatenate(pxs), np.concatenate(pes), meta)

    def pixels(self, i):
        o, n = int(self.cl.poff.iat[i]), int(self.cl.plen.iat[i])
        return (self.py[o:o+n], self.px[o:o+n], self.pe[o:o+n]) if o >= 0 else (np.zeros(0, int),)*2+(np.zeros(0),)

    @classmethod
    def from_frames(cls, images, clusters, pixels, meta=None):
        """In-memory store (used by the simulator): pixels = list of (py, px, pe) per cluster row."""
        offs, lens, ys, xs, es = [], [], [], [], []; o = 0
        for py, px, pe in pixels:
            offs.append(o if len(py) else -1); lens.append(len(py)); o += len(py)
            ys.append(np.asarray(py, np.int32)); xs.append(np.asarray(px, np.int32)); es.append(np.asarray(pe, np.float32))
        cl = clusters.copy(); cl["poff"] = offs; cl["plen"] = lens
        if "nsbin" not in images:
            images = images.assign(nsbin=1)
        if "t" not in cl:
            cl = cl.merge(images[["iid", "ccd", "rs", "re", "npbin", "nsbin"]], on="iid"); cl["t"] = (cl.rs+cl.re)/2/86400
        elif "nsbin" not in cl:
            cl = cl.merge(images[["iid", "nsbin"]], on="iid", how="left")
        cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)
        return cls(images, cl.reset_index(drop=True), cat(ys, np.int32), cat(xs, np.int32), cat(es, np.float32), meta)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        json.dump(dict(self.meta, source="in-memory"), open(os.path.join(path, "store.json"), "w"), indent=1)
        im = self.images.to_dict("records")
        np.savez_compressed(os.path.join(path, "chunk_0000.npz"), images=np.array(json.dumps(im, default=float)),
                            **{k: self.cl[k].values for k in ("iid", "E", "npix", "x", "y", "fsx", "poff", "plen")},
                            py=self.py, px=self.px, pe=self.pe)


def concat(stores, meta=None):
    """One Store from several (image ids re-numbered); used for mixed-readout data sets and stress tests."""
    ims, cls_, pix = [], [], []; off = 0
    for s in stores:
        im = s.images.copy(); im["iid"] += off
        c = s.cl.copy(); pix += [s.pixels(i) for i in range(len(c))]; c["iid"] += off
        ims.append(im); cls_.append(c.drop(columns=["poff", "plen"])); off = int(im.iid.max())+1
    return Store.from_frames(pd.concat(ims, ignore_index=True), pd.concat(cls_, ignore_index=True), pix, meta or {})
