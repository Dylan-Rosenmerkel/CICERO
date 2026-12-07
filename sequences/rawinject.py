"""Raw-image injection validation: simulated decays are added to real (or synthetic) images of any binning, the images
are reconstructed by run_CICERO, and the reconstructed clusters are compared with (a) the truth and (b) the catalogue-
level cluster model the tool uses for its efficiencies (inject.make_cluster).

  python -m sequences.rawinject inject LIST OUT --decays si32,pb210,alpha --per-ext K --seed S [--gain-json F]
  python -m sequences.rawinject synth  TEMPLATE.fz OUT --npbin 10 --nsbin 10 --n 10 --noise-e 0.16 --dc 0.002
  python -m sequences.rawinject match  OUT CATALOGUE_DIR            -> OUT/match.csv (one row per injected decay step)

Charge is added in ADU (electrons x gain). Gains: --gain-json {acm: {EXTn: gain}}, else the image's superWADERs/CICERO
catalogue (info tree ext<N>_gainext) if found, else the CCD median of 1 e- spacing is not attempted and 1.2 ADU/e- is
used (flagged). Every pixel is clipped at the extension's saturation ADU (largest value seen in the input images of that
extension, when it shows a flat top; otherwise no clip).
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
from astropy.io import fits

from . import mc as MC
from .inject import make_cluster, KEV_PER_E
from .alphas import ALPHA_E

DECAYS = {"si32": [("Si32", "bulk"), ("P32", "bulk")],
          "pb210": [("Pb210", "bulk"), ("Bi210", "bulk"), ("Pb210", "back"), ("Bi210", "back")],
          "alpha": [("Po210", "bulk"), ("Po210", "front"), ("U234", "bulk"), ("RaRnPo", "bulk")]}


def binning(h):
    p = h[0].header
    return int(p.get("NPBIN", 1) or 1), int(p.get("NSBIN", 1) or 1), int(p.get("PRESCAN", 8) or 8)


def catalogue_gain(stem, ext):
    """Gain from an existing catalogue of this image (superWADERs ProductionDM / LBC campaigns)."""
    import ROOT
    for root in ("/pool/homes/drosenm1/data/superWADERs_ProductionDM/campaign/root",
                 "/pool/homes/drosenm1/data/superWADERs_LBC_science/out_6152"):
        hits = glob.glob(f"{root}/**/panaSKImg_clustersRec_{stem}_ext{ext}.root", recursive=True)
        for fn in hits:
            f = ROOT.TFile.Open(fn); t = f.Get("info")
            if t and t.GetEntries():
                t.GetEntry(0)
                g = getattr(t, f"ext{ext}_gainext", None)
                if g and g > 0:
                    return float(g)
    return None


def catalogue_info(stem, ext):
    """(pixel threshold e-, saturation plateau keV or None) from this image's catalogue: plateau = the brightest pixel
    value shared by >= 5 pixels of one cluster (flat top) over the catalogue's big clusters."""
    import ROOT
    for root in ("/pool/homes/drosenm1/data/superWADERs_ProductionDM/campaign/root",
                 "/pool/homes/drosenm1/data/superWADERs_LBC_science/out_6152"):
        for fn in glob.glob(f"{root}/**/panaSKImg_clustersRec_{stem}_ext{ext}.root", recursive=True):
            f = ROOT.TFile.Open(fn); pc = f.Get("process_config"); thr = None
            if pc and pc.GetEntries():
                pc.GetEntry(0); thr = float(pc.ClusterFinder_pixel_threshold_e)
            f.Close()
            return thr
    return None


def sat_adu(paths, ext):
    """Saturation ADU of an extension: the largest value seen if >= 5 pixels share it (flat top), else None."""
    mx = None; cnt = 0
    for p in paths[:20]:
        with fits.open(p) as h:
            d = h[ext].data
            m = float(np.nanmax(d)); c = int((d >= m-1e-6).sum())
            if mx is None or m > mx:
                mx, cnt = m, c
            elif abs(m-mx) < 1e-6:
                cnt += c
    return mx if cnt >= 5 else None


def inject(listfile, out, decays, per_ext, seed, gain_json=None, geo=None, sat_json=None):
    rng = np.random.default_rng(seed); geo = geo or MC.Geometry(); lib = MC.TrackLibrary(geo, seed)
    paths = [l.strip() for l in open(listfile) if l.strip()]
    G = json.load(open(gain_json)) if gain_json else {}
    SATK = json.load(open(sat_json)) if sat_json else {}      # {"<run>|<acm>|<ext>" or "<acm>|<ext>": plateau keV}
    os.makedirs(f"{out}/images", exist_ok=True)
    kinds = [k for d in decays for k in DECAYS[d]]
    for iso, mode in {(i, m) for i, m in kinds if i not in ALPHA_E}:
        lib.build(iso, mode, 300)
    truth, outs, sats = [], [], {}
    for path in paths:
        stem = re.sub(r"\.(fits|fz)$", "", os.path.basename(path)); acm = (re.search(r"_(\d{3})_\d{8}_", stem) or [None, "?"])[1]
        h = fits.open(path); npb, nsb, pre = binning(h)
        hd = [fits.PrimaryHDU(header=h[0].header)]
        for e in range(1, len(h)):
            a = h[e].data.astype(np.float64); nr, nc = a.shape
            g = (G.get(acm, {}) or {}).get(f"EXT{e}") or catalogue_gain(stem, e)
            flag = "" if g else "gain_default"; g = g or 1.2
            thr = catalogue_info(stem, e) or 27.0
            pk = next((v for k, v in SATK.items() if k.endswith(f"|{acm}|{e}") or k == f"{acm}|{e}"), None)
            if pk:                                          # known plateau (keV) -> ADU above the row pedestal
                sats[e] = None; sat_keV = float(pk)
            else:
                sat_keV = None
                if e not in sats:
                    sats[e] = sat_adu(paths, e)
            ped = np.median(a[:, pre//nsb+1:], axis=1, keepdims=True)
            act_r = nr*npb; act_c = (nc-pre//nsb-2)*nsb                       # physical span of the image
            add = np.zeros_like(a); used = []
            for k in range(per_ext):
                iso, mode = kinds[int(rng.integers(len(kinds)))]
                for _ in range(200):
                    x = rng.uniform(30*nsb, act_c-30*nsb); y = rng.uniform(npb, act_r-npb)
                    if all(abs(x-u)/nsb > 120 or abs(y-v)/npb > 6 for u, v in used):
                        break
                used.append((x, y))
                if iso in ALPHA_E:
                    E = ALPHA_E[iso] if mode == "bulk" else ALPHA_E[iso]-0.14*1.5/max(rng.random(), 0.05)
                    pix = MC.alpha_pixels(E, x, y, mode, rng, geo, npb, nsb)
                else:
                    pix = lib.place(iso, mode, x, y, npb, rng, nsb)
                pix = {(r, c+pre//nsb+1): q for (r, c), q in pix.items() if 0 <= r < nr and 0 <= c+pre//nsb+1 < nc}
                for (r, c), q in pix.items():
                    add[r, c] += q*g
                # the tool's catalogue-level cluster for the same deposit (no real noise / neighbours)
                sk = sat_keV if sat_keV else ((sats[e]-float(np.median(ped)))/g*KEV_PER_E if sats[e] else None)
                cc = make_cluster(dict(pix), sk, npb, thr, nsb)
                truth.append(dict(image=stem, ext=e, iso=iso, mode=mode, x=x, y=y, npbin=npb, nsbin=nsb, gain=g, gain_flag=flag,
                                  E_true=sum(pix.values())*KEV_PER_E,
                                  model_E=cc["E"] if cc else 0.0, model_npix=cc["npix"] if cc else 0,
                                  model_ext=(np.hypot((cc["px"].max()-cc["px"].min())*nsb, (cc["py"].max()-cc["py"].min())*npb) if cc else 0.0),
                                  pix=json.dumps([[int(r), int(c), float(q)] for (r, c), q in pix.items() if q > 1])))
            if sat_keV:                                    # saturating readout: same spill + clip as the model
                pe_ = {}
                for (rr, cc2), v in zip(zip(*np.nonzero(add)), add[np.nonzero(add)]):
                    pe_[(int(rr), int(cc2))] = (v/g + max(a[rr, cc2]-ped[rr, 0], 0)/g)
                spl = MC.saturate(pe_, sat_keV/KEV_PER_E, spill="row" if (npb > 1 or nsb > 1) else None)
                for (rr, cc2), v in spl.items():
                    if 0 <= rr < nr and 0 <= cc2 < nc:
                        a[rr, cc2] = ped[rr, 0]+v*g
            else:
                a = a+add
                if sats[e]:
                    a = np.minimum(a, sats[e])
            hd.append(fits.ImageHDU(data=a.astype(np.float32), header=h[e].header))
        h.close(); o = f"{out}/images/{stem}.fits"; fits.HDUList(hd).writeto(o, overwrite=True); outs.append(o)
    open(f"{out}/images.txt", "w").write("\n".join(outs)+"\n")
    pd.DataFrame(truth).to_csv(f"{out}/truth.csv", index=False)
    print(f"{len(outs)} images, {len(truth)} injected decays -> {out}")


def synth(template, out, npbin, nsbin, n, noise_e, dc, gain=1.2, seed=1, nrow=None, ncol=None, geo=None):
    """Synthetic images with a real header: pedestal + Gaussian noise + Poisson dark current, any binning."""
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True)
    h = fits.open(template); p = h[0].header.copy()
    from .mc import get_geometry
    geo = geo or get_geometry()
    nrow = nrow or int(np.ceil(geo.nrow/npbin)); ncol = ncol or int(np.ceil(geo.ncol/nsbin))+8//nsbin+10
    p["NPBIN"], p["NSBIN"], p["NROW"], p["NCOL"] = npbin, nsbin, nrow, ncol
    outs = []
    for k in range(n):
        hd = [fits.PrimaryHDU(header=p)]
        for e in range(1, len(h)):
            q = rng.poisson(dc*npbin*nsbin, (nrow, ncol)).astype(float)
            a = 1000.0+gain*(q+rng.normal(0, noise_e, (nrow, ncol)))
            hd.append(fits.ImageHDU(data=a.astype(np.float32), header=h[e].header))
        o = os.path.join(out, f"avg_synth_{npbin}x{nsbin}_100_20250101_{k:06d}_{k}.fits"); fits.HDUList(hd).writeto(o, overwrite=True); outs.append(o)
    open(os.path.join(out, "list.txt"), "w").write("\n".join(outs)+"\n"); print(f"{n} synthetic images -> {out}")


def shape(c):
    """Shape of a reconstructed cluster: signal-weighted sigma_x, sigma_y (bins), bounding-box fill, flat-top pixels."""
    pe = np.clip(c["pe"], 0, None); w = pe/pe.sum() if pe.sum() > 0 else np.ones(len(pe))/len(pe)
    mx, my = np.sum(w*c["px"]), np.sum(w*c["py"])
    box = (c["px"].max()-c["px"].min()+1)*(c["py"].max()-c["py"].min()+1)
    return dict(sx=float(np.sqrt(np.sum(w*(c["px"]-mx)**2))), sy=float(np.sqrt(np.sum(w*(c["py"]-my)**2))),
                fpix=len(pe)/box, nflat=int((pe >= 0.995*pe.max()).sum()) if len(pe) else 0)


def match(out, catdir):
    """Match injected decays to reconstructed clusters (largest share of the injected charge)."""
    import ROOT
    ROOT.gErrorIgnoreLevel = ROOT.kError
    tr = pd.read_csv(f"{out}/truth.csv"); cl = {}
    for fn in glob.glob(f"{catdir}/**/root/panaSKImg_clustersRec_*.root", recursive=True):
        m = re.search(r"clustersRec_(.+)_ext(\d)\.root$", fn); f = ROOT.TFile.Open(fn); t = f.Get("clustersRec")
        if not t or t.GetEntries() == 0:
            continue
        t.GetEntry(0)
        cl[(m.group(1), int(m.group(2)))] = [dict(E=t.Energy[i], npix=t.Npix[i], px=np.array(list(t.pixels_x[i])), py=np.array(list(t.pixels_y[i])),
                                                  pe=np.array(list(t.pixels_E[i])))
                                             for i in range(len(t.Energy))]
    rows = []
    for r in tr.itertuples():
        pix = json.loads(r.pix); tot = sum(q for _, _, q in pix) or 1
        w = {}
        for y, x, q in pix:
            for dy in (0, 1):
                for dx in (0, 1):
                    w.setdefault((y+dy, x+dx), 0.0)
        best, bshare, nparts = None, 0.0, 0
        for c in cl.get((r.image, r.ext), []):
            keys = set(zip(c["py"].tolist(), c["px"].tolist()))
            s = sum(q for y, x, q in pix if (y+1, x+1) in keys or (y, x) in keys)/tot
            if s > 0.05:
                nparts += 1
            if s > bshare:
                best, bshare = c, s
        ext = (np.hypot((best["px"].max()-best["px"].min())*r.nsbin, (best["py"].max()-best["py"].min())*r.npbin) if best is not None else 0.0)
        shp = shape(best) if best is not None else dict(sx=np.nan, sy=np.nan, fpix=np.nan, nflat=0)
        rows.append(dict(image=r.image, ext=r.ext, iso=r.iso, mode=r.mode, npbin=r.npbin, nsbin=r.nsbin, E_true=r.E_true,
                         found=bshare > 0.5, share=bshare, n_parts=nparts, E_rec=best["E"] if best is not None else 0.0,
                         npix_rec=best["npix"] if best is not None else 0, ext_rec=ext, model_E=r.model_E,
                         model_npix=r.model_npix, model_ext=r.model_ext, gain_flag=r.gain_flag, **shp))
    df = pd.DataFrame(rows); df.to_csv(f"{out}/match.csv", index=False)
    print(df.groupby(["npbin", "nsbin", "iso", "mode"]).agg(n=("found", "size"), found=("found", "mean"),
          E_rec_over_true=("E_rec", lambda s: np.nan), split=("n_parts", lambda s: (s > 1).mean())).to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--decays", default="si32,pb210,alpha"); ap.add_argument("--per-ext", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--gain-json", default=None); ap.add_argument("--sat-json", default=None)
    ap.add_argument("--npbin", type=int, default=10); ap.add_argument("--nsbin", type=int, default=10)
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--noise-e", type=float, default=0.16)
    ap.add_argument("--dc", type=float, default=0.002)
    a = ap.parse_args()
    if a.cmd == "inject":
        inject(a.a, a.b, a.decays.split(","), a.per_ext, a.seed, a.gain_json, sat_json=a.sat_json)
    elif a.cmd == "synth":
        synth(a.a, a.b, a.npbin, a.nsbin, a.n, a.noise_e, a.dc, seed=a.seed)
    elif a.cmd == "match":
        match(a.a, a.b)
