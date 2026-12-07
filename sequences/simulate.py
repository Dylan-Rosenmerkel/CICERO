"""Synthetic cluster data sets of any size with known decay-series rates (for closure tests and detector planning).

simulate_dataset builds a Store: N CCDs imaged continuously for D days in images of L minutes (optional downtime),
background electron clusters at a given rate and spectrum, unsupported surface 210Po alphas, and the decay series
  si32            32Si -> 32P                       rate per kg-day (bulk)
  pb210_bulk      210Pb -> 210Bi -> 210Po           rate per kg-day (bulk)
  pb210_surface   210Pb -> 210Bi -> 210Po           activity per face in nBq/cm^2 (front and back)
with true decay times (series started up to 5 half-lives before the first image, so daughters of earlier decays appear
as singles). Clusters are made like the reconstruction (inject.make_cluster). Truth is returned per series.
"""
import os
import numpy as np
import pandas as pd

from . import mc as MC
from .inject import inject_series
from .store import Store

NBQ = 86400e-9
EGRID = np.geomspace(0.005, 2.0, 24)          # MeV, background electron library


DEFAULT_RESPONSE = os.environ.get("SEQUENCES_RESPONSE", "pysim")   # pysimdamicm (collaboration standard) or own


def build_library(path=None, n=None, seed=1, geo=None, log=print, response=None, stratified=None):
    """Track library (cached). Default detector response: pysimdamicm (Fano + charge-dependent diffusion); 'own' is the
    cross-check model of mc.py. The cache file name carries the response.
    n: decays per isotope and mode (env SEQUENCES_LIB_N, default 2000); stratified: beta energies by spectrum quantile
    (env SEQUENCES_LIB_STRAT, default 1). The old 200-decay library (independent draws) sampled the beta spectra so
    coarsely that the 32Si fraction in 65-230 keV scattered by +-7.6% between libraries: that noise, not the detector
    response, was most of the former "model difference". n=200 with SEQUENCES_LIB_STRAT=0 reproduces the old cache."""
    response = response or DEFAULT_RESPONSE
    n = int(n or os.environ.get("SEQUENCES_LIB_N", 2000))
    stratified = bool(int(os.environ.get("SEQUENCES_LIB_STRAT", "1"))) if stratified is None else bool(stratified)
    geo = geo or MC.get_geometry()                       # CCD format (env SEQUENCES_GEOMETRY / --geometry); tracks depend on it
    tag = ("" if (n == 200 and not stratified) else f"_n{n}{'_strat' if stratified else ''}") + geo.tag()
    path = path or os.path.expanduser(f"~/.cache/cicero_sequences/track_library_{response}{tag}.pkl")
    if os.path.exists(path):
        return MC.TrackLibrary.load(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lib = MC.TrackLibrary(geo, seed)
    for iso, modes in (("Si32", ("bulk",)), ("P32", ("bulk",)), ("Pb210", ("bulk", "front", "back")),
                       ("Bi210", ("bulk", "front", "back"))):
        for m in modes:
            lib.build(iso, m, n, response=response, stratified=stratified); log(f"  library: {iso} {m} ({response})")
    for E in EGRID:
        lib.build(f"e-:{E:.5f}", "bulk", max(60, n//2), response=response)
    log("  library: background electrons"); lib.save(path); return lib


def _images(n_ccd, days, image_min, npbin, downtime_frac, rng, t0=1.73e9, nsbin=1, thr_e=27.0):
    rows = []; iid = 0; L = image_min*60
    for c in range(n_ccd):
        ccd = f"{100+c//4}_ext{c % 4+1}"
        n_img = int(days*86400/L); up = np.ones(n_img, bool)
        if downtime_frac > 0:                             # outages of 0.5-3 days
            lost = 0
            while lost < downtime_frac*n_img:
                a = int(rng.integers(n_img)); b = min(n_img, a+int(rng.uniform(0.5, 3)*86400/L)); up[a:b] = False; lost = (~up).sum()
        for k in np.where(up)[0]:
            rows.append(dict(iid=iid, ccd=ccd, stem=f"sim_{ccd}_{k}", rs=t0+k*L, re=t0+(k+1)*L-6, npbin=npbin, nsbin=nsbin, thr_e=thr_e)); iid += 1
    return pd.DataFrame(rows)


def simulate_dataset(n_ccd=26, days=365.0, image_min=28.0, npbin=1, nsbin=1, downtime_frac=0.05, bkg_rate=0.85,
                     bkg_energies=None, alpha_rate=0.0, si32=12.1, pb210_bulk=0.0, pb210_surface=56.0, u238_bulk=0.0, th232_bulk=0.0,
                     plateau_keV=None, seed=1, lib=None, log=print, thr_e=27.0):
    rng = np.random.default_rng(seed); lib = lib or build_library(log=log); geo = lib.geo
    images = _images(n_ccd, days, image_min, npbin, downtime_frac, rng, nsbin=nsbin, thr_e=thr_e)
    empty = pd.DataFrame(columns=["iid", "E", "npix", "x", "y", "fsx", "ccd", "rs", "re", "npbin", "nsbin", "t"])
    st = Store.from_frames(images, empty, [], dict(simulated=True, npbin=npbin))
    live = ((images.re-images.rs)/86400).groupby(images.ccd).sum()
    plat = {c: plateau_keV for c in st.images.ccd.unique()} if plateau_keV else None   # keys incl. readout mode
    truth = []
    # background electrons
    nb = rng.poisson(bkg_rate*live.sum())
    if bkg_energies is not None and len(bkg_energies):
        E = rng.choice(np.asarray(bkg_energies)/1e3, nb)
    else:
        E = np.exp(rng.uniform(np.log(0.005), np.log(2.0), nb))
    kbin = np.clip(np.searchsorted(EGRID, E), 0, len(EGRID)-1)
    for k in np.unique(kbin):
        st, tr = inject_series(st, [(f"e-:{EGRID[k]:.5f}", None)], int((kbin == k).sum()), lib, rng, live_only=True, plateau=plat)
        truth.append(tr.assign(kind="bkg"))
    log(f"  simulate: {nb} background electrons")
    if alpha_rate > 0:
        na = rng.poisson(alpha_rate*live.sum())
        st, tr = inject_series(st, [("Po210", None)], na, lib, rng, mode="surface", live_only=True, plateau=plat)
        truth.append(tr.assign(kind="alpha_unsupported"))
    span = (images.re.max()-images.rs.min())/86400
    series = []
    if si32 > 0:
        series.append(("si32", [("Si32", None), ("P32", 14.268)], "bulk", si32*geo.mass_kg, 5*14.268))
    if pb210_bulk > 0:
        series.append(("pb210_bulk", [("Pb210", None), ("Bi210", 5.012), ("Po210", 138.376)], "bulk",
                       pb210_bulk*geo.mass_kg, 5*138.376))
    if pb210_surface > 0:
        series.append(("pb210_surface", [("Pb210", None), ("Bi210", 5.012), ("Po210", 138.376)], "surface",
                       pb210_surface*NBQ*2*geo.area_cm2, 5*138.376))
    if u238_bulk > 0:      # secular equilibrium; 238U, 234U, 230Th and 210Po alphas are uncorrelated on these time scales,
        # 226Ra -> (3.82 d) 222Rn -> (3.1 min) 218Po -> (~47 min) 214Po is one same-place series (alphas.U_STEPS)
        for iso in ("U238", "U234", "Th230", "Po210"):
            series.append((f"u238_{iso}", [(iso, None)], "bulk", u238_bulk*geo.mass_kg, 0.0))
        from .alphas import U_STEPS
        series.append(("u238_ra226", U_STEPS, "bulk", u238_bulk*geo.mass_kg, 5*3.8235))
    if th232_bulk > 0:     # 228Th alpha -> (3.66 d) 224Ra+220Rn+216Po pile-up -> (10.6 h 212Pb) 212Bi: 64 % 212Po / 36 % alpha
        series.append(("th232", [("Th228", None), ("RaRnPo", 3.66), ("Po212", 0.4417)], "bulk", th232_bulk*geo.mass_kg, 5*3.66))
    for name, steps, mode, per_ccd_day, pre in series:
        n = rng.poisson(per_ccd_day*n_ccd*(span+pre))
        st, tr = inject_series(st, steps, n, lib, rng, mode=mode, live_only=False, pre_days=pre, plateau=plat)
        truth.append(tr.assign(kind=name)); log(f"  simulate: {name}: {n} series ({(tr.row >= 0).sum()} clusters)")
    st.meta.update(dict(n_ccd=n_ccd, days=days, npbin=npbin, nsbin=nsbin, bkg_rate=bkg_rate, si32=si32, pb210_bulk=pb210_bulk,
                        pb210_surface=pb210_surface, alpha_rate=alpha_rate, u238_bulk=u238_bulk, th232_bulk=th232_bulk, seed=seed))
    return st, pd.concat(truth, ignore_index=True) if truth else pd.DataFrame()
