"""Decay-sequence definitions (DAMIC 2015, JINST 10 P08014, sec. 3-4; extended).

A Chain says which cluster comes first (parent decay) and which later (daughter decay) at the same place, the daughter
half-life that sets the delay, the energy windows and the spatial match. Windows follow DAMIC 2015 where it gives them;
the match radius and other cuts can be tuned blind with simulation (search.tune).
  first / second kind: 'beta' (electron-like cluster) or 'alpha' (search.alpha_mask)
  dmax: end-point distance in physical pixels, measured between bin centres (same bin = 0), so row/column binning of
        any size works: with 100-row bins the ends must share a row bin; tune dmax per binning (search.tune / docs)
  overlap: the two clusters must share >= 1 pixel
  wmax: largest column extent of the first cluster (Si-32 / Pb-210 betas are short)
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Chain:
    name: str
    parent: str                       # isotope of the first decay (generator name in mc.py)
    daughter: str                     # isotope of the second decay
    half_life_d: float                # half-life that sets the delay (the daughter's)
    E1: tuple = (5.0, 230.0)          # keV, first cluster
    E2: tuple = (5.0, 1800.0)         # keV, second cluster
    tmin_d: float = 1/24              # skip same / next image (split tracks, afterglow)
    tmax_d: float = None              # default 5 half-lives
    first_kind: str = "beta"
    second_kind: str = "beta"
    dmax: float = 5.0
    overlap: bool = True
    wmax: float = 20.0
    unique_second: bool = False       # count each second cluster once (e.g. an alpha tagged by 210Pb or 210Bi)
    eps_model_sys: float = 0.0        # relative efficiency uncertainty from the detector-response model (cross-model test)
    rowbinned_eps_scale: tuple = None # (scale, error) closure calibration of the efficiency in row-binned (NPBIN >= 50) data
    fsx1: tuple = None                # (lo, hi) column width [px] of the first cluster (depth); None = no cut
    notes: str = ""

    def __post_init__(self):
        if self.tmax_d is None:
            self.tmax_d = 5*self.half_life_d

    def to_json(self):
        return json.dumps(asdict(self))


CHAINS = {
    "si32": Chain("si32", "Si32", "P32", 14.268, E1=(65, 230), E2=(5, 1800), tmax_d=70, eps_model_sys=0.05,
                  notes="32Si (beta, Q 227 keV) -> 32P (beta, Q 1.71 MeV, T1/2 14.3 d). DAMIC 2015: E1 < 230 keV, "
                        "E2 < 1.8 MeV, dt < 70 d, cluster distance < 7 px + common pixel. E1 > 65 keV here: above every "
                        "210Pb first-decay deposit (betas 17 / 63 keV + 46.5 keV), so 210Pb pairs cannot enter (on data "
                        "with surface 210Pb the 5-230 keV window gave 2.4-3.4x the true rate). Response-model systematic: "
                        "cross-model closures with the 2000-decay stratified library (6 seeds per direction) read "
                        "0.98 / 1.01 (1x1) and 0.94 +- 0.03 / 1.03 +- 0.05 (100x1) -> 5% (eps_model_sys). The former 15% "
                        "came from the 200-decay library's sampling noise. Both responses share our electron transport, "
                        "so transport physics (delta rays, bremsstrahlung, backscatter) is not covered: needs Geant4."),
    "si32_wide": Chain("si32_wide", "Si32", "P32", 14.268, E1=(5, 230), E2=(5, 1800), tmax_d=70,
                       notes="DAMIC 2015 window (E1 < 230 keV): twice the efficiency, but 210Pb pairs pass it; "
                             "valid only where 210Pb is negligible."),
    "si32_late": Chain("si32_late", "Si32", "P32", 14.268, E1=(5, 65), E2=(5, 1800), tmin_d=25, tmax_d=70, eps_model_sys=0.05,
                       notes="32Si low-energy first decay with a long delay (DAMIC 2021, JINST 16 P06019: 0.5-70 keV, "
                             "25 < dt < 70 d). After 25 d (5 half-lives of 210Bi) 97% of 210Pb pairs are gone, so the "
                             "65 keV cut that removes 210Pb is not needed; the remaining 3% are subtracted with the measured "
                             "210Pb rate. Disjoint in E1 from si32, so the two windows combine as independent "
                             "measurements (si32_comb)."),
    "si32_lowdepth": Chain("si32_lowdepth", "Si32", "P32", 14.268, E1=(5, 65), E2=(5, 1800), tmax_d=70, fsx1=(0.1, 0.9),
                           eps_model_sys=0.05,
                           notes="32Si with its first decay below 65 keV, kept only if the first cluster's column width says "
                                 "'bulk' (0.1-0.9 px with the DAMIC-M diffusion): front-surface 210Pb is ~0 px wide and back-"
                                 "surface ~0.97 px, so 92% of surface 210Pb is rejected while 84% of these 32Si decays pass. "
                                 "Bulk 210Pb passes (86%): it and the remaining surface 210Pb are subtracted at the rates of the "
                                 "depth fit (pb210_depth). Needs column-unbinned data (nsbin <= 2) and a width scale calibrated "
                                 "on the data. Disjoint in E1 from si32 -> combined as si32_comb2."),
    "pb210": Chain("pb210", "Pb210", "Bi210", 5.012, E1=(30, 65), E2=(5, 1200), tmax_d=25, wmax=10,
                   notes="210Pb (beta + 46.5 keV IC) -> 210Bi (beta, Q 1.16 MeV, T1/2 5.0 d). DAMIC 2015: 30 < E1 < 65 keV, "
                         "E2 < 1.2 MeV, dt < 25 d."),
    "pb210_surface": Chain("pb210_surface", "Pb210", "Bi210", 5.012, E1=(5, 65), E2=(5, 1200), tmax_d=25, wmax=10, eps_model_sys=0.03,
                           notes="as pb210 for surface 210Pb (half of the IC cascade escapes: wider E1 window)"),
    "bipo210": Chain("bipo210", "Bi210", "Po210", 138.376, E1=(5, 1200), E2=(1000, 1e5), tmax_d=None,
                     second_kind="alpha", dmax=3, overlap=False, wmax=1e9, unique_second=True,
                     notes="210Pb/210Bi (beta) -> 210Po (alpha 5.3 MeV, T1/2 138 d): an alpha with a beta at the same place "
                           "earlier shows the 210Po is 210Pb-supported and on/in this CCD. Counted per alpha; the "
                           "efficiency is per 210Pb decay (full series injected). Rate from the counting fit (shape fit only for P_related). "
                           "Row-binned data (100x1) used to read 0.915: the per-alpha counting corrected the chance tags with the AVERAGE "
                           "chance-tag probability, but tagged alphas sit later in the run (their beta was recorded first) and "
                           "have more earlier betas around (0.35-0.45 vs 0.32). The correction now uses the chance probability "
                           "of the injected tagged alphas (pipeline UNIQ_PT): 100x1 closure 1.004 +- 0.016 on 24 data sets, "
                           "coverage 1.00, without any calibration."),
}


def get(names):
    out = []
    for n in names.split(","):
        n = n.strip()
        if n.endswith(".json"):
            out.append(Chain(**json.load(open(n))))
        else:
            out.append(CHAINS[n])
    return out
