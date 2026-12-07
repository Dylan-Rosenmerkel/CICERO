"""Physics generators for decay-sequence studies in skipper CCDs (DAMIC-M geometry by default).

Electron transport (condensed history, validated against ESTAR CSDA ranges in Si to ~4 %):
  collision stopping power (Rohrlich-Carlson / ICRU 37, I = 173 eV), Highland multiple scattering, steps of 2 % energy
  loss (>= 0.5 um); no delta rays, bremsstrahlung or straggling. Escaping electrons are lost.
Beta spectra: allowed shape x relativistic Fermi function; Bi-210 with a linear shape factor tuned to its 389 keV mean.
Decays:   Si32, P32, H3 (point-like), Pb210 (16 % beta Q 63.5 keV; 84 % beta Q 17 keV + 46.5 keV level, IC in 80 % of all
          decays (L: 30.2 keV e- + 16.3 keV local, M: 43.3 + 3.2), gamma 4 % escapes), Bi210, Po210 / any alpha
          (charge cloud: plasma blob for bulk/back, vertical bloom for front; see alpha_pixels).
Charge:   3.74 eV per e-, lateral diffusion sigma^2 = -A ln(1 - B z) (z from the front surface), pixel / row-bin
          integration with erf. Geometry and diffusion are parameters (Geometry).
Track library: decays generated once with physical-pixel resolution and re-used at random positions and any row binning,
so data sets of any size can be simulated quickly (TrackLibrary).
"""
import os
from dataclasses import dataclass
from math import erf, sqrt, log, pi
import numpy as np
from scipy.special import loggamma

ME = 0.51099895                       # MeV
RHO, ZA, I_MEV, X0_CM = 2.329, 14/28.0855, 173e-6, 9.37
EV_PER_E = 3.74
SCATTER = 1.0                         # multiple-scattering scale (systematics)
KEEP = 0.998                          # saturation spill retention per step (tuned to 31 LBC alphas; systematics)
FV = 0.002                            # fraction of the overflow going to the neighbouring row bins
ALPHA_FS = 1/137.036


@dataclass
class Geometry:
    ncol: int = 6144                  # active columns
    nrow: int = 1536                  # active physical rows
    pix_um: float = 15.0
    thick_um: float = 675.0
    A_um2: float = 216.2              # diffusion sigma^2 = -A ln(1 - B z)
    B_um: float = 0.000886
    mass_kg: float = None             # default: from the dimensions (silicon 2.329 g/cm3); DAMIC-M 3.34 g
    name: str = "damicm"

    def __post_init__(self):
        if self.mass_kg is None:
            self.mass_kg = self.area_cm2*self.thick_um*1e-4*2.329e-3

    @property
    def area_cm2(self):
        return self.ncol*self.nrow*(self.pix_um*1e-4)**2

    def tag(self):
        return "" if self.name == "damicm" else f"_geo-{self.name}"


# CCD formats. Diffusion parameters are the DAMIC-M ones unless given (they depend on the bias voltage and thickness).
GEOMETRIES = {
    "damicm": dict(),                                                          # 6144 x 1536 x 675 um, 3.34 g
    "damic2015": dict(ncol=4096, nrow=2048, name="damic2015"),               # DAMIC 2015 (JINST 10 P08014): 8 Mpix, 2.9 g
    "damic_snolab": dict(ncol=4096, nrow=4096, name="damic_snolab"),         # DAMIC at SNOLAB 16 Mpix, 675 um, 5.9 g
}


def get_geometry(spec=None):
    """spec: a GEOMETRIES name, or 'ncol,nrow,thick_um[,pix_um]' (diffusion as DAMIC-M). Default: env SEQUENCES_GEOMETRY
    or damicm."""
    spec = spec or os.environ.get("SEQUENCES_GEOMETRY", "damicm")
    if spec in GEOMETRIES:
        return Geometry(**GEOMETRIES[spec])
    v = [float(x) for x in spec.split(",")]
    kw = dict(ncol=int(v[0]), nrow=int(v[1]), thick_um=v[2], name="custom_"+"x".join(str(int(x)) for x in v))
    if len(v) > 3:
        kw["pix_um"] = v[3]
    return Geometry(**kw)


# ---------------------------------------------------------------- spectra
def stopping(T):
    tau = T/ME; g = tau+1; b2 = 1-1/g**2
    F = 1-b2+(tau**2/8-(2*tau+1)*log(2))/g**2
    return 0.1535*ZA/b2*(log(tau**2*(tau+2)/(2*(I_MEV/ME)**2))+F)*RHO     # MeV/cm


def csda_range_um(T, n=4000):
    e = np.linspace(1e-3, T, n)
    return np.trapezoid([1/stopping(x) for x in e], e)*1e4


def fermi(Z, W, p, R=0.0029):
    if Z <= 2:                        # non-relativistic form is fine for light daughters
        eta = ALPHA_FS*Z*W/p
        return 2*pi*eta/(1-np.exp(-2*pi*eta))
    g = np.sqrt(1-(ALPHA_FS*Z)**2); eta = ALPHA_FS*Z*W/p
    lg = np.real(2*loggamma(g+1j*eta))-2*np.real(loggamma(2*g+1))
    return 2*(1+g)*(2*p*R)**(2*g-2)*np.exp(pi*eta+lg)


def beta_spectrum(Q, Zd, a=0.0, n=4000):
    T = np.linspace(Q/n, Q*(1-1/n), n); W = T/ME+1; p = np.sqrt(W**2-1)
    pdf = p*W*(Q-T)**2*fermi(Zd, W, p)*np.clip(1+a*T, 0, None)
    c = np.cumsum(pdf); return T, c/c[-1], float(np.sum(T*pdf)/np.sum(pdf))


def _tune_bi(target=0.389):
    return min(np.linspace(-0.9, 0.5, 141), key=lambda a: abs(beta_spectrum(1.1621, 84, a)[2]-target))


SPECTRA = {"Si32": beta_spectrum(0.2272, 15)[:2], "P32": beta_spectrum(1.7107, 16)[:2],
           "H3": beta_spectrum(0.018591, 2)[:2], "Pb210_gs": beta_spectrum(0.0635, 83)[:2],
           "Pb210_ex": beta_spectrum(0.0170, 83)[:2], "Bi210": beta_spectrum(1.1621, 84, _tune_bi())[:2]}
HALF_LIFE_D = {"Si32": 153*365.25, "P32": 14.268, "Pb210": 22.2*365.25, "Bi210": 5.012, "Po210": 138.376,
               "H3": 12.32*365.25}


def sample_T(key, rng, u=None):
    """u: optional cumulative-probability value (stratified library builds); else a uniform draw."""
    T, c = SPECTRA[key]
    return float(np.interp(rng.random() if u is None else u, c, T))


# ---------------------------------------------------------------- transport and charge
def _rot(d, th, ph):
    ux, uy, uz = d; st, ct = np.sin(th), np.cos(th); sp, cp = np.sin(ph), np.cos(ph)
    if abs(uz) > 0.99999:
        return np.array([st*cp, st*sp, ct*np.sign(uz)])
    den = sqrt(1-uz*uz)
    return np.array([ux*ct+st*(ux*uz*cp-uy*sp)/den, uy*ct+st*(uy*uz*cp+ux*sp)/den, uz*ct-st*cp*den])


def track(T0, pos_um, rng, geo, ecut=1e-3, frac=0.02, bounded_xy=False):
    """Electron of T0 MeV from pos_um (x, y, z in um). Returns sub-step deposits [(x, y, z, dE)], escaped energy.
    bounded_xy=False: only the z faces bound the silicon (library tracks are placed later)."""
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    p = np.array(pos_um, float); T = T0; out = []
    W, H = geo.ncol*geo.pix_um, geo.nrow*geo.pix_um
    while T > ecut:
        S = stopping(T); s_cm = max(frac*T/S, 0.5e-4); dE = min(S*s_cm, T)
        nsub = max(1, int(s_cm*1e4/2.0))
        for k in range(nsub):
            q = p+d*s_cm*1e4*(k+0.5)/nsub; out.append((q[0], q[1], q[2], dE/nsub))
        p = p+d*s_cm*1e4; T -= dE
        if not (0 <= p[2] <= geo.thick_um) or (bounded_xy and not (0 <= p[0] < W and 0 <= p[1] < H)):
            return out, T
        if T <= ecut:
            break
        g = T/ME+1; b = sqrt(1-1/g**2); pc = sqrt(T*(T+2*ME))
        x = s_cm/X0_CM; th0 = SCATTER*13.6/(b*pc)*sqrt(x)*max(1+0.038*log(x), 0.3)
        th = sqrt(rng.normal(0, th0)**2+rng.normal(0, th0)**2)
        d = _rot(d, th, rng.uniform(0, 2*pi)); d /= np.linalg.norm(d)
    if T > 0:
        out.append((p[0], p[1], p[2], T))
    return out, 0.0


def pixelize(deps, geo, npbin=1):
    """Deposits -> {(row_bin, col): electrons}; row bins of npbin physical rows. Charge outside 0 <= z <= thick is lost."""
    pix = {}
    for x, y, z, dE in deps:
        if not (0 <= z <= geo.thick_um):
            continue
        ne = dE*1e6/EV_PER_E
        sig = sqrt(max(-geo.A_um2*log(1-geo.B_um*min(z, geo.thick_um)), 1e-6))
        xp, yp = x/geo.pix_um, y/geo.pix_um; s = sig/geo.pix_um; s2 = s*sqrt(2)
        cx = {c: 0.5*(erf((c+1-xp)/s2)-erf((c-xp)/s2)) for c in range(int(np.floor(xp-4*s)), int(np.floor(xp+4*s))+1)}
        r = int(yp//npbin); lo, hi = r*npbin, (r+1)*npbin
        fy = {r: 0.5*(erf((hi-yp)/s2)-erf((lo-yp)/s2))}
        if yp-lo < 4*s:
            fy[r-1] = 0.5*(1+erf((lo-yp)/s2))
        if hi-yp < 4*s:
            fy[r+1] = 0.5*(1-erf((hi-yp)/s2))
        for rr, wy in fy.items():
            for c, wx in cx.items():
                if wx*wy > 1e-6:
                    pix[(rr, c)] = pix.get((rr, c), 0.0)+ne*wx*wy
    return pix


# ---------------------------------------------------------------- decays
def vertex_z(mode, rng, geo):
    return {"bulk": rng.uniform(0, geo.thick_um), "front": 0.05, "back": geo.thick_um-0.05}[mode]


def decay_deposits(iso, vtx, rng, geo, u=None):
    """Deposits [(x, y, z, dE)] of one decay at vtx (um). Alphas are handled by alpha_pixels().
    u: optional spectrum quantile of the (main) beta, for stratified library builds."""
    deps = []
    surf = vtx[2] < 1 or vtx[2] > geo.thick_um-1

    def electron(T):
        d, _ = track(T, vtx, rng, geo); deps.extend(d)

    def local(E):
        if (not surf) or rng.random() < 0.5:
            deps.append((vtx[0], vtx[1], min(max(vtx[2], 0.1), geo.thick_um-0.1), E))
    if iso in ("Si32", "P32", "Bi210"):
        electron(sample_T(iso, rng, u))
    elif iso == "H3":
        local(sample_T("H3", rng))                        # range < 1 um: point-like
    elif iso == "Pb210":
        if rng.random() < 0.16:
            electron(sample_T("Pb210_gs", rng, u))
        else:
            electron(sample_T("Pb210_ex", rng, u))
            if rng.random() < 0.80/0.84:
                if rng.random() < 0.75:
                    electron(0.0302); local(0.0163)
                else:
                    electron(0.0433); local(0.0032)
    elif iso.startswith("e-:"):                           # e-:<MeV>  background electron of fixed energy
        electron(float(iso[3:]))
    else:
        raise ValueError(iso)
    return deps


def _bin_weights(mu, s, w):
    """Fraction of a Gaussian (mean mu, sigma s, physical pixels) in bins of w pixels: {bin: fraction}."""
    b0, b1 = int(np.floor((mu-4*s)/w)), int(np.floor((mu+4*s)/w))
    return {b: 0.5*(erf(((b+1)*w-mu)/(s*sqrt(2)))-erf((b*w-mu)/(s*sqrt(2)))) for b in range(b0, b1+1)}


def alpha_pixels(E_MeV, x_px, y_px, mode, rng, geo, npbin=1, nsbin=1):
    """Alpha charge cloud (DAMIC 2015 sec. 3.1): bulk/back -> round plasma blob (sigma 3.5 px); front -> vertical bloom
    (sigma_x 0.7 px, sigma_y 12 px), integrated over row bins (npbin) and column bins (nsbin). Alphas emitted outward from
    a surface deposit nothing (handled by the caller)."""
    ne = E_MeV*1e6/EV_PER_E
    sx, sy = (3.5, 3.5) if mode != "front" else (0.5, 12.0)   # front bloom tuned to 1,047 real saturated 1x1 alphas
    wy = _bin_weights(y_px, sy, npbin); wx = _bin_weights(x_px, sx, nsbin)
    return {(r, c): ne*a*b for r, a in wy.items() for c, b in wx.items() if ne*a*b > 0.5}


def saturate(pix, plateau_e, spill="row", keep=None, max_iter=20000):
    """Readout saturation. Unbinned readout (spill=None): the ADC clips and the excess is lost (real 1x1 single-skip
    alphas: measured 1.6-4.7 MeV, blooming is part of the cloud shape). spill='col' is kept as an option.
    spill='row' (binned readout, as in LBC): charge above plateau_e flows to the neighbouring
    pixels of the same row (serial register), losing (1 - keep) per step, until no pixel exceeds the plateau; then
    the ADC clips at the plateau.
    spill=None: clip only."""
    if plateau_e is None:
        return pix
    keep = KEEP if keep is None else keep
    if spill not in ("row", "col"):
        return {k: min(v, plateau_e) for k, v in pix.items()}
    if spill == "col":                               # option: blooming along the column
        t = saturate({(c, r): v for (r, c), v in pix.items()}, plateau_e, "row", keep, max_iter)
        return {(r, c): v for (c, r), v in t.items()}
    # binned readout: the overflow flows along the serial register (row) and, a little (FV), into the neighbouring row
    # bins, losing (1 - keep) per step; tuned to the 31 LBC alphas (5.3 MeV -> 3.9 MeV, ~55-65 columns, 1-3 rows)
    if not pix:
        return pix
    rs = [r for r, _ in pix]; cs = [c for _, c in pix]; tot = sum(pix.values())
    pad = int(tot/plateau_e)+3
    r0, c0 = min(rs)-3, min(cs)-pad
    x = np.zeros((max(rs)-r0+4, max(cs)-c0+pad+1))
    for (r, c), v in pix.items():
        x[r-r0, c-c0] = v
    fv = FV
    for _ in range(max_iter):
        ex = np.clip(x-plateau_e, 0, None)
        if ex.max() <= 1e-6*plateau_e:
            break
        x -= ex; h = keep*ex
        x[:, :-1] += h[:, 1:]*(1-fv)/2; x[:, 1:] += h[:, :-1]*(1-fv)/2
        x[:-1, :] += h[1:, :]*fv/2; x[1:, :] += h[:-1, :]*fv/2
    rr, cc = np.nonzero(x > 0)
    return {(int(r)+r0, int(c)+c0): float(min(x[r, c], plateau_e)) for r, c in zip(rr, cc)}


# ---------------------------------------------------------------- track library
class TrackLibrary:
    """Decays generated once (vertex at x = y = 0 in physical pixels, z by mode) and placed anywhere later.
    entries[(iso, mode)] = list of arrays (dy_phys, dx, electrons)."""

    def __init__(self, geo=None, seed=1):
        self.geo = geo or Geometry(); self.rng = np.random.default_rng(seed); self.entries = {}

    def build(self, iso, mode="bulk", n=500, response="own", stratified=False):
        """response: 'own' (this module's diffusion/pixelisation) or 'pysim' (pysimdamicm, sequences/pysim_bridge.py).
        stratified: beta energies drawn one per spectrum quantile interval ((k + U)/n, shuffled), so the library's energy
        distribution follows the spectrum to ~1/n instead of the 1/sqrt(n) of independent draws."""
        out = []
        us = (self.rng.permutation(n)+self.rng.random(n))/n if stratified else [None]*n
        for k in range(n):
            vx, vy = 0.5*self.geo.pix_um, self.rng.uniform(0, self.geo.pix_um)
            deps = decay_deposits(iso, (vx, vy, vertex_z(mode, self.rng, self.geo)), self.rng, self.geo, u=us[k])
            if response == "pysim":
                from . import pysim_bridge
                pix = pysim_bridge.pixels(deps, self.geo, seed=int(self.rng.integers(2**31)))
            else:
                pix = pixelize(deps, self.geo, 1)
            out.append(np.array([(r, c, q) for (r, c), q in pix.items()], np.float32).reshape(-1, 3))
        self.entries[(iso, mode)] = out
        return self

    def place(self, iso, mode, x_px, y_px, npbin=1, rng=None, nsbin=1):
        """Pixels {(row_bin, col_bin): e-} of a random library decay with its vertex at physical (x_px, y_px)."""
        rng = rng or self.rng
        lib = self.entries[(iso, mode)]; a = lib[int(rng.integers(len(lib)))]
        if len(a) == 0:
            return {}
        flip = rng.random() < 0.5
        dy = a[:, 0] if not rng.random() < 0.5 else -a[:, 0]
        dx = a[:, 1] if not flip else -a[:, 1]
        rows = ((np.floor(y_px)+dy)//npbin).astype(int); cols = ((np.floor(x_px)+dx)//nsbin).astype(int)
        pix = {}
        for r, c, q in zip(rows, cols, a[:, 2]):
            pix[(int(r), int(c))] = pix.get((int(r), int(c)), 0.0)+float(q)
        return pix

    def save(self, path):
        import pickle
        pickle.dump(dict(geo=self.geo, entries=self.entries), open(path, "wb"))

    @classmethod
    def load(cls, path):
        import pickle
        d = pickle.load(open(path, "rb")); lib = cls(d["geo"]); lib.entries = d["entries"]; return lib
