"""Independent detector response from pysimdamicm (WADERs) for the track library: our electron transport gives the
deposits (x, y, z, E); pysimdamicm's Diffusion (gauss model with Fano fluctuations and charge-dependent widening) and
PixelizeSignal make the physical pixels. On-chip binning is applied afterwards by summing pixels (exact for binning
before readout). Used for cross-model closure: data simulated with this response, efficiencies from the tool's own."""
import numpy as np
import pandas as pd

_U = None


def _units(geo):
    global _U
    if _U is None:
        from pysimdamicm.utils.units import Units
        _U = Units()
        for k, v in dict(ccd_shape=(geo.nrow, geo.ncol), ccd_pixel_size_x=geo.pix_um*1e-3, ccd_pixel_size_y=geo.pix_um*1e-3,
                         ccd_thickness=geo.thick_um*1e-3, e2eV=3.74, invert_ccd_z_values=0).items():
            setattr(_U, k, v)
    return _U


def pixels(deps, geo, seed=None):
    """Deposits [(x_um, y_um, z_um, dE_MeV)] -> {(row, col): electrons} in physical pixels (pysimdamicm response)."""
    from pysimdamicm.io.data_formats import G4HitCollection
    from pysimdamicm.processes.detector_response import Diffusion, PixelizeSignal
    u = _units(geo)
    deps = [d for d in deps if 0 <= d[2] <= geo.thick_um and d[3] > 0]
    if not deps:
        return {}
    if seed is not None:
        np.random.seed(seed)
    S = lambda a: pd.Series(np.asarray(a, float))
    # shift into the CCD (pysimdamicm needs positive coordinates); shifted back below
    ox, oy = 3000*geo.pix_um, 700*geo.pix_um
    h = G4HitCollection((1, 1), S([d[0]+ox for d in deps])*1e-3*u.mm, S([d[1]+oy for d in deps])*1e-3*u.mm,
                        S([d[2] for d in deps])*1e-3*u.mm, S([d[3]*1e6 for d in deps])*u.eV,
                        S(np.full(len(deps), 11)), S(np.zeros(len(deps))))
    d = Diffusion(); d.A = geo.A_um2*1e-6; d.B = geo.B_um*1e3        # geometry's diffusion constants (mm^2, 1/mm)
    d.execute_process(h); PixelizeSignal().execute_process(h)
    if getattr(h, "killed", False) or not hasattr(h, "x_pixel"):
        return {}
    q = np.asarray(h.Edep_pixel, float)/3.74                      # eV -> electrons
    r = np.asarray(h.y_pixel, int)-700; c = np.asarray(h.x_pixel, int)-3000
    out = {}
    for rr, cc, qq in zip(r, c, q):
        out[(int(rr), int(cc))] = out.get((int(rr), int(cc)), 0.0)+float(qq)
    return out
