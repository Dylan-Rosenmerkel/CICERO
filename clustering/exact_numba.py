"""Numba versions of numpy.interp and scipy.special.ndtr that return the SAME bits as the library calls, for the
compiled A_GMX kernels in gmx.py (results must not change when a step moves from numpy to numba).

Why this is not automatic: the C code of numpy's interp and of scipy's cephes ndtr is compiled with floating-point
contraction on some platforms (e.g. clang on arm64 macOS): a * b + c is rounded once (fused multiply-add, FMA)
instead of twice. A plain numba port then differs by 1 ulp in a few % of the values. The functions here take a flag
`fused` (llvm.fma or the plain expression), and INTERP_FMA / NDTR_FMA are found at import by comparing both variants
with the library on test values. They are None when neither variant reproduces the library (callers then keep the
numpy / scipy code).

Compiled on first use and cached on disk (numba cache=True). erf / erfc are written without mutual recursion
(recursive functions break numba's disk cache).
"""
import math

import numpy as np
import numba as nb
from numba import types as _nbt
from numba.extending import intrinsic
from llvmlite import ir as _ir


@intrinsic
def fma(typingctx, a, b, c):
    """a * b + c with one rounding (llvm.fma.f64)"""
    sig = _nbt.float64(_nbt.float64, _nbt.float64, _nbt.float64)

    def codegen(context, builder, signature, args):
        dt = _ir.DoubleType()
        fn = builder.module.declare_intrinsic("llvm.fma", [dt], _ir.FunctionType(dt, [dt, dt, dt]))
        return builder.call(fn, args)
    return sig, codegen


@nb.njit(cache=True, inline="always")
def interp(x, xp, fp, left, right, fused):
    """numpy.interp for one value (numpy compiled_base.c: the rightmost j with xp[j] <= x, the same slope expression)"""
    n = xp.size
    if x < xp[0]:
        return left
    if x > xp[n - 1]:
        return right
    j = np.searchsorted(xp, x, side="right") - 1
    if j >= n - 1:
        return fp[n - 1]
    if xp[j] == x:
        return fp[j]
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    r = fma(slope, x - xp[j], fp[j]) if fused else slope * (x - xp[j]) + fp[j]
    if np.isnan(r):
        r = fma(slope, x - xp[j + 1], fp[j + 1]) if fused else slope * (x - xp[j + 1]) + fp[j + 1]
        if np.isnan(r) and fp[j] == fp[j + 1]:
            r = fp[j]
    return r


# cephes ndtr.c coefficients (scipy.special.ndtr)
_P = np.array([2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0, 4.86371970985681366614E1,
               1.96520832956077098242E2, 5.26445194995477358631E2, 9.34528527171957607540E2, 1.02755188689515710272E3,
               5.57535335369399327526E2])
_Q = np.array([1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2, 9.75708501743205489753E2,
               1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3, 5.57535340817727675546E2])
_R = np.array([5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0, 6.16021097993053585195E0,
               7.40974269950448939160E0, 2.97886665372100240670E0])
_S = np.array([2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1, 1.70814450747565897222E1,
               9.60896809063285878198E0, 3.36907645100081516050E0])
_T = np.array([9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3, 7.00332514112805075473E3,
               5.55923013010394962768E4])
_U = np.array([3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3, 2.26290000613890934246E4,
               4.92673942608635921086E4])
_MAXLOG = 7.09782712893383996843E2


@nb.njit(cache=True, inline="always")
def _polevl(x, c, fused):
    a = c[0]
    for i in range(1, c.size):
        a = fma(a, x, c[i]) if fused else a * x + c[i]
    return a


@nb.njit(cache=True, inline="always")
def _p1evl(x, c, fused):
    a = x + c[0]
    for i in range(1, c.size):
        a = fma(a, x, c[i]) if fused else a * x + c[i]
    return a


@nb.njit(cache=True, inline="always")
def _erf_small(x, fused):           # cephes erf for |x| <= 1
    z = x * x
    return x * _polevl(z, _T, fused) / _p1evl(z, _U, fused)


@nb.njit(cache=True, inline="always")
def _erfc_large(a, fused):          # cephes erfc for |a| >= 1
    x = -a if a < 0.0 else a
    z = -a * a
    if z < -_MAXLOG:
        return 2.0 if a < 0 else 0.0
    z = math.exp(z)
    if x < 8.0:
        p = _polevl(x, _P, fused); q = _p1evl(x, _Q, fused)
    else:
        p = _polevl(x, _R, fused); q = _p1evl(x, _S, fused)
    y = (z * p) / q
    if a < 0:
        y = 2.0 - y
    return y


@nb.njit(cache=True)
def ndtr(a, fused):
    """scipy.special.ndtr (standard normal CDF, cephes)"""
    x = a * 0.70710678118654752440
    z = abs(x)
    if z < 0.70710678118654752440:
        return 0.5 + 0.5 * (1.0 - _erfc_large(x, fused) if abs(x) > 1.0 else _erf_small(x, fused))
    y = 0.5 * (1.0 - _erf_small(z, fused) if z < 1.0 else _erfc_large(z, fused))
    return 1.0 - y if x > 0 else y


@nb.njit(cache=True)
def _ndtr_vec(x, fused):
    o = np.empty(x.size)
    for i in range(x.size):
        o[i] = ndtr(x[i], fused)
    return o


@nb.njit(cache=True)
def _interp_vec(x, xp, fp, fused):
    o = np.empty(x.size)
    for i in range(x.size):
        o[i] = interp(x[i], xp, fp, fp[0], fp[-1], fused)
    return o


def _detect():
    """(INTERP_FMA, NDTR_FMA): which variant reproduces the library on test values (None: neither)"""
    from scipy.special import ndtr as sp_ndtr
    rng = np.random.default_rng(0)
    xp = np.sort(rng.random(64)); fp = rng.random(64); x = rng.uniform(xp[0], xp[-1], 20000)
    ref = np.interp(x, xp, fp)
    interp_fma = next((f for f in (True, False) if np.array_equal(_interp_vec(x, xp, fp, f), ref)), None)
    xs = np.r_[np.linspace(-40.0, 40.0, 80001), rng.normal(0.0, 3.0, 100000)]
    ref = sp_ndtr(xs)
    ndtr_fma = next((f for f in (True, False) if np.array_equal(_ndtr_vec(xs, f), ref)), None)
    return interp_fma, ndtr_fma


INTERP_FMA, NDTR_FMA = _detect()
