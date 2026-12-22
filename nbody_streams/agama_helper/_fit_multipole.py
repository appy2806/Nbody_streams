"""
agama_helper._fit_multipole
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Agama's Multipole-from-particles fit with the particle work on the GPU.

:func:`fit_multipole_gpu` reproduces
``agama.Potential(type='Multipole', particles=(pos, mass), ...)`` and returns
the result as a :class:`~nbody_streams.agama_helper.MultipoleCoefs`.  It is a
port of ``Multipole::create(particles, ...)`` and of everything that routine
depends on (``potential_multipole.cpp``, ``math_spline.cpp``,
``math_sphharm.cpp``, ``math_core.cpp`` of Agama 1.0):

1. radial grid                        ``chooseGridRadii`` + ``createExpGrid``
2. l = 0   penalised log-density      ``splineLogDensity<3>``, smoothing chosen
                                      by cross-validation (``findMin``)
3. l > 0   penalised smoothing spline ``SplineApprox::fit`` at a fixed number of
                                      equivalent degrees of freedom
4. density harmonics -> Phi, dPhi/dr  ``DensitySphericalHarmonic`` +
                                      ``computePotentialCoefsFromSource``

The particles enter steps 2 and 3 only through weighted sums of B-spline basis
functions.  Those sums are the only work that scales with the number of
particles; they run on the GPU (``_multipole_fit_kernel.cu``).  The rest is
dense algebra on ``gridSizeR`` unknowns and stays on the CPU.

Not reproduced bit for bit
--------------------------
* Agama solves for the l = 0 amplitudes at each trial smoothing parameter with
  MINPACK's hybrid method, stopping at ``|gradient| < 1e-8``; this module uses
  a damped Newton iteration converged to rounding.  The cross-validation scores
  of the two agree to ~1e-10, which is as well as Agama's own are determined.
  Near its optimum the score is flat to that level, so the two searches can
  settle on smoothing parameters that differ by up to ~1e-3 (relative); the
  coefficients then differ by up to ~1e-5 of the l = 0 term, usually ~1e-9.
* Where Agama's solver fails to converge at a trial smoothing parameter (seen
  with empty radial shells and with a few tens of particles) its search takes
  a path that cannot be followed; the results then agree to ~1e-3 in the worst
  case tried, and with very few particles need not agree at all.
* Agama locates the smoothing parameter of the l > 0 terms only to 1e-4 of a
  scaled variable, and where that search stops depends on the numbers it runs
  on: the masses in Agama's internal units.  The search here runs on the same
  numbers for G = ``agama.G`` (Agama after ``setUnits(mass=1, length=1,
  velocity=1)``) and for G = 1 (Agama without units).  In any other unit
  system the two searches stop at slightly different places and the l > 0
  terms differ by ~1e-9 of the l = 0 term, more for masses many orders of
  magnitude away from those of a galaxy.
* Sums over particles are accumulated in a different order, with the basis
  functions evaluated as one cubic per grid segment rather than by recursion.
* The fitted l = 0 density is carried as its logarithm all the way to the
  Poisson solver, so it cannot underflow to zero in an empty shell.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dposv, dpotrf, dpotrs

from .._constants import G_DEFAULT
from ._cupy import cp, require_cupy
from ._coefs import MultipoleCoefs

__all__ = ["fit_multipole_gpu"]

#: ``agama.G`` for (Msun, kpc, km/s), the units ``agama_helper`` sets at import.
G_AGAMA = G_DEFAULT


def _agama_mass_unit(G: float) -> float:
    """Factor from the caller's masses to the ones Agama computes with.

    Agama's Python interface works in units with G = 1, a length of 2.7183 kpc
    and a time of 3.1416 Myr (``interface_python.cpp``, ``units.h``), unless no
    units were set, in which case it takes the numbers as they are (G = 1).
    Lengths are assumed to be in kpc and velocities in km/s whenever G != 1.
    """
    if G == 1.0:
        return 1.0
    pc, msun, year, grav = 3.0856775815e18, 1.988409871e33, 60 * 60 * 24 * 365.25, 6.6743e-8
    length, time = 2.7183 * (1e3 * pc), 3.1416 * (1e6 * year)
    return msun / (length * length * length / time / time / grav) * (G / G_AGAMA)

_FIT_KERNEL_FILE = Path(__file__).parent / "_multipole_fit_kernel.cu"
_FIT_MODULES: dict = {}     # compiled kernels, by (harmonic capacity, single precision)

_RADIAL = 32                # radial sums at the start of every kernel output row
_MIN_CHUNK = 64             # particles per GPU thread, at least
_MAX_THREADS = 12288        # GPU threads of the accumulation kernel, at most
_MAX_OUT_BYTES = 64 << 20   # size of the table of per-chunk sums, at most
_DBL_EPSILON = 2.220446049250313e-16
_SQRT_DBL_EPSILON = 1.4901161193847656e-08
_MAXITER = 64               # math_core.cpp


# ---------------------------------------------------------------------------
# symmetry and harmonic bookkeeping (coord.h, math_sphharm.cpp)
# ---------------------------------------------------------------------------

_ST_XREFL, _ST_YREFL, _ST_ZREFL, _ST_REFL, _ST_ZROT, _ST_ROT = 1, 2, 4, 8, 16, 32
_ST_BISYMMETRIC = _ST_ZREFL | _ST_REFL
_ST_TRIAXIAL = _ST_XREFL | _ST_YREFL | _ST_ZREFL | _ST_REFL
_ST_AXISYMMETRIC = _ST_TRIAXIAL | _ST_ZROT
_ST_SPHERICAL = _ST_AXISYMMETRIC | _ST_ROT
_ST_UNKNOWN = 64

_SYM_BY_LETTER = {"s": _ST_SPHERICAL, "a": _ST_AXISYMMETRIC, "t": _ST_TRIAXIAL,
                  "b": _ST_BISYMMETRIC, "r": _ST_REFL, "n": 0}
_SYM_NAMES = {0: "None", _ST_REFL: "Reflection", _ST_BISYMMETRIC: "Bisymmetric",
              _ST_TRIAXIAL: "Triaxial", _ST_AXISYMMETRIC: "Axisymmetric",
              _ST_SPHERICAL: "Spherical"}


def _has(sym: int, flag: int) -> bool:
    return (sym & flag) == flag


def _parse_symmetry(symmetry) -> int:
    """``getSymmetryTypeByName``: first letter of a name, or a numeric code 0-63."""
    if symmetry is None:
        return _ST_UNKNOWN
    if isinstance(symmetry, (int, np.integer)) and not isinstance(symmetry, bool):
        code = int(symmetry)
    else:
        name = str(symmetry)
        if name == "":
            return _ST_UNKNOWN
        if name[0].lower() in _SYM_BY_LETTER:
            return _SYM_BY_LETTER[name[0].lower()]
        try:
            code = int(name)
        except ValueError:
            code = _ST_UNKNOWN
    if code < 0 or code > _ST_SPHERICAL:
        raise ValueError(f"Invalid symmetry type: {symmetry!r}")
    return code


@lru_cache(maxsize=64)
def _harmonic_terms(lmax: int, mmax: int, sym: int) -> tuple[tuple[int, int], ...]:
    """Terms kept by ``SphHarmIndices(lmax, mmax, sym)``, in Agama's order l(l+1)+m."""
    step = 2 if (_has(sym, _ST_ZREFL) or _has(sym, _ST_REFL)) else 1
    if (_has(sym, _ST_XREFL) and _has(sym, _ST_YREFL) and _has(sym, _ST_ZREFL)
            and not _has(sym, _ST_REFL)):
        raise ValueError("SphHarmIndices: invalid symmetry requested")
    if mmax == 0:
        sym |= _ST_ZROT | _ST_XREFL | _ST_YREFL
    if lmax == 0:
        sym |= _ST_ROT | _ST_ZREFL | _ST_REFL
    terms = []
    mmin = 0 if _has(sym, _ST_YREFL) else -mmax
    for m in range(mmin, mmax + 1):
        lmin = abs(m)
        odd = m % 2 != 0
        if _has(sym, _ST_REFL) and odd:
            lmin = abs(m) + 1
        if ((_has(sym, _ST_YREFL) and m < 0)
                or (_has(sym, _ST_XREFL) and ((m < 0) != odd))
                or (_has(sym, _ST_BISYMMETRIC) and odd)):
            continue
        terms.extend((l, m) for l in range(lmin, lmax + 1, step))
    return tuple(sorted(terms, key=lambda t: t[0] * (t[0] + 1) + t[1]))


def _symmetry_of_terms(terms) -> int:
    """``getIndicesFromCoefs``: the symmetry implied by a set of non-zero terms."""
    sym = _ST_SPHERICAL
    for l, m in terms:
        if l % 2 == 1:
            sym &= ~_ST_REFL
        if m < 0:
            sym &= ~_ST_YREFL
        if (l + m) % 2 == 1:
            sym &= ~_ST_ZREFL
        if (m < 0) != (m % 2 != 0):
            sym &= ~_ST_XREFL
        if m != 0:
            sym &= ~_ST_ZROT
        if l > 0:
            sym &= ~_ST_ROT
    return sym


@lru_cache(maxsize=64)
def _harmonic_tables(terms, lmax: int, mmax: int):
    """Column maps and Legendre recurrence coefficients for the kernel.

    All tables are indexed ``[m * (lmax + 1) + l]``.  ``Q_l^m`` is the factor
    that multiplies ``cos(m phi)`` / ``sin(m phi)`` in Agama's
    ``computeSphericalHarmonicsFromParticles``: ``2 sqrt(pi)`` (times
    ``sqrt(2)`` for m > 0) times the normalised associated Legendre function,
    Condon-Shortley phase included.
    """
    col = {t: i - 1 for i, t in enumerate(terms)}        # (0, 0) is not in Z
    n = (mmax + 1) * (lmax + 1)
    colc = np.full(n, -1, dtype=np.int32)
    cols = np.full(n, -1, dtype=np.int32)
    rec_a = np.zeros(n)
    rec_b = np.zeros(n)
    pref = np.ones(mmax + 1)                             # Q_m^m = pref[m] sin(theta)^m
    for m in range(mmax + 1):
        if m == 1:
            pref[m] = -math.sqrt(3.0)                    # includes the sqrt(2) of m > 0
        elif m > 1:
            pref[m] = -math.sqrt((2 * m + 1) / (2.0 * m)) * pref[m - 1]
        for l in range(m, lmax + 1):
            i = m * (lmax + 1) + l
            if l > 0:
                colc[i] = col.get((l, m), -1)
                if m > 0:
                    cols[i] = col.get((l, -m), -1)
            if l > m:
                rec_a[i] = math.sqrt((4.0 * l * l - 1) / (l * l - m * m))
                rec_b[i] = math.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1) ** 2 - 1))
    orders = np.array(sorted({abs(m) for l, m in terms if l > 0}), dtype=np.int32)
    # one buffer per element type, so that each takes a single upload:
    # (colc, cols, orders), (rec_a, rec_b, pref), number of orders
    return (np.concatenate([colc, cols, orders]).astype(np.int32),
            np.concatenate([rec_a, rec_b, pref]), len(orders))


# ---------------------------------------------------------------------------
# 1d root finder and minimiser (math_core.cpp)
# ---------------------------------------------------------------------------

def _find_root(fnc, xlower: float, xupper: float, reltol: float) -> float:
    """``math::findRoot`` for a function without derivatives (Brent's method
    with Agama's stopping rule and final secant step)."""
    a, b = xlower, xupper
    fa, fb = fnc(a), fnc(b)
    if (fa < 0 and fb < 0) or (fa > 0 and fb > 0) or not math.isfinite(fa + fb):
        return math.nan
    if fa == 0:
        return 0.5 * (a + b) if fb == 0 else a
    if fb == 0:
        return b
    c, fc = a, fa
    d = e = b - c
    if abs(fc) < abs(fb):
        a, b, c = b, c, b
        fa, fb, fc = fb, fc, fb
    abstol = abs(xlower - xupper) * reltol
    for _ in range(_MAXITER):
        tol = 0.5 * _DBL_EPSILON * abs(b)
        m = 0.5 * (c - b)
        if fb == 0 or abs(m) <= tol:
            return b
        if abs(e) < tol or abs(fa) <= abs(fb):
            d = e = m
        else:
            s = fb / fa
            if a == c:
                p = 2 * m * s
                q = 1 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2 * m * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            else:
                p = -p
            if 2 * p < min(3 * m * q - abs(tol * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = e = m
        a, fa = b, fb
        b += d if abs(d) > tol else (tol if m > 0 else -tol)
        fb = fnc(b)
        if not math.isfinite(fb):
            return math.nan
        if (fb < 0 and fc < 0) or (fb > 0 and fc > 0):
            c, fc = a, fa
            d = e = b - c
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        if abs(b - c) <= abstol:
            offset = fb * (b - c) / (fc - fb)
            if (0 < offset < c - b) or (c - b < offset < 0):
                b += offset
            return b
    return b


def _min_guess(x1, x2, y1, y2):
    golden = 0.618034
    if y1 < y2:
        return x1 * golden + x2 * (1 - golden)
    return x2 * golden + x1 * (1 - golden)


def _find_min(fnc, xlower: float, xupper: float, reltol: float) -> float:
    """``math::findMin`` without an initial guess: bracket by golden-section
    shrinking, then GSL's Brent minimiser (``min/brent.c``) until the bracket is
    narrower than ``reltol`` times the original interval."""
    ylower = fnc(xlower)
    yupper = fnc(xupper)
    xinit = _min_guess(xlower, xupper, ylower, yupper)
    yinit = fnc(xinit)
    if not math.isfinite(ylower + yupper + yinit):
        return math.nan
    abstol = reltol * abs(xupper - xlower)
    it = 0
    while ((yinit >= ylower or yinit >= yupper) and it < _MAXITER
           and abs(xlower - xupper) > abstol):
        if ylower < yupper:
            xupper, yupper = xinit, yinit
        else:
            xlower, ylower = xinit, yinit
        xinit = _min_guess(xlower, xupper, ylower, yupper)
        yinit = fnc(xinit)
        if not math.isfinite(yinit):
            return math.nan
        it += 1
    if yinit >= ylower or yinit >= yupper:
        return xlower if ylower < yupper else xupper

    # gsl_min_fminimizer_brent
    golden = 0.3819660
    z, f_z = xinit, yinit
    v = w = xlower + golden * (xupper - xlower)
    f_v = f_w = fnc(v)
    d = e = 0.0
    it = 0
    while it < _MAXITER and abs(xlower - xupper) > abstol:
        it += 1
        x_left, x_right = xlower, xupper
        d, e = e, d                  # sic: brent.c reads the two in swapped order
        w_lower = z - x_left
        w_upper = x_right - z
        tolerance = _SQRT_DBL_EPSILON * abs(z)
        p = q = r = 0.0
        midpoint = 0.5 * (x_left + x_right)
        if abs(e) > tolerance:       # fit a parabola
            r = (z - w) * (f_z - f_v)
            q = (z - v) * (f_z - f_w)
            p = (z - v) * q - (z - w) * r
            q = 2 * (q - r)
            if q > 0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) < abs(0.5 * q * r) and p < q * w_lower and p < q * w_upper:
            t2 = 2 * tolerance
            d = p / q
            u = z + d
            if (u - x_left) < t2 or (x_right - u) < t2:
                d = tolerance if z < midpoint else -tolerance
        else:
            e = (x_right - z) if z < midpoint else -(z - x_left)
            d = golden * e
        if abs(d) >= tolerance:
            u = z + d
        else:
            u = z + (tolerance if d > 0 else -tolerance)
        f_u = fnc(u)
        if math.isnan(f_u):
            return math.nan
        if f_u <= f_z:
            if u < z:
                xupper = z
            else:
                xlower = z
            v, f_v = w, f_w
            w, f_w = z, f_z
            z, f_z = u, f_u
        else:
            if u < z:
                xlower = u
            else:
                xupper = u
            if f_u <= f_w or w == z:
                v, f_v = w, f_w
                w, f_w = u, f_u
            elif f_u <= f_v or v == z or v == w:
                v, f_v = u, f_u
    return z


# ---------------------------------------------------------------------------
# B-splines on the host (math_spline.cpp); the kernel has its own copy
# ---------------------------------------------------------------------------

def _node(grid, i):
    return grid[np.minimum(np.maximum(i, 0), grid.shape[0] - 1)]


def _lin_int(x, grid, i1, i2):
    x1, x2 = _node(grid, i1), _node(grid, i2)
    same = x1 == x2
    return np.where(same, (x == x1) * 1.0, (x - x1) / np.where(same, 1.0, x2 - x1))


def _denom(grid, i1, i2):
    x1, x2 = _node(grid, i1), _node(grid, i2)
    same = x1 == x2
    return np.where(same, 0.0, 1.0 / np.where(same, 1.0, x2 - x1))


def _bspl_values(x, ind, grid, deg):
    """``bsplineValues<deg>``: the deg+1 non-zero B-splines at x (de Boor)."""
    B = [np.zeros_like(x) for _ in range(deg + 1)]
    B[deg] = np.ones_like(x)
    for l in range(1, deg + 1):
        Bip1 = np.zeros_like(x)
        i, j = deg, ind
        for _ in range(l + 1):
            Bi = B[i] * _lin_int(x, grid, j, j + l) + Bip1 * _lin_int(x, grid, j + l + 1, j + 1)
            Bip1 = B[i]
            B[i] = Bi
            i -= 1
            j = j - 1
    return B


def _bspl_derivs(x, ind, grid, deg, order):
    """``bsplineDerivs<deg, order>``."""
    if order == 0:
        return _bspl_values(x, ind, grid, deg)
    B = [np.zeros_like(x)] + _bspl_derivs(x, ind, grid, deg - 1, order - 1)
    out = []
    for i in range(deg + 1):
        j = ind - deg + i
        val = B[i] * _denom(grid, j, j + deg)
        if i < deg:
            val = val + B[i + 1] * _denom(grid, j + deg + 1, j + 1)
        out.append(deg * val)
    return out


def _fold_natural(B, ind, grid):
    """``bsplineNaturalCubic``: fold the four cubic B-splines into the
    natural-cubic basis.  Returns (column of the first value, four values)."""
    size = grid.shape[0]
    B0, B1, B2, B3 = B
    if size == 2:
        return ind, [B0 + 2.0 / 3 * B1 + 1.0 / 3 * B2, B3 + 2.0 / 3 * B2 + 1.0 / 3 * B1,
                     np.zeros_like(B0), np.zeros_like(B0)]
    dx1, dx2 = grid[size - 2] - grid[size - 1], grid[size - 3] - grid[size - 1]
    m = ind == size - 3
    B2, B3 = (np.where(m, dx1 / (dx1 + dx2) * B3 + B2, B2),
              np.where(m, dx2 / (dx1 + dx2) * B3, B3))
    m = ind == size - 2
    B1, B2, B3 = (np.where(m, dx1 / (dx1 + dx2) * B2 + B1, B1),
                  np.where(m, dx2 / (dx1 + dx2) * B2 + B3, B2),
                  np.where(m, 0.0, B3))
    dx1, dx2 = grid[1] - grid[0], grid[2] - grid[0]
    m = ind == 0
    B0, B1, B2, B3 = (np.where(m, dx2 / (dx1 + dx2) * B1 + B0, B0),
                      np.where(m, dx1 / (dx1 + dx2) * B1 + B2, B1),
                      np.where(m, B3, B2), np.where(m, 0.0, B3))
    m = ind == 1
    B1, B0 = np.where(m, dx1 / (dx1 + dx2) * B0 + B1, B1), np.where(m, dx2 / (dx1 + dx2) * B0, B0)
    return np.maximum(ind - 1, 0), [B0, B1, B2, B3]


@lru_cache(maxsize=None)
def _gl(n: int):
    """Gauss-Legendre nodes and weights on [0, 1] (Agama's GLPOINTS / GLWEIGHTS)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _segment_tables(grid):
    """The natural-cubic basis as one cubic per grid segment.

    Segment 0 is x < grid[0], segments 1..nb-1 are the grid intervals, segment
    nb is x > grid[-1]; the basis is continued linearly beyond the grid
    (``bsplineNaturalCubicValues``).  On segment s the four functions that do
    not vanish are columns ``start[s] .. start[s] + 3`` and equal
    ``sum_p poly[s, b, p] u**p`` with ``u = (x - x0[s]) * scale[s]``.
    """
    nb = grid.size
    ind = np.r_[0, np.arange(nb - 1), nb - 2]
    x0 = np.r_[grid[0], grid[:-1], grid[-1]]
    h = np.r_[1.0, np.diff(grid), 1.0]
    poly = np.zeros((nb + 1, 4, 4))
    start = None
    for p, factorial in enumerate((1.0, 1.0, 2.0, 6.0)):
        start, D = _fold_natural(_bspl_derivs(x0, ind, grid, 3, p), ind, grid)
        poly[:, :, p] = np.stack(D, axis=1) * (h ** p / factorial)[:, None]
    poly[[0, -1], :, 2:] = 0.0          # straight lines outside the grid
    return x0, 1.0 / h, poly, start


class _Basis:
    """The natural-cubic basis on one grid in ln r, and everything the fits
    need from it that does not depend on the particles."""

    def __init__(self, grid):
        self.grid = grid
        nb = self.nb = grid.size
        self.x0, self.scale, self.poly, self.start = _segment_tables(grid)
        # node values of a spline = A @ amplitudes
        self.A = self.matrix(np.r_[np.arange(1, nb), nb - 1], np.r_[np.zeros(nb - 1), 1.0])
        self._overlap = {}
        self._logdens = {}
        #: the kernel's double-precision tables for this grid: squared node
        #: radii, then the segment tables
        self.device_tables = np.concatenate(
            [np.exp(grid) ** 2, self.x0, self.scale, self.poly.ravel()])

    def matrix(self, seg, u, order=0):
        """Dense ``(len(u), nb)`` matrix of the basis functions, or of their
        ``order``-th derivative, at the local coordinates *u* of segments *seg*."""
        c = self.poly[seg]
        u = np.asarray(u, dtype=float)[:, None]
        if order == 0:
            v = ((c[..., 3] * u + c[..., 2]) * u + c[..., 1]) * u + c[..., 0]
        elif order == 1:
            v = (3 * c[..., 3] * u + 2 * c[..., 2]) * u + c[..., 1]
        elif order == 2:
            v = 6 * c[..., 3] * u + 2 * c[..., 2]
        else:
            v = 6 * c[..., 3] + 0 * u
        if order:
            v = v * (self.scale[seg] ** order)[:, None]
        out = np.zeros((len(seg), self.nb + 3))
        out[np.arange(len(seg))[:, None], self.start[seg][:, None] + np.arange(4)] = v
        return out[:, :self.nb]

    def quadrature(self, glorder):
        """Gauss-Legendre points in every grid interval: segments, local
        coordinates, weights."""
        gx, gw = _gl(glorder)
        return (np.repeat(np.arange(1, self.nb), glorder), np.tile(gx, self.nb - 1),
                (np.diff(self.grid)[:, None] * gw).ravel())

    def overlap(self, glorder, order):
        """``computeOverlapMatrix<3>``: integrals of products of the
        ``order``-th derivatives of the basis functions."""
        if (glorder, order) not in self._overlap:
            seg, u, w = self.quadrature(glorder)
            M = self.matrix(seg, u, order)
            self._overlap[glorder, order] = M.T @ (w[:, None] * M)
        return self._overlap[glorder, order]

    def logdens_tables(self, glorder):
        """What ``_LogDensityFit`` evaluates its normalisation integral with."""
        if glorder not in self._logdens:
            nb, na = self.nb, self.nb - 1
            seg, u, w = self.quadrature(glorder)
            Bq = self.matrix(seg, u)
            ends = np.array([1, nb - 1]), np.array([0.0, 1.0])
            Be, De = self.matrix(*ends)[:, :na], self.matrix(*ends, order=1)[:, :na]
            E = np.ascontiguousarray(np.stack([Be[0], De[0], Be[1], De[1]]))
            # the Hessian of a tail integral is a combination of these matrices
            T2 = np.stack([m.ravel() for b, e in ((Be[0], De[0]), (Be[1], De[1]))
                           for m in (np.outer(b, b), np.outer(b, e) + np.outer(e, b),
                                     np.outer(e, e))])
            self._logdens[glorder] = dict(
                wq=w, Bq=np.ascontiguousarray(Bq[:, :na]), BqT=np.ascontiguousarray(Bq[:, :na].T),
                E=E, T2=T2, fake=np.tile(_gl(glorder)[1], nb - 1) @ Bq)
        return self._logdens[glorder]


_BASES: dict = {}


def _basis_for(grid) -> _Basis:
    """The basis of a grid; the last few grids are remembered, so repeated fits
    on one explicit grid set it up once."""
    key = grid.tobytes()
    basis = _BASES.get(key)
    if basis is None:
        if len(_BASES) >= 8:
            _BASES.pop(next(iter(_BASES)))
        basis = _BASES[key] = _Basis(grid)
    return basis


# ---------------------------------------------------------------------------
# l = 0: penalised log-density estimate (splineLogDensity<3>)
# ---------------------------------------------------------------------------

class _LogDensityFit:
    """``SplineLogDensityFitter<3>`` with both tails infinite and a penalty on
    the third derivative, plus the cross-validated search for the smoothing
    parameter (``SplineLogDensityLambdaFinder`` driven by ``findMin``).

    Parameters
    ----------
    basis : the :class:`_Basis` of the grid in ln r
    V, W : (nb,) sums of w B_k and w^2 B_k, weights normalised to unit total
    BTB : (nb, nb) sum of w^2 B_k B_l, same normalisation
    n_used : number of particles with non-zero weight
    avgx, avgx2 : weighted mean of x and of x^2
    min_weight : smallest non-zero normalised weight
    """

    GLORDER = 8
    MIN_SCALED_LAMBDA = 0.12422966      # lambda = 1000
    MAX_SCALED_LAMBDA = 0.971884607     # lambda = 1e-15
    EPS_LAMBDA = 1e-4
    EPS_AMPL = 1e-8
    MAX_NUM_ITER = 100

    def __init__(self, basis, V, W, BTB, n_used, avgx, avgx2, min_weight):
        grid = basis.grid
        nb = self.nb = basis.nb
        na = self.na = nb - 1
        if nb < 3:
            raise ValueError(
                "splineLogDensity: grid size should be at least 3 when extrapolating "
                "beyond both endpoints of the interval")
        xmin, xmax = grid[0], grid[-1]
        tables = basis.logdens_tables(self.GLORDER)
        self.wq, self.Bq, self.BqT = tables["wq"], tables["Bq"], tables["BqT"]
        self.E, self.T2, self.A = tables["E"], tables["T2"], basis.A

        self.sumw = 1.0
        V = np.array(V, dtype=float)
        #: True when a basis function received no particles at all
        self.singular = bool(np.any(V == 0))
        if self.singular:
            # fake contributions from min_weight spread uniformly over every segment
            fake = min_weight / (nb - 1)
            V += fake * tables["fake"]
            self.sumw += fake * (nb - 1)
        self.V = V[:na].copy()
        self.Vs = self.V / self.sumw
        # FO_PENALTY_3RD_DERIV, made independent of the extent of the grid
        self.R = basis.overlap(1, 3)[:na, :na] * ((xmax - xmin) ** 5 / n_used / nb)
        self.Rs = self.R / self.sumw
        self.rhs = np.asfortranarray(np.column_stack([BTB[:na, :na], W[:na]]))

        # Gaussian initial guess, declining at both ends, last amplitude fixed at 0
        dispx = max(avgx2 - avgx ** 2, 0.01 * (xmax - xmin) ** 2)
        a = -0.5 * (grid - min(max(avgx, xmin), xmax)) ** 2 / dispx
        a[0] = min(a[0], a[1] - (grid[1] - grid[0]))
        a[-1] = min(a[-1], a[-2] - (grid[-1] - grid[-2]))
        self.ampl = (a - a[-1])[:-1].copy()
        self.lam = 0.0
        self.best = -math.inf
        self.history = []               # (lambda, CV score, converged) per evaluation
        self._solved = []               # (ln lambda, amplitudes) of converged fits

    _FAILED = (math.inf, None, None, math.inf, None)

    def _eval(self, a, lam, need=2):
        """The function Agama's ``evalDeriv`` differentiates, (-ln L + penalty) / sumw.

        Returns ``(f, gradient, Hessian, ln G0, d ln G0 / dA)`` with
        G0 = int exp(Q(x)) dx over the whole real line; f is inf where a tail
        of Q rises.  ``need`` = 0 skips the derivatives.
        """
        offset = float(a.max())
        if not offset > 0:
            offset = 0.0
        val = np.exp(self.Bq @ a - offset)
        val *= self.wq
        e0, d0, e1, d1 = (self.E @ a).tolist()      # Q and dQ/dx at both ends
        if not (d0 > 0 and d1 < 0):
            return self._FAILED
        try:
            t0 = math.exp(e0 - offset) / d0         # the integrals over the two tails
            t1 = -math.exp(e1 - offset) / d1
        except OverflowError:
            return self._FAILED
        I0 = float(val.sum()) + t0 + t1
        if not (I0 > 0 and math.isfinite(I0)):
            return self._FAILED
        lg = math.log(I0) + offset
        Ra = self.Rs @ a
        f = lg - float(self.Vs @ a) + lam * float(a @ Ra)
        if not need:
            return f, None, None, lg, None
        d = self.BqT @ val
        d += np.array([t0, -t0 / d0, t1, -t1 / d1]) @ self.E
        d /= I0
        g = d - self.Vs
        g += (2 * lam) * Ra
        H = (self.BqT * val) @ self.Bq
        H += (np.array([t0, -t0 / d0, 2 * t0 / d0 ** 2, t1, -t1 / d1, 2 * t1 / d1 ** 2])
              @ self.T2).reshape(H.shape)
        H /= I0
        H -= d[:, None] * d
        H += (2 * lam) * self.Rs
        return f, g, H, lg, d

    def _solve(self, a0, lam):
        """Amplitudes with zero gradient at smoothing *lam*: damped Newton on a
        convex function.  Returns (amplitudes, max |gradient|, last evaluation)."""
        a = a0
        cur = self._eval(a, lam)
        if not math.isfinite(cur[0]):
            return a0, math.inf, None
        gmax = max(float(cur[1].max()), -float(cur[1].min()))
        polished = False
        for _ in range(self.MAX_NUM_ITER):
            if gmax <= 1e-13 or polished:
                break
            polished = gmax <= self.EPS_AMPL          # one more step, then stop
            f, g, H = cur[:3]
            _, step, info = dposv(H, g)
            if info != 0:
                break
            slope = -float(g @ step)
            if not (math.isfinite(slope) and slope < 0):
                break
            t = 1.0
            while True:
                an = a - t * step
                new = self._eval(an, lam)
                if math.isfinite(new[0]):
                    gnmax = max(float(new[1].max()), -float(new[1].min()))
                    if new[0] <= f + 1e-4 * t * slope or gnmax < gmax:
                        break
                t *= 0.5
                if t < 1e-10:
                    return a, gmax, cur
            a, cur, gmax = an, new, gnmax
        return a, gmax, cur

    def _log_likelihood_cv(self, a, lam, cur):
        """``logLcv``: ln L - tr(H^-1 B^T B) + (d ln G0 / dA) H^-1 W, from the
        evaluation *cur* at the amplitudes *a*."""
        if cur is None:
            return -math.inf
        H, lg, d = cur[2:]
        val = self.sumw * (math.log(self.sumw) - lg) + float(self.V @ a)
        chol, info = dpotrf(self.sumw * H, lower=1)   # = sumw d2(ln G0) + 2 lambda R
        if info != 0:
            return val - 1e10
        sol, _ = dpotrs(chol, self.rhs, lower=1)
        add = -float(np.trace(sol[:, :-1])) + float(d @ sol[:, -1])
        return val + min(add, 0.0)

    def _evaluate(self, scaled_lambda):
        """``SplineLogDensityLambdaFinder::value``: fit at one smoothing
        parameter, remember the best cross-validation score so far."""
        loglam = 1.0 / scaled_lambda - 1.0 / (1.0 - scaled_lambda)
        lam = math.exp(loglam)
        # the solution is unique, so the starting point only affects the cost
        start = self.ampl
        if self._solved:
            start = min(self._solved, key=lambda s: abs(s[0] - loglam))[1]
        a, gmax, cur = self._solve(start, lam)
        converged = gmax <= self.EPS_AMPL
        cv = self._log_likelihood_cv(a, lam, cur)
        self.history.append((lam, cv, converged))
        if converged:
            self._solved.append((loglam, a))
            if self.best < cv:
                self.best, self.ampl, self.lam = cv, a, lam
        return -cv

    def fit(self, total_weight, lam=None):
        """Values of ln(dM / d ln r) at the grid nodes, with the smoothing
        parameter chosen by cross-validation, or fixed at *lam* if given."""
        if lam is None:
            _find_min(self._evaluate, self.MIN_SCALED_LAMBDA, self.MAX_SCALED_LAMBDA,
                      self.EPS_LAMBDA)
        else:
            # walk in from a smoother fit, along whichever route gets there
            first, gmax = self.ampl, math.inf
            for route in ((1e3, lam), (lam * 1e6, lam * 1e3, lam), (lam,)):
                if gmax <= self.EPS_AMPL:
                    break
                a = first
                for step in route:
                    a, gmax, cur = self._solve(a, step)
            self.ampl, self.lam = a, lam
            self.history.append((lam, self._log_likelihood_cv(a, lam, cur),
                                 gmax <= self.EPS_AMPL))
        const = math.log(total_weight) - self._eval(self.ampl, 0.0, need=0)[3]
        return self.A @ (np.append(self.ampl, 0.0) + const)


# ---------------------------------------------------------------------------
# l > 0: penalised smoothing splines (SplineApprox)
# ---------------------------------------------------------------------------

class _SplineApproxFit:
    """``SplineApprox::Impl`` given the basis and C = B^T diag(w) B from the particles."""

    def __init__(self, basis, C):
        self.n = basis.nb
        R = basis.overlap(2, 2)
        C = C + 1e-10 * math.sqrt((C ** 2).sum() / (R ** 2).sum()) * R
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "Multipole: the normal equations of the l>0 spline fit are singular "
                "(too few particles for this radial grid)") from exc
        Q = np.linalg.solve(L, R)
        Q = np.linalg.solve(L, Q.T).T
        U, S, _ = np.linalg.svd(Q)
        S[-2:] = 0.0            # a straight line is never penalised
        self.S = S
        self.M = np.linalg.solve(L.T, U)
        self.A = basis.A

    def _edf(self, lam):
        if not math.isfinite(lam):
            return 2.0
        if lam == 0:
            return float(self.n)
        return float((1.0 / (1.0 + lam * self.S)).sum())

    def fit(self, Z, edf):
        """Node values for right-hand sides Z = B^T diag(w) y, shape (n, n_harm),
        at *edf* equivalent degrees of freedom."""
        if not 2 <= edf <= self.n:
            raise ValueError(
                "SplineApprox: incorrect number of equivalent degrees of freedom "
                f"(requested {edf}, valid range is 2-{self.n}); check 'smoothing'")

        def unscale(s):         # ScalingSemiInf: [0, 1] -> [0, inf]
            if s <= 0:
                return 0.0
            if s >= 1:
                return math.inf
            return math.exp(1.0 / (1.0 - s) - 1.0 / s)

        lam = unscale(_find_root(lambda s: self._edf(unscale(s)) - edf, 0.0, 1.0, 1e-4))
        with np.errstate(invalid="ignore"):
            damp = 1.0 + np.where(self.S > 0, self.S * lam, 0.0)
        ampl = self.M @ ((self.M.T @ Z) / damp[:, None])
        return self.A @ ampl


# ---------------------------------------------------------------------------
# density harmonics -> potential harmonics
# (DensitySphericalHarmonic + computePotentialCoefsFromSource)
# ---------------------------------------------------------------------------

def _find_asymptote(x, f):
    """``math::findAsymptote``: rho = a r^b + c through three points."""
    with np.errstate(all="ignore"):
        l1, l2, l3 = (float(v) for v in np.log(x))
        r12, r32 = l1 - l2, l3 - l2
        ratio = float(np.float64(f[0] - f[1]) / np.float64(f[1] - f[2]))

        def slope(b):
            if b == 0:
                return -r12 / r32 - ratio
            try:
                return (math.exp(b * r12) - 1) / (1 - math.exp(b * r32)) - ratio
            except (OverflowError, ZeroDivisionError):
                return math.nan

        b = _find_root(slope, -100.0, 100.0, 1e-6)
        if not math.isfinite(b):
            return math.nan, math.nan, math.nan
        a = float(np.float64(f[0] - f[1]) / (np.float64(x[0]) ** b - np.float64(x[1]) ** b))
        return a, b, float(f[0] - a * np.float64(x[0]) ** b)


def _potential_from_density(radii, log_rho0, ratio, ls):
    """Solve Poisson's equation for a spherical-harmonic density (G = 1).

    The density is the one ``DensitySphericalHarmonic`` builds from node
    values: ln rho_00 is a cubic spline in ln r, every other harmonic divided
    by rho_00 is a natural cubic spline in ln r, and both are continued as
    power laws beyond the grid.

    Agama passes rho_00 and rho_lm themselves and takes the logarithm and the
    ratio again inside ``DensitySphericalHarmonic``.  That round trip is
    skipped here, which changes nothing unless rho_00 underflows to zero at a
    node: there Agama would drop its logarithmic scaling (or fail), while this
    routine keeps interpolating the fitted ln rho_00.

    Parameters
    ----------
    radii : (nR,)
    log_rho0 : (nR,) ln of the l = 0 density harmonic at the grid radii
    ratio : (n_lm - 1, nR) the l > 0 harmonics divided by the l = 0 one
    ls : (n_lm,) the l of every harmonic, ``ls[0] == 0``

    Returns
    -------
    Phi, dPhi_dr : (n_lm, nR)
    """
    from scipy.interpolate import CubicSpline

    nR = radii.size
    n_lm = len(ls)
    logr = np.log(radii)
    if not (np.all(np.isfinite(log_rho0)) and np.all(np.isfinite(ratio))):
        raise RuntimeError("Multipole: the fitted density is not finite")

    # --- the interpolators of DensitySphericalHarmonic ----------------------
    # inner asymptote rho = a r^b + c from the three innermost nodes, if sensible
    inner_slope = central = math.nan
    deriv_left = None
    with np.errstate(over="ignore", under="ignore"):
        rho3 = np.exp(log_rho0[:3])
    if nR >= 3 and rho3[0] > 0 and rho3[1] > 0 and np.all(np.isfinite(rho3)):
        a, b, c = _find_asymptote(radii[:3], rho3)
        if math.isfinite(a + b + c) and ((-2 < b <= 0 and a >= 0) or (b >= 0 and c >= 0)):
            inner_slope, central = b, c
            deriv_left = a * b * radii[0] ** b / rho3[0]
    spl0 = CubicSpline(logr, log_rho0,
                       bc_type=((2, 0.0) if deriv_left is None else (1, deriv_left), (2, 0.0)))
    outer_slope = float(spl0(logr[-1], 1))
    if math.isnan(inner_slope):
        central = 0.0
        inner_slope = float(spl0(logr[0], 1))

    # --- density harmonics at the quadrature radii --------------------------
    # row k < nR: Gauss-Legendre nodes in (r_{k-1}, r_k), with r_{-1} = 0;
    # row nR: nodes of the integral over (r_max, inf) in the variable r_max / r
    gx, gw = _gl(10)
    left = np.r_[0.0, radii[:-1]]
    width = radii - left
    ri = np.empty((nR + 1, 10))
    ri[:nR] = left[:, None] + gx[None] * width[:, None]
    ri[nR] = radii[-1] / gx
    lc = np.log(np.clip(ri, radii[0], radii[-1]))

    with np.errstate(all="ignore"):
        c0 = np.exp(spl0(lc))
        c0[0] = (c0[0] - central) * (ri[0] / radii[0]) ** inner_slope + central
        c0[nR] = c0[nR] * (ri[nR] / radii[-1]) ** outer_slope
    dens = np.empty((n_lm, nR + 1, 10))
    dens[0] = c0
    if n_lm > 1:
        spl = CubicSpline(logr, ratio.T, bc_type="natural")
        val = np.moveaxis(spl(lc), -1, 0)                  # (n_lm - 1, nR + 1, 10)
        for row, edge, inward in ((0, 0, True), (nR, nR - 1, False)):
            v_edge = spl(logr[edge])                       # (n_lm - 1,)
            d_edge = spl(logr[edge], 1)
            with np.errstate(all="ignore"):
                slope = np.where(v_edge != 0, d_edge / np.where(v_edge != 0, v_edge, 1.0), 0.0)
                # harmonics may only decay away from the grid
                slope = np.where(slope > 0, slope, 0.0) if inward else np.where(slope < 0, slope, 0.0)
                val[:, row, :] = v_edge[:, None] * (ri[row] / radii[edge])[None] ** slope[:, None]
        dens[1:] = val * c0[None]
    if not np.all(np.isfinite(dens)):
        raise RuntimeError("Multipole: the fitted density is not finite beyond the grid")

    # --- radial integrals -----------------------------------------------------
    #   Pint(r) = r^(-l-1) int_0^r   rho(s) s^(l+2) ds
    #   Pext(r) = r^l      int_r^inf rho(s) s^(1-l) ds
    # by recurrences in which only ratios of neighbouring radii are raised to
    # the l-th power, so nothing over- or underflows.
    ls = np.asarray(ls, dtype=float)
    L = ls[:, None]
    with np.errstate(all="ignore"):
        seg = (dens[:, :nR] * gw * (ri[:nR] / radii[:, None])[None] ** (ls[:, None, None] + 2)
               ).sum(-1) * (width * radii)
        Pint = np.empty((n_lm, nR))
        Pint[:, 0] = seg[:, 0]
        ratio = radii[:-1] / radii[1:]
        for k in range(1, nR):
            Pint[:, k] = seg[:, k] + Pint[:, k - 1] * ratio[k - 1] ** (ls + 1)
        Pext = np.empty((n_lm, nR))
        Pext[:, -1] = (dens[:, nR] * gw * (ri[nR] / radii[-1])[None] ** (1 - L)
                       / gx ** 2).sum(-1) * radii[-1] ** 2
        segx = (dens[:, 1:nR] * gw * (ri[1:nR] / radii[:-1, None])[None] ** (1 - ls[:, None, None])
                ).sum(-1) * (np.diff(radii) * radii[:-1])
        for k in range(nR - 2, -1, -1):
            Pext[:, k] = segx[:, k] + Pext[:, k + 1] * ratio[k] ** ls
    mul = -4 * math.pi / (2 * L + 1)
    return mul * (Pint + Pext), mul * (-(L + 1) * Pint + L * Pext) / radii


# ---------------------------------------------------------------------------
# particle sums on the GPU
# ---------------------------------------------------------------------------

def _get_fit_module(lmax: int = 0, single: bool = False):
    """The compiled kernels, with room for harmonics up to at least *lmax*;
    *single* selects single-precision arithmetic for the harmonics."""
    require_cupy("fit_multipole_gpu")
    cap = 8
    while cap < lmax:
        cap *= 2
    if (cap, single) not in _FIT_MODULES:
        if not _FIT_KERNEL_FILE.exists():
            raise FileNotFoundError(
                f"CUDA kernel file not found: {_FIT_KERNEL_FILE}\n"
                "Expected _multipole_fit_kernel.cu in the same directory as "
                "_fit_multipole.py.")
        # no --use_fast_math: comparisons with inf and NaN are relied upon
        options = ("-std=c++14", f"-DMFIT_LCAP={cap}") + (("-DMFIT_SINGLE",) if single else ())
        _FIT_MODULES[cap, single] = cp.RawModule(
            code=_FIT_KERNEL_FILE.read_text(), backend="nvcc", options=options)
    return _FIT_MODULES[cap, single]


def _launch_shape(n, block=128):
    return ((int(n) + block - 1) // block,), (block,)


def _choose_grid_radii(mod, d_xyz, d_mass, grid_size, rmin, rmax):
    """``chooseGridRadii`` for particles: fill in whichever of rmin, rmax is 0."""
    n = d_xyz.shape[0]
    r2 = cp.empty(n, dtype=cp.float64)
    mod.get_function("mfit_radii2")(*_launch_shape(n), (d_xyz, d_mass, np.int64(n), r2))
    r2.sort()                        # massless particles were given r = inf
    nbody = int(cp.count_nonzero(d_mass))
    if nbody == 0:
        raise ValueError("Multipole: no particles provided as input")
    if nbody < 2:
        raise ValueError("Multipole: at least two massive particles are needed to "
                         "choose the radial grid automatically")
    nmin = int(math.log(nbody + 1) / math.log(2))
    picks = np.sqrt(cp.asnumpy(r2[cp.asarray([0, nmin, nbody // 2, nbody - nmin])]))
    if picks[0] == 0:
        raise ValueError("Multipole: no massive particles at r=0 allowed")
    if not np.all(np.isfinite(picks)):
        raise ValueError("Multipole: positions of massive particles must be finite")
    rhalf = float(picks[2])
    spacing = 1 + math.sqrt(20.0 / grid_size)
    if rmin == 0:
        rmin = max(float(picks[1]), rhalf * spacing ** (-0.5 * grid_size))
    if rmax == 0:
        rmax = min(float(picks[3]), rhalf * spacing ** (0.5 * grid_size))
    return rmin, rmax


def _particle_sums(d_xyz, d_mass, basis, terms, lmax, mmax, single=False, mod=None,
                   chunk=None, stages=None):
    """Run the kernels and return the sums over particles on the host.

    Returns a dict with the scalars and V (nb,), W (nb,), BTB (nb, nb),
    C (nb, nb), Z (nb, n_terms - 1), none of them normalised.  *single*
    evaluates the harmonics (Z) in single precision.  *stages*, if given,
    receives the time spent in each kernel (and makes the call wait for each
    of them).
    """
    n = int(d_xyz.shape[0])
    nb = basis.nb
    n_seg = nb + 1
    nh = len(terms) - 1
    width = _RADIAL + 4 * nh
    if mod is None:
        mod = _get_fit_module(lmax, single)
    tick = [time.perf_counter()]

    def stage(name):
        if stages is not None:
            cp.cuda.Stream.null.synchronize()
            now = time.perf_counter()
            stages[name] = now - tick[0]
            tick[0] = now

    # --- tables: one upload per element type ---------------------------------------
    ints, doubles, n_orders = _harmonic_tables(terms, lmax, mmax)
    ntab = (mmax + 1) * (lmax + 1)
    d_dbl = cp.asarray(np.concatenate([basis.device_tables, doubles]))
    d_int = cp.asarray(ints)
    d_r2n, d_x0, d_scale = d_dbl[:nb], d_dbl[nb:nb + n_seg], d_dbl[nb + n_seg:nb + 2 * n_seg]
    o = nb + 18 * n_seg
    d_poly, d_rec_a, d_rec_b, d_pref = (d_dbl[nb + 2 * n_seg:o], d_dbl[o:o + ntab],
                                        d_dbl[o + ntab:o + 2 * ntab], d_dbl[o + 2 * ntab:])
    d_colc, d_cols, d_orders = d_int[:ntab], d_int[ntab:2 * ntab], d_int[2 * ntab:]

    # --- key of every particle, and the particles in key order ------------------
    grid_dim, block_dim = _launch_shape(n)
    n_keys = nb + 5
    keys = cp.empty(n, dtype=cp.uint16)
    mod.get_function("mfit_keys")(
        grid_dim, block_dim, (d_xyz, d_mass, np.int64(n), d_r2n, np.int32(nb), keys))
    stage("keys")
    perm = cp.argsort(keys)                       # stable
    stage("sort")
    # the kernel's mfit_radial and mfit_angular records, and one array for the
    # two things it reports back: the first rank of every key, the mass unit
    d_radial = cp.empty((n, 2), dtype=cp.float64)
    real = cp.float32 if single else cp.float64
    d_angular = cp.empty((n if nh else 0, 6), dtype=real)
    d_back = cp.full(n_keys + 1, -1, dtype=cp.int64)
    mod.get_function("mfit_pack")(
        grid_dim, block_dim,
        (d_xyz, d_mass, keys, perm, np.int64(n), np.int32(nb), d_x0, d_scale,
         d_radial, d_angular, np.int32(nh > 0), d_back[:n_keys],
         d_back[n_keys:].view(cp.float64)))
    back = cp.asnumpy(d_back)
    wunit = float(back[n_keys:].view(np.float64)[0])
    first = np.append(back[:n_keys], n)
    stage("pack")
    for k in range(n_keys - 1, -1, -1):           # keys that do not occur
        if first[k] < 0:
            first[k] = first[k + 1]
    count = np.diff(first)
    n_used = int(count[:n_seg].sum())
    result = dict(n_used=n_used, n_bad_mass=int(count[nb + 2]),
                  n_at_origin=int(count[nb + 3]), n_bad_pos=int(count[nb + 4]),
                  sum_w=0.0, sum_wx=0.0, sum_wx2=0.0, min_w=math.inf,
                  V=np.zeros(nb), W=np.zeros(nb), BTB=np.zeros((nb, nb)),
                  C=np.zeros((nb, nb)), Z=np.zeros((nb, nh)), threads=0, chunk=0)
    if n_used == 0:
        return result

    # --- sums over chunks: runs of particles within one segment --------------------
    n_kinds = 1 + n_orders
    if chunk is None:
        # threads enough to fill the GPU but few enough that their accumulators
        # (which grow with lmax) stay in cache, and a bounded table of per-chunk sums
        threads = _MAX_THREADS * 9 // max(9, lmax + 1)
        chunk = max(_MIN_CHUNK, -(-n_used * n_kinds // threads),
                    -(-n_used * width * 8 // _MAX_OUT_BYTES))
    chunk0 = np.zeros(n_seg + 1, dtype=np.int64)
    np.cumsum(-(-count[:n_seg] // chunk), out=chunk0[1:])
    n_chunks = int(chunk0[-1])
    d_runs = cp.asarray(np.concatenate([first[:n_seg + 1], chunk0]))
    d_first, d_chunk0 = d_runs[:n_seg + 1], d_runs[n_seg + 1:]
    out = cp.zeros((n_chunks, width), dtype=cp.float64)
    mod.get_function("mfit_accumulate")(
        *_launch_shape(n_chunks * n_kinds, 64),
        (d_radial, d_angular, np.float64(wunit), d_first, d_chunk0,
         np.int32(n_seg), np.int64(chunk), np.int64(n_chunks),
         d_x0, d_scale, d_poly, d_orders, np.int32(n_kinds), np.int32(lmax), np.int32(nh),
         d_colc, d_cols, d_rec_a, d_rec_b, d_pref, out, np.int32(width)))
    stage("accumulate")
    # few enough chunks per reduction thread that none of them runs long
    parts = int(min(64, max(1, -(-int(np.diff(chunk0).max()) // 256))))
    d_total = cp.empty((n_seg, parts, width), dtype=cp.float64)
    mod.get_function("mfit_reduce")(
        *_launch_shape(n_seg * parts * width, 64),
        (out, d_chunk0, np.int32(n_seg), np.int32(parts), np.int32(width), d_total))
    R = cp.asnumpy(d_total)
    stage("reduce")
    result["min_w"] = float(R[:, :, 3].min())
    R = R.sum(axis=1)

    # --- scatter the per-segment sums into the matrices ----------------------------
    result["sum_w"], result["sum_wx"], result["sum_wx2"] = (float(v) for v in R[:, :3].sum(axis=0))
    c0 = basis.start                               # first column of each segment
    pad = nb + 3                                   # columns >= nb only ever receive zeros
    VW = np.zeros((2, pad))
    BC = np.zeros((2, pad, pad))
    Z = np.zeros((pad, nh))
    q = 0
    for a in range(4):
        # segments 0, 1 and nb-1, nb share their columns, hence add.at
        np.add.at(VW[0], c0 + a, R[:, 4 + a])
        np.add.at(VW[1], c0 + a, R[:, 8 + a])
        np.add.at(Z, c0 + a, R[:, _RADIAL + a * nh:_RADIAL + (a + 1) * nh])
        for b in range(a, 4):
            np.add.at(BC[0], (c0 + a, c0 + b), R[:, 12 + q])
            np.add.at(BC[1], (c0 + a, c0 + b), R[:, 22 + q])
            q += 1
    BTB, C = BC[0, :nb, :nb], BC[1, :nb, :nb]
    result.update(V=VW[0, :nb], W=VW[1, :nb], BTB=BTB + np.triu(BTB, 1).T,
                  C=C + np.triu(C, 1).T, Z=Z[:nb], threads=n_chunks * n_kinds, chunk=int(chunk))
    return result


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def fit_multipole_gpu(
    pos,
    mass,
    *,
    lmax: int = 6,
    mmax: int | None = None,
    symmetry=None,
    gridSizeR: int = 25,
    rmin: float = 0.0,
    rmax: float = 0.0,
    smoothing: float = 1.0,
    precision: str = "float64",
    G: float = G_AGAMA,
    _timing: dict | None = None,
    _lam: float | None = None,
) -> MultipoleCoefs:
    """
    Fit a Multipole (spherical-harmonic) potential expansion to particles on the GPU.

    A GPU port of ``agama.Potential(type='Multipole', particles=(pos, mass), ...)``:
    same algorithm, same parameters and defaults, coefficients that agree with
    Agama's far below the sampling noise of the fit.  Only the sums over
    particles run on the GPU; they are the only part whose cost grows with the
    number of particles.

    Parameters
    ----------
    pos : array_like, shape (N, 3)
        Particle positions [kpc] relative to the expansion centre.  NumPy or
        CuPy; arrays already on the GPU are used in place.
    mass : array_like, shape (N,), or float
        Particle masses [Msun], non-negative.  Particles with zero mass are
        ignored.  A scalar gives every particle that mass.
    lmax : int, optional
        Order of the expansion in ``cos(theta)``.  Default 6.
    mmax : int, optional
        Order of the expansion in ``phi``, ``0 <= mmax <= lmax``.  Default
        ``lmax``.
    symmetry : str or int, optional
        Symmetry imposed on the expansion, as in Agama: the first letter of
        ``'Spherical'``, ``'Axisymmetric'``, ``'Triaxial'``, ``'Bisymmetric'``,
        ``'Reflection'`` or ``'None'`` (case-insensitive), or a numeric code
        0-63 that combines Agama's ``coord::SymmetryType`` bits.  Terms that
        the symmetry forbids are not fitted.  Required unless ``lmax == 0``.
    gridSizeR : int, optional
        Number of nodes of the logarithmic radial grid (>= 3).  Default 25.
    rmin, rmax : float, optional
        Innermost and outermost grid radii [kpc].  0 (the default) chooses the
        radius automatically from the particle distribution, as Agama does.
    smoothing : float, optional
        Amount of smoothing of the l > 0 terms: their radial profiles are
        penalised splines with ``2 + (gridSizeR - 2) / (smoothing + 1)``
        equivalent degrees of freedom.  Default 1.  The l = 0 term always picks
        its smoothing by cross-validation and ignores this value.
    precision : {'float64', 'float32'}, optional
        Arithmetic of the sums over particles for the l > 0 terms.
        ``'float64'`` (default) is double precision throughout.  With
        ``'float32'`` the spherical harmonics and the radial basis functions
        that multiply them are evaluated in single precision and added up in
        double, 64 particles at a time; the l > 0 coefficients then carry a
        relative error of ~1e-7, the l = 0 term is unchanged to the last bit.
        Worth it on consumer GPUs, whose double-precision arithmetic is tens of
        times slower than single: this is what the fit spends its time on once
        there are ~1e6 particles and ``lmax >= 4``.
    G : float, optional
        Gravitational constant.  Default is Agama's value for
        (Msun, kpc, km/s), so ``phi`` is in (km/s)^2.  Use 1 for
        dimensionless N-body units.

    Returns
    -------
    MultipoleCoefs
        ``phi`` and ``dphi_dr`` with shape ``(gridSizeR, (lmax + 1)**2)``, one
        column per ``(l, m)`` in Agama's order, exactly as
        :func:`~nbody_streams.agama_helper.read_coefs` returns for a file
        exported by Agama; terms that the symmetry forbids are zero.  Pass it to
        :func:`~nbody_streams.agama_helper.PotentialGPU`, call
        ``.materialize_potential()``, or write it with ``.to_coef_string()``.

    Raises
    ------
    ImportError
        If CuPy is not installed.
    ValueError
        For invalid grid or expansion parameters, an unspecified symmetry with
        ``lmax > 0``, no massive particles, a massive particle at r = 0, or
        negative or non-finite input.
    RuntimeError
        If the fit itself fails (singular normal equations, non-finite density).

    Notes
    -----
    Agreement with Agama on the same particles is typically ~1e-9 of the l = 0
    term, against a sampling noise of the fit of order ``N**-0.5``; see the
    module docstring for what limits it.

    Where the radial grid has nodes that no particle reaches (an empty shell,
    or a grid that extends well past the particles), the log-density fit is
    regularised exactly as in Agama: a uniformly spread fake weight equal to
    the smallest particle mass is added to every grid segment.

    A massive particle with a non-finite position always raises.  Agama drops
    such particles when ``lmax == 0`` and fails with a spline error otherwise.

    ``gridSizeR`` is limited to 65000, and with ``precision='float32'`` the
    particle masses must lie within a factor ~1e38 of each other.

    Examples
    --------
    >>> from nbody_streams import agama_helper as ah
    >>> coefs = ah.fit_multipole_gpu(pos, mass, lmax=4, symmetry='t')
    >>> pot = ah.PotentialGPU(coefs)               # evaluate on the GPU
    >>> acc = pot.force(pos)
    """
    require_cupy("fit_multipole_gpu")
    clock = time.perf_counter
    t_start = clock()

    # --- arguments (Multipole::create) ---------------------------------------
    lmax = int(lmax)
    mmax = lmax if mmax is None else int(mmax)
    gridSizeR = int(gridSizeR)
    rmin, rmax = float(rmin), float(rmax)
    if gridSizeR < 2 or not rmin >= 0 or not (rmax == 0 or rmax > rmin):
        raise ValueError("Multipole: invalid grid parameters")
    if lmax < 0 or mmax < 0 or mmax > lmax:
        raise ValueError("Multipole: invalid choice of expansion order")
    sym = _parse_symmetry(symmetry)
    if sym == _ST_UNKNOWN:
        if lmax != 0:
            raise ValueError("Multipole: symmetry is not specified")
        sym = _ST_SPHERICAL
    if gridSizeR < 3:
        raise ValueError("Multipole: gridSizeR must be at least 3 for a fit to particles")
    if gridSizeR > 65000:
        raise ValueError("Multipole: fit_multipole_gpu supports gridSizeR up to 65000")
    if precision not in ("float64", "float32"):
        raise ValueError(f"precision must be 'float64' or 'float32'; got {precision!r}")
    if _has(sym, _ST_SPHERICAL):
        lmax = 0
    if _has(sym, _ST_ZROT):
        mmax = 0
    terms = _harmonic_terms(lmax, mmax, sym)
    single = precision == "float32" and len(terms) > 1

    d_xyz = cp.ascontiguousarray(cp.asarray(pos), dtype=cp.float64)
    if d_xyz.ndim != 2 or d_xyz.shape[1] != 3:
        raise ValueError(f"pos must have shape (N, 3); got {d_xyz.shape}")
    n = int(d_xyz.shape[0])
    if n == 0:
        raise ValueError("Multipole: no particles provided as input")
    d_mass = cp.asarray(mass, dtype=cp.float64)
    if d_mass.ndim == 0:
        d_mass = cp.full(n, d_mass, dtype=cp.float64)
    d_mass = cp.ascontiguousarray(d_mass)
    if d_mass.shape != (n,):
        raise ValueError(f"mass must be a scalar or have shape ({n},); got {d_mass.shape}")
    if _timing is not None:
        cp.cuda.Stream.null.synchronize()
    t_upload = clock()

    # --- radial grid (chooseGridRadii, createExpGrid) ------------------------
    mod = _get_fit_module(lmax, single)
    if rmin == 0 or rmax == 0:
        rmin, rmax = _choose_grid_radii(mod, d_xyz, d_mass, gridSizeR, rmin, rmax)
    if not (rmin > 0 and rmax > rmin and math.isfinite(rmax)):
        raise ValueError(f"Multipole: invalid radial grid [{rmin}, {rmax}]")
    logmin, logmax = math.log(rmin), math.log(rmax)
    radii = np.exp(logmin + np.arange(gridSizeR) * (logmax - logmin) / (gridSizeR - 1))
    radii[0], radii[-1] = rmin, rmax
    grid = np.log(radii)
    basis = _basis_for(grid)
    t_grid = clock()

    # --- sums over particles --------------------------------------------------
    stages = _timing.get("stages") if _timing is not None else None
    S = _particle_sums(d_xyz, d_mass, basis, terms, lmax, mmax, single=single, mod=mod,
                       stages=stages)
    if S["n_bad_mass"]:
        raise ValueError("Multipole: particle masses must be non-negative and finite")
    if S["n_at_origin"]:
        raise ValueError("Multipole: no massive particles at r=0 allowed")
    if S["n_bad_pos"]:
        raise ValueError("Multipole: positions of massive particles must be finite")
    if S["n_used"] == 0 or not S["sum_w"] > 0:
        raise ValueError("Multipole: no particles provided as input")
    t_sums = clock()

    # --- l = 0: penalised log-density -----------------------------------------
    mtot = S["sum_w"]
    logdens = _LogDensityFit(basis, S["V"] / mtot, S["W"] / mtot ** 2, S["BTB"] / mtot ** 2,
                             S["n_used"], S["sum_wx"] / mtot, S["sum_wx2"] / mtot,
                             S["min_w"] / mtot)
    # ln of the l = 0 density harmonic: the fit returns ln(dM / d ln r)
    log_rho0 = logdens.fit(mtot, _lam) - np.log(4 * math.pi * radii ** 3)
    t_l0 = clock()

    # --- l > 0: penalised smoothing splines, in units of the l = 0 term ---------
    ratio = np.empty((len(terms) - 1, gridSizeR))
    if len(terms) > 1:
        if n < 4:
            raise ValueError("SplineApprox: incorrect size of the problem "
                             "(need at least 4 particles for l>0 terms)")
        edf = 2 + (gridSizeR - 2) / (smoothing + 1) if smoothing != -1 else math.inf
        # The fitted ratio does not depend on the unit of mass, but Agama
        # locates the smoothing parameter only to 1e-4 of a scaled variable:
        # the search has to run on Agama's numbers to stop where Agama stops.
        unit = _agama_mass_unit(G)
        ratio[:] = _SplineApproxFit(basis, unit * S["C"]).fit(unit * S["Z"], edf).T
    t_lgt0 = clock()

    # --- density -> potential ---------------------------------------------------
    Phi, dPhi = _potential_from_density(radii, log_rho0, ratio, [l for l, _ in terms])
    if not (np.all(np.isfinite(Phi)) and np.all(np.isfinite(dPhi))):
        raise RuntimeError("Multipole: the fitted potential is not finite")
    # Every (l, m) up to lmax gets a column, as in a file exported by Agama (its
    # reader accepts nothing else); terms the symmetry forbids stay zero.
    labels = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    phi = np.zeros((gridSizeR, len(labels)))
    dphi = np.zeros((gridSizeR, len(labels)))
    cols = [l * (l + 1) + m for l, m in terms]
    phi[:, cols] = G * Phi.T
    dphi[:, cols] = G * dPhi.T
    nonzero = [t for t, p, dp in zip(terms, Phi, dPhi) if np.any(p != 0) or np.any(dp != 0)]
    sym_out = _symmetry_of_terms(nonzero)
    coefs = MultipoleCoefs(
        R_grid=radii,
        lm_labels=labels,
        phi=phi,
        dphi_dr=dphi,
        metadata={"type": "Multipole", "gridSizeR": gridSizeR, "lmax": lmax,
                  "symmetry": _SYM_NAMES.get(sym_out, str(sym_out))},
    )
    if _timing is not None:
        t_end = clock()
        _timing.update(
            upload=t_upload - t_start, grid=t_grid - t_upload, sums=t_sums - t_grid,
            l0_fit=t_l0 - t_sums, lgt0_fit=t_lgt0 - t_l0, potential=t_end - t_lgt0,
            total=t_end - t_start, lam=logdens.lam, n_lambda=len(logdens.history),
            history=list(logdens.history), singular=logdens.singular,
            threads=S["threads"], chunk=S["chunk"], log_rho0=log_rho0.copy(),
        )
    return coefs
