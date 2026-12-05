"""
agama_helper._fit_cylspline
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Agama's CylSpline-from-particles fit with the particle work on the GPU.

:func:`fit_cylspline_gpu` reproduces
``agama.Potential(type='CylSpline', particles=(pos, mass), ...)`` and returns
the result as a :class:`~nbody_streams.agama_helper.CylSplineCoefs`.  It is a
port of ``CylSpline::create(particles, ...)`` and of what that routine depends
on (``potential_cylspline.cpp``, ``math_specfunc.cpp``, ``math_spline.cpp``,
``math_sphharm.cpp``, ``math_core.cpp`` of Agama 1.0):

1. grid extent                       ``chooseGridRadii`` (particles)
2. grids in R and z                  ``createNonuniformGrid`` (+ ``mirrorGrid``)
3. weights of every particle         ``computeAzimuthalHarmonicsFromParticles``
4. potential at the grid nodes       ``computePotentialCoefsFromParticles``:
                                     a direct sum over particles of the
                                     potential of a ring, Legendre Q_{m-1/2}

Step 4 costs (particles) x (nodes) x (azimuthal orders) and is the whole cost
of the fit; it runs on the GPU (``_cylspline_fit_kernel.cu``), as do the
per-particle steps 1 and 3.  The fit has no free parameters, no smoothing and
no iterative solver: the coefficients are the sums.

What Agama does after the sums is not part of the coefficients.  Its
``CylSpline`` constructor log-scales the m = 0 term, builds 2d splines in
asinh-scaled coordinates and fits the outer asymptote (``determineAsympt``)
from the node values; whoever consumes the coefficients repeats that: Agama
when it loads the file, :class:`CylSplinePotentialGPU` when it is given the
:class:`CylSplineCoefs`.

Not reproduced bit for bit
--------------------------
* The Green's function is Agama's ``math::legendreQ``: the same continued
  fractions and series, the same tables, branches and thresholds
  (|m| <= 12).  Its prefactor ``Q_PREFACTOR[m] / sqrt(u) / u**m`` and the
  factor ``1 / (pi sqrt(R R0))`` are multiplied out in a different order (one
  division instead of four per particle-node pair), a difference of a few
  units in the last place per term.
* Sums over particles are accumulated in a different order: Agama adds the
  particles one after another at every node, this module adds strided subsets
  (one per GPU thread) and then the subsets.
* Agama's Python interface converts positions and masses to its internal
  units (a length of 2.7183 kpc after ``setUnits(mass=1, length=1,
  velocity=1)``) before the fit and converts the result back.  Every such
  conversion rounds.
* The ring potential is singular where a particle meets a node.  Both codes
  drop a particle whose ``u`` (see the kernel) rounds to 1 or less, which
  happens within a relative distance of ~1e-8 of the node's ring; at that
  distance the two can decide differently, because they round differently.
* A coefficient file exported by Agama holds the node values after a round
  trip through the scaled splines (``exp(log(-Phi))``), printed with 13
  significant digits.
"""

from __future__ import annotations

import math
import re
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._cupy import cp, require_cupy
from ._coefs import CylSplineCoefs
from ._fit_multipole import (
    G_AGAMA,
    _find_root,
    _has,
    _launch_shape,
    _parse_symmetry,
    _ST_AXISYMMETRIC,
    _ST_BISYMMETRIC,
    _ST_REFL,
    _ST_UNKNOWN,
    _ST_XREFL,
    _ST_YREFL,
    _ST_ZREFL,
    _ST_ZROT,
    _SYM_NAMES,
)

__all__ = ["fit_cylspline_gpu"]

_FIT_KERNEL_FILE = Path(__file__).parent / "_cylspline_fit_kernel.cu"
_FIT_MODULES: dict = {}     # compiled kernels, by (single precision, derivatives)

_MMAX_HYPERGEOM = 12        # largest |m| of Agama's approximations to Q_{m-1/2}
_TARGET_THREADS = 1 << 17   # GPU threads of the node kernel, roughly
_MAX_LANES = 1024           # GPU threads per node, at most
_LAUNCH_WORK = 4.0e9        # (particle, node, image, order) terms per kernel launch, roughly


# ---------------------------------------------------------------------------
# harmonics and grids (math_sphharm.cpp, math_spline.cpp)
# ---------------------------------------------------------------------------

def _azimuthal_indices(mmax: int, sym: int) -> list[int]:
    """``math::getIndicesAzimuthal``: the orders m that a symmetry allows."""
    result = [0]
    if _has(sym, _ST_ZROT):
        return result
    for m in range(1, mmax + 1):
        if _has(sym, _ST_BISYMMETRIC) and m % 2:
            continue
        plus = minus = True
        if _has(sym, _ST_YREFL):
            minus = False
        if _has(sym, _ST_XREFL):
            if m % 2:
                plus = False
            else:
                minus = False
        if minus:
            result.append(-m)
        if plus:
            result.append(m)
    return result


def _fcmp(x: float, y: float, eps: float) -> int:
    """``gsl_fcmp``: compare two numbers to a relative accuracy."""
    _, exponent = math.frexp(x if abs(x) > abs(y) else y)
    delta = math.ldexp(eps, exponent)
    diff = x - y
    return 1 if diff > delta else (-1 if diff < -delta else 0)


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _nonuniform_grid(nnodes: int, xmin: float, xmax: float) -> np.ndarray:
    """``math::createNonuniformGrid(nnodes, xmin, xmax, zeroelem=true)``:
    x_0 = 0 and x_k = B (exp(A k) - 1) for k >= 1, from xmin to xmax.

    Agama finds A with a root finder that stops at a relative accuracy of 1e-6,
    so the grid depends on where exactly it stops; the same finder runs here on
    the same numbers (libm ``exp`` and ``log``, not NumPy's), and gives the
    nodes of the C++ routine bit for bit.  ``agama.nonuniformGrid`` is a
    separate Python implementation whose A differs by up to ~1e-11.
    """
    if nnodes < 2 or not xmin > 0 or not xmax > xmin:
        raise ValueError("createNonuniformGrid: invalid parameters")
    grid = np.zeros(nnodes)
    n = nnodes - 1                      # nodes other than x_0 = 0
    if n == 1:
        grid[1] = xmax                  # the root finder does not bracket; xmin is not used
        return grid
    ratio = xmax / xmin
    if _fcmp(float(n), ratio, 1e-12) == 0:
        for i in range(n):              # a uniform grid will do
            grid[i + 1] = xmin + (xmax - xmin) * i / (n - 1)
        return grid
    if n == 2:
        # Agama's upper bound for A is log(ratio) / (n - 2): infinite
        raise ValueError(
            "CylSpline: a grid of 3 nodes cannot be built unless its max/min ratio is 2 "
            "(Agama: 'findRoot: endpoints must be finite'); use 2 or at least 4 nodes")
    nf = float(n)

    def spacing(A):
        if abs(A) < 1e-8:
            return nf - ratio + 0.5 * A * nf * (nf - 1)
        return (_exp(A * nf) - 1) / (_exp(A) - 1) - ratio

    A = _find_root(spacing, math.log(1 - 1 / ratio), math.log(ratio) / (n - 2), 1e-6)
    B = xmin / (math.exp(A) - 1)
    for i in range(n):
        grid[i + 1] = B * (math.exp(A * (i + 1)) - 1)
    grid[n] = xmax
    if not np.all(np.diff(grid) > 0):
        raise ValueError(f"CylSpline: could not build a grid from {xmin} to {xmax} "
                         f"with {nnodes} nodes")
    return grid


def _mirror_grid(grid: np.ndarray) -> np.ndarray:
    """``math::mirrorGrid``: [-x_n .. -x_1, 0, x_1 .. x_n]."""
    return np.concatenate([-grid[:0:-1], grid])


def _grid_extent(gridSizeR, gridSizez, rmin, rmax, zmin, zmax, nbody, radius_of_rank):
    """``chooseGridRadii`` for particles: fill in whichever extent is 0.

    *nbody* is the number of particles with mass, *radius_of_rank(ranks)*
    returns the spherical radii of the given ranks among them (ascending).
    """
    if rmin != 0 and rmax != 0 and zmin != 0 and zmax != 0:
        return rmin, rmax, zmin, zmax
    if nbody == 0:
        raise ValueError("CylSpline: no particles provided as input")
    if rmin == 0 or rmax == 0:
        if nbody < 2:
            raise ValueError("CylSpline: at least two massive particles are needed to "
                             "choose the grid automatically")
        grid_size = math.sqrt(gridSizeR * gridSizez)
        spacing = 1 + math.sqrt(10.0 / grid_size)
        nmin = int(math.log(nbody + 1) / math.log(2))
        r_min, r_half, r_max = radius_of_rank([nmin, nbody // 2, nbody - nmin])
        if rmin == 0:
            rmin = max(r_min, r_half * spacing ** (-0.5 * grid_size))
        if rmax == 0:
            rmax = min(r_max, r_half * spacing ** (0.5 * grid_size))
    if zmax == 0:
        zmax = rmax
    if zmin == 0:
        zmin = rmin
    return rmin, rmax, zmin, zmax


def _output_symmetry(zsym: bool, m_values) -> int:
    """The symmetry Agama's ``CylSpline`` constructor deduces from the grid in
    z and from the harmonics that are not identically zero."""
    sym = _ST_AXISYMMETRIC
    if not zsym:
        sym &= ~(_ST_ZREFL | _ST_REFL)
    for m in m_values:
        if m != 0:
            sym &= ~_ST_ZROT
        if m < 0:
            sym &= ~(_ST_YREFL | _ST_REFL)
        if (m < 0) != (m % 2 != 0):
            sym &= ~(_ST_XREFL | _ST_REFL)
    return sym


# ---------------------------------------------------------------------------
# the Green's function on the host (math_specfunc.cpp); the kernel has its own
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _legendre_tables() -> dict:
    """The tables of Agama's ``legendreQ``, read from the kernel source so that
    there is one copy of them."""
    text = _FIT_KERNEL_FILE.read_text()
    tables = {}
    for name in ("HYPERGEOM_0", "HYPERGEOM_I", "HYPERGEOM_1", "Q_PREFACTOR",
                 "X_THRESHOLD1", "X_THRESHOLD0"):
        body = re.search(r"CFIT_%s\[[^=]*=\s*\{(.*?)\};" % name, text, re.S).group(1)
        values = np.array([float(v) for v in re.findall(r"[-+0-9.eE]+", body)])
        tables[name] = values.reshape(_MMAX_HYPERGEOM + 1, -1).squeeze()
    return tables


def _padd(a, b):
    n = max(len(a), len(b))
    return [(a[k] if k < len(a) else 0) + (b[k] if k < len(b) else 0) for k in range(n)]


def _pmul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for k, ak in enumerate(a):
        for l, bl in enumerate(b):
            out[k + l] += ak * bl
    return out


def _peval(c, y):
    v = Fraction(0)
    for ck in reversed(c):
        v = v * y + ck
    return v


def _real_roots(c) -> list:
    """Real roots of a polynomial with exact coefficients (lowest order
    first), polished by Newton steps in exact arithmetic."""
    dc = [k * ck for k, ck in enumerate(c)][1:]
    roots = []
    for r in np.roots([float(ck) for ck in reversed(c)]):
        if abs(r.imag) > 1e-9 * max(1.0, abs(r.real)):
            continue
        r = Fraction(float(r.real))
        for _ in range(3):
            r = (r - _peval(c, r) / _peval(dc, r)).limit_denominator(10 ** 40)
        roots.append(r)
    return roots


def _deflate(c, r):
    """c(y) / (y - r) for a root r of c (the remainder is dropped)."""
    out = [Fraction(0)] * (len(c) - 1)
    carry = Fraction(0)
    for k in range(len(c) - 1, 0, -1):
        carry = c[k] + carry * r
        out[k - 1] = carry
    return out


def _rational_form(A, y_low: float):
    """A continued fraction of ``hypergeom_m``,

        F(x) = A0 + A1 / (x + A2 + A3 / (x + A4 + A5 / (x + A6 + A7 / (x + A8)))),

    as ``N(y) (y - r + delta) / (D(y) (y - r))`` with polynomials in
    y = 1 - x: twelve numbers, N[0..4], D[0..4] (lowest order first), r, delta.

    This is the form that survives single precision.  The fraction itself does
    not: its levels cancel (errors up to 1e-2 for m >= 8), while N and D have
    no roots on the interval and are sums of a few terms of similar size.  Some
    of the fractions hide a zero and a pole that nearly coincide just outside
    the interval (m = 10: at y = 1.0149, 1.3e-7 apart); expanded polynomials
    would lose there what the pair cancels, so such a pair is taken out of N
    and D and kept as the factor ``(y - r + delta) / (y - r)``.  Without one,
    r = -1 and delta = 0.  Coefficients come from exact rational arithmetic.
    """
    A = [Fraction(float(v)) for v in A]

    def lin(k):                                   # x + A_k = (1 + A_k) - y
        return [A[k] + 1, Fraction(-1)]

    P1 = lin(8)
    P2 = _padd(_pmul(lin(6), P1), [A[7]])
    P3 = _padd(_pmul(lin(4), P2), [A[5] * v for v in P1])
    P4 = _padd(_pmul(lin(2), P3), [A[3] * v for v in P2])
    N = _padd([A[0] * v for v in P4], [A[1] * v for v in P3])
    D = P4
    r, delta = Fraction(-1), Fraction(0)
    best = None
    for rd in _real_roots(D):
        distance = max(Fraction(y_low) - rd, rd - 1)          # from the interval [y_low, 1]
        for rn in _real_roots(N):
            if distance > 0 and abs(rn - rd) < distance / 1000:
                if best is None or abs(rn - rd) / distance < best[0]:
                    best = (abs(rn - rd) / distance, rn, rd)
    if best is not None:
        _, rn, rd = best
        N, D = _deflate(N, rn) + [Fraction(0)], _deflate(D, rd) + [Fraction(0)]
        r, delta = rd, rd - rn
    scale = max(abs(v) for v in D)
    return [float(v / scale) for v in N] + [float(v / scale) for v in D] + [float(r), float(delta)]


_FROW = 35          # CFIT_FROW of the kernel


@lru_cache(maxsize=1)
def _single_tables() -> np.ndarray:
    """The tables ``cfit_hypergeom_f`` reads, ``_FROW`` floats per order:
    the two continued fractions as :func:`_rational_form` (12 + 12), the
    logarithmic series (10) and the prefactor."""
    T = _legendre_tables()
    out = np.empty((_MMAX_HYPERGEOM + 1, _FROW))
    for m in range(_MMAX_HYPERGEOM + 1):
        out[m, 0:12] = _rational_form(T["HYPERGEOM_0"][m], 1 - T["X_THRESHOLD0"][m])
        out[m, 12:24] = _rational_form(T["HYPERGEOM_I"][m], 1 - T["X_THRESHOLD1"][m])
    out[:, 24:34] = T["HYPERGEOM_1"]
    out[:, 34] = T["Q_PREFACTOR"]
    return out.astype(np.float32)


def _hypergeom_single(m: int, x: np.ndarray, deriv: bool = False):
    """``cfit_hypergeom_f`` of the kernel in NumPy: F_m(x) in single precision
    (the branch and y = 1 - x from double precision), and dF_m/dx if asked."""
    T, S = _legendre_tables(), _single_tables()[m]
    f = np.float32
    x = np.asarray(x, dtype=float)
    y = (1 - x).astype(f)
    F = np.empty(x.shape, f)
    dF = np.empty(x.shape, f) if deriv else None
    near = ~(x < T["X_THRESHOLD1"][m])
    for A, sel in ((S[0:12], ~near & (x < T["X_THRESHOLD0"][m])),
                   (S[12:24], ~near & ~(x < T["X_THRESHOLD0"][m]))):
        ys = y[sel]
        N = A[0] + ys * (A[1] + ys * (A[2] + ys * (A[3] + ys * A[4])))
        D = A[5] + ys * (A[6] + ys * (A[7] + ys * (A[8] + ys * A[9])))
        yr = ys - A[10]
        yd = yr + A[11]
        q = f(1) / (D * yr)
        F[sel] = N * yd * q
        if deriv:
            dN = A[1] + ys * (f(2) * A[2] + ys * (f(3) * A[3] + ys * (f(4) * A[4])))
            dD = A[6] + ys * (f(2) * A[7] + ys * (f(3) * A[8] + ys * (f(4) * A[9])))
            dF[sel] = ((N * dD - dN * D) * yd + N * D * (A[11] / yr)) * (q / D)
    A = S[24:34]
    with np.errstate(all="ignore"):
        ys = y[near]
        y2 = ys * ys
        z = np.log(ys)
        F[near] = (A[0] + A[1] * z + (A[2] + A[3] * z) * ys
                   + (A[4] + A[5] * z + (A[6] + A[7] * z) * ys + (A[8] + A[9] * z) * y2) * y2)
        if deriv:
            dF[near] = (-A[1] / ys - (A[2] + A[3] + A[3] * z)
                        - (f(2) * A[4] + A[5] + f(2) * A[5] * z) * ys
                        - (f(3) * A[6] + A[7] + f(3) * A[7] * z
                           + (f(4) * A[8] + A[9] + f(4) * A[9] * z) * ys) * y2)
    return (F, dF) if deriv else F


def _hypergeom_m(m: int, x: np.ndarray, deriv: bool = False):
    """``hypergeom_m``: F_m(x), and dF_m/dx if asked."""
    T = _legendre_tables()
    x = np.asarray(x, dtype=float)
    F = np.empty_like(x)
    dF = np.empty_like(x) if deriv else None
    near = ~(x < T["X_THRESHOLD1"][m])
    for A, sel in ((T["HYPERGEOM_0"][m], ~near & (x < T["X_THRESHOLD0"][m])),
                   (T["HYPERGEOM_I"][m], ~near & ~(x < T["X_THRESHOLD0"][m]))):
        xs = x[sel]
        xA8 = xs + A[8]
        xA6 = xs + A[6] + A[7] / xA8
        xA4 = xs + A[4] + A[5] / xA6
        xA2 = xs + A[2] + A[3] / xA4
        F[sel] = A[0] + A[1] / xA2
        if deriv:
            dF[sel] = -A[1] / xA2 ** 2 * (1 - A[3] / xA4 ** 2 * (
                1 - A[5] / xA6 ** 2 * (1 - A[7] / xA8 ** 2)))
    A = T["HYPERGEOM_1"][m]
    with np.errstate(all="ignore"):
        y = 1 - x[near]
        y2 = y * y
        z = np.log(y)
        F[near] = (A[0] + A[1] * z + (A[2] + A[3] * z) * y
                   + (A[4] + A[5] * z + (A[6] + A[7] * z) * y + (A[8] + A[9] * z) * y2) * y2)
        if deriv:
            dF[near] = (-A[1] / y - (A[2] + A[3] + A[3] * z)
                        - (2 * A[4] + A[5] + 2 * A[5] * z) * y
                        - (3 * A[6] + A[7] + 3 * A[7] * z + (4 * A[8] + A[9] + 4 * A[9] * z) * y) * y2)
    return (F, dF) if deriv else F


def _legendre_q(m: int, u: np.ndarray, deriv: bool = False):
    """``math::legendreQ(m - 1/2, u)`` for 0 <= m <= 12, and dQ/du if asked."""
    u = np.asarray(u, dtype=float)
    with np.errstate(all="ignore"):
        prefactor = _legendre_tables()["Q_PREFACTOR"][m] / np.sqrt(u) / u ** m
        if not deriv:
            return prefactor * _hypergeom_m(m, 1 / (u * u))
        F, dF = _hypergeom_m(m, 1 / (u * u), True)
        Q = prefactor * F
        return Q, (-(m + 0.5) * Q + prefactor * dF * (-2 / (u * u))) / u


def _harmonic_weights_reference(pos, mass, indices) -> dict:
    """``computeAzimuthalHarmonicsFromParticles`` in NumPy: {m: weights}."""
    pos = np.asarray(pos, dtype=float)
    mass = np.asarray(mass, dtype=float)
    mmax = max(abs(m) for m in indices)
    phi = np.arctan2(pos[:, 1], pos[:, 0])
    # math::trigMultiAngle
    alpha, beta = 2 * np.sin(phi / 2) ** 2, np.sin(phi)
    cos1, sin1 = np.ones_like(phi), np.zeros_like(phi)
    cosm, sinm = {}, {}
    for k in range(1, mmax + 1):
        cos1, sin1 = (cos1 - (alpha * cos1 + beta * sin1),
                      sin1 - (alpha * sin1 - beta * cos1))
        cosm[k], sinm[k] = cos1, sin1
    return {m: mass * (1.0 if m == 0 else 2 * cosm[m] if m > 0 else 2 * sinm[-m])
            for m in indices}


def _node_sums_reference(R, z, weights: dict, gridR, gridz, zsym: bool, derivs: bool = False):
    """``computePotentialCoefsFromParticles`` in NumPy, for G = 1.

    A plain transcription of Agama's loops (vectorised over particles), kept as
    the reference the GPU kernel is tested against; its cost is that of
    Agama's on one core.

    Returns ``(Phi, dPhidR, dPhidz)``, each ``{m: (nR, nz) array}``; the last
    two are ``None`` unless *derivs*.
    """
    R = np.asarray(R, dtype=float)
    z = np.asarray(z, dtype=float)
    inside = ~((R > gridR[-1]) | (np.abs(z) > gridz[-1]))
    R, z = R[inside], z[inside]
    nq = 3 if derivs else 1
    out = [{m: np.zeros((len(gridR), len(gridz))) for m in weights} for _ in range(nq)]
    for m, w in weights.items():
        w = np.asarray(w, dtype=float)[inside]
        for iR, R0 in enumerate(gridR):
            for iz, z0 in enumerate(gridz):
                values = np.zeros((nq, R.size))
                for zp in ((z, -z) if zsym else (z,)):
                    with np.errstate(all="ignore"):
                        t = R * R + R0 * R0 + (z0 - zp) ** 2
                        normal = (R > 0) & (R0 > 0)
                        Rn, tn, dzn = R[normal], t[normal], (z0 - zp)[normal]
                        sq = 1 / (math.pi * np.sqrt(Rn * R0))
                        u = tn / (2 * Rn * R0)
                        if derivs:
                            Q, dQ = _legendre_q(abs(m), u, True)
                        else:
                            Q, dQ = _legendre_q(abs(m), u), 0.0
                        ok = np.isfinite(Q + dQ)
                        wn = w[normal]
                        add = np.zeros((nq, R.size))
                        sel = np.flatnonzero(normal)[ok]
                        add[0, sel] = (-sq * wn * Q)[ok]
                        if derivs:
                            add[1, sel] = (-sq * wn * (dQ / Rn - (Q / 2 + u * dQ) / R0))[ok]
                            add[2, sel] = (-sq * wn * dQ * dzn / (Rn * R0))[ok]
                        if m == 0:
                            axis = ~normal
                            s = 1 / np.sqrt(t[axis])
                            good = np.isfinite(s)
                            sel = np.flatnonzero(axis)[good]
                            add[0, sel] = (-w[axis] * s)[good]
                            if derivs:
                                add[2, sel] = (w[axis] * s * (z0 - zp)[axis] / t[axis])[good]
                        values += add
                if zsym:
                    values *= 0.5
                for q in range(nq):
                    out[q][m][iR, iz] = values[q].sum()
    return (out[0], out[1], out[2]) if derivs else (out[0], None, None)


# ---------------------------------------------------------------------------
# the GPU kernels
# ---------------------------------------------------------------------------

def _get_fit_module(single: bool = False, derivs: bool = False):
    """The compiled kernels; *single* evaluates the m != 0 terms in single
    precision, *derivs* adds dPhi/dR and dPhi/dz."""
    require_cupy("fit_cylspline_gpu")
    key = (bool(single), bool(derivs))
    if key not in _FIT_MODULES:
        if not _FIT_KERNEL_FILE.exists():
            raise FileNotFoundError(
                f"CUDA kernel file not found: {_FIT_KERNEL_FILE}\n"
                "Expected _cylspline_fit_kernel.cu in the same directory as "
                "_fit_cylspline.py.")
        # no --use_fast_math: the tests for NaN and infinity are relied upon
        options = ("-std=c++14",) + (("-DCFIT_SINGLE",) if single else ()) \
            + (("-DCFIT_DERIVS",) if derivs else ())
        _FIT_MODULES[key] = cp.RawModule(
            code=_FIT_KERNEL_FILE.read_text(), backend="nvcc", options=options)
    return _FIT_MODULES[key]


def _node_sums_gpu(mod, d_geom, d_hw, gridR, gridz, zsym, mlist, ccol, scol, nc,
                   wunit, single, derivs, lanes=None, info=None):
    """Launch ``cfit_nodes`` and return the sums as a host array
    ``(nz, nR, nq, 1 + nc)``: minus the potential (and its derivatives) for
    G = 1, before the halving that z-symmetry calls for."""
    n = int(d_geom.shape[0])
    nR, nz = len(gridR), len(gridz)
    n_nodes = nR * nz
    nq = 3 if derivs else 1
    width = nq * (1 + nc)
    if lanes is None:
        lanes = (_TARGET_THREADS // n_nodes) // 32 * 32
        lanes = max(32, min(_MAX_LANES, lanes, -(-n // 32) * 32))
    node = np.empty((nz, nR, 2))
    node[..., 0] = gridR[None, :]
    node[..., 1] = gridz[:, None]
    d_node = cp.asarray(node.reshape(-1, 2))
    d_int = cp.asarray(np.concatenate([mlist, ccol, scol]).astype(np.int32))
    nm = len(mlist)
    d_ftab = cp.asarray(_single_tables()) if single else cp.zeros(1, dtype=cp.float32)
    out = cp.zeros((n_nodes, lanes, width), dtype=cp.float64)
    # several launches when there is much to do, so that none of them runs long
    work_per_node = float(n) * (2 if zsym else 1) * nm
    step = int(max(1, min(n_nodes, _LAUNCH_WORK // max(work_per_node, 1.0))))
    kernel = mod.get_function("cfit_nodes")
    for k0 in range(0, n_nodes, step):
        k1 = min(n_nodes, k0 + step)
        kernel(*_launch_shape((k1 - k0) * lanes, 128),
               (d_geom, d_hw, np.int64(n), d_node[k0:k1], np.int32(k1 - k0), np.int32(lanes),
                np.int32(zsym), d_int[:nm], d_int[nm:2 * nm], d_int[2 * nm:], np.int32(nm),
                np.int32(nc), np.float64(wunit), d_ftab, out[k0:k1]))
        if step < n_nodes:
            cp.cuda.Stream.null.synchronize()
    sums = cp.asnumpy(out.sum(axis=1))
    if info is not None:
        info.update(lanes=int(lanes), threads=int(n_nodes * lanes),
                    launches=-(-n_nodes // step))
    return sums.reshape(nz, nR, nq, 1 + nc)


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def fit_cylspline_gpu(
    pos,
    mass,
    *,
    mmax: int = 6,
    symmetry=None,
    gridSizeR: int = 25,
    gridSizez: int = 25,
    rmin: float = 0.0,
    rmax: float = 0.0,
    zmin: float = 0.0,
    zmax: float = 0.0,
    useDerivs: bool = False,
    precision: str = "float64",
    G: float = G_AGAMA,
    _timing: dict | None = None,
    _lanes: int | None = None,
) -> CylSplineCoefs:
    """
    Fit a CylSpline (azimuthal-harmonic) potential expansion to particles on the GPU.

    A GPU port of ``agama.Potential(type='CylSpline', particles=(pos, mass), ...)``:
    same algorithm, same parameters and defaults.  The potential of the
    particles is summed directly at the nodes of a grid in the meridional
    plane, one sum per azimuthal harmonic; the sums run on the GPU.

    Parameters
    ----------
    pos : array_like, shape (N, 3)
        Particle positions [kpc] relative to the expansion centre, with the
        symmetry axis of the grid along z.  NumPy or CuPy; arrays already on
        the GPU are used in place.
    mass : array_like, shape (N,), or float
        Particle masses [Msun].  Particles with zero mass are ignored.  A
        scalar gives every particle that mass.
    mmax : int, optional
        Order of the expansion in ``phi``, at most 12.  Default 6.
    symmetry : str or int
        Symmetry imposed on the expansion, as in Agama: the first letter of
        ``'Axisymmetric'``, ``'Triaxial'``, ``'Bisymmetric'``, ``'Reflection'``
        or ``'None'`` (case-insensitive; ``'Spherical'`` acts as axisymmetric),
        or a numeric code 0-63 that combines Agama's ``coord::SymmetryType``
        bits.  It selects the harmonics that are computed and, through its
        z-reflection bit, whether the grid covers z >= 0 only (every particle
        is then also taken at -z).  Required.
    gridSizeR, gridSizez : int, optional
        Number of grid nodes in R (the first one is R = 0) and in z >= 0 (the
        first one is z = 0).  Default 25 each.  Without z-reflection symmetry
        the grid in z is mirrored and has ``2 * gridSizez - 1`` nodes.
    rmin, rmax : float, optional
        Radii of the first node beyond R = 0 and of the last node [kpc].  0
        (the default) chooses the value from the particle distribution, as
        Agama does.
    zmin, zmax : float, optional
        The same for the grid in z; 0 (the default) copies ``rmin`` / ``rmax``.
    useDerivs : bool, optional
        Also compute ``dPhi/dR`` and ``dPhi/dz`` at the nodes (returned in
        ``dphi_dR`` / ``dphi_dz``, written by ``to_coef_string`` as two more
        sections, which make Agama interpolate with quintic instead of cubic
        splines).  Default ``False``, which is what Agama's Python interface
        does for particles.
    precision : {'float64', 'float32'}, optional
        Arithmetic of the m != 0 terms.  ``'float64'`` (default) is double
        precision throughout.  With ``'float32'`` the Green's function of the
        m != 0 terms is evaluated in single precision and added up in double,
        64 particles at a time; the geometry and the m = 0 term stay in
        double.  See Notes for the accuracy.
    G : float, optional
        Gravitational constant.  Default is Agama's value for
        (Msun, kpc, km/s), so ``phi`` is in (km/s)^2.  Use 1 for
        dimensionless N-body units.

    Returns
    -------
    CylSplineCoefs
        ``phi[m]`` with shape ``(gridSizeR, nz)`` for every harmonic m that the
        symmetry allows and that is not identically zero, exactly as
        :func:`~nbody_streams.agama_helper.read_coefs` returns for a file
        exported by Agama; ``z_grid`` covers z >= 0 (``nz = gridSizez``) under
        z-reflection symmetry and is mirrored otherwise.  Pass it to
        :func:`~nbody_streams.agama_helper.PotentialGPU`, call
        ``.materialize_potential()``, or write it with ``.to_coef_string()``.

    Raises
    ------
    ImportError
        If CuPy is not installed.
    ValueError
        For invalid grid or expansion parameters, an unspecified symmetry,
        ``mmax > 12``, no massive particles, a massive particle at R = z = 0,
        or non-finite input.

    Notes
    -----
    Particles outside the grid (``R > rmax`` or ``|z| > zmax``) are left out of
    the sums, as in Agama: choose the grid to enclose the particles.

    A particle that lies exactly on the ring of a grid node does not
    contribute to that node (its own potential is infinite there); Agama
    drops the term the same way.  There is no softening.

    Agreement with Agama on the same particles is at the level of rounding,
    ~1e-13 of the m = 0 term at the same node; see the module docstring for
    what limits it.  The Green's function itself is Agama's approximation,
    accurate to ~1e-8 (m = 0) to a few 1e-6 (m = 12).

    ``precision='float32'`` changes the m != 0 terms by 1e-7 to 6e-7 of their
    own size (a few 1e-9 of the m = 0 term) and leaves m = 0 unchanged.

    Examples
    --------
    >>> from nbody_streams import agama_helper as ah
    >>> coefs = ah.fit_cylspline_gpu(pos, mass, mmax=4, symmetry='t')
    >>> pot = ah.PotentialGPU(coefs)               # evaluate on the GPU
    >>> acc = pot.force(pos)
    """
    require_cupy("fit_cylspline_gpu")
    clock = time.perf_counter
    t_start = clock()

    # --- arguments (CylSpline::create) ----------------------------------------
    mmax = int(mmax)
    gridSizeR, gridSizez = int(gridSizeR), int(gridSizez)
    rmin, rmax, zmin, zmax = float(rmin), float(rmax), float(zmin), float(zmax)
    sym = _parse_symmetry(symmetry)
    if sym == _ST_UNKNOWN:
        raise ValueError("CylSpline: symmetry is not specified")
    if precision not in ("float64", "float32"):
        raise ValueError(f"precision must be 'float64' or 'float32'; got {precision!r}")
    if (gridSizeR < 2 or gridSizez < 2 or not rmin >= 0 or not rmax >= 0
            or not zmin >= 0 or not zmax >= 0
            or (rmin != 0 and rmax != 0 and not rmax > rmin)
            or (zmin != 0 and zmax != 0 and not zmax > zmin)
            or not math.isfinite(rmax) or not math.isfinite(zmax)):
        raise ValueError("CylSpline: invalid grid parameters")
    if gridSizeR * (2 * gridSizez - 1) > (1 << 20):
        raise ValueError("CylSpline: fit_cylspline_gpu supports grids of up to 2**20 nodes")
    zsym = _has(sym, _ST_ZREFL)
    if _has(sym, _ST_ZROT):
        mmax = 0
    if mmax < 0:
        raise ValueError("CylSpline: mmax should be non-negative")
    indices = _azimuthal_indices(mmax, sym)
    if max(abs(m) for m in indices) > _MMAX_HYPERGEOM:
        raise ValueError(
            f"CylSpline: fit_cylspline_gpu supports mmax up to {_MMAX_HYPERGEOM}; beyond "
            "that Agama evaluates the Legendre function with GSL's hypergeometric series, "
            "which is not ported")
    harmonics = [m for m in indices if m != 0]          # columns of the weight table
    nc = len(harmonics)
    single = precision == "float32" and nc > 0
    derivs = bool(useDerivs)

    d_xyz = cp.ascontiguousarray(cp.asarray(pos), dtype=cp.float64)
    if d_xyz.ndim != 2 or d_xyz.shape[1] != 3:
        raise ValueError(f"pos must have shape (N, 3); got {d_xyz.shape}")
    n = int(d_xyz.shape[0])
    if n == 0:
        raise ValueError("CylSpline: no particles provided as input")
    d_mass = cp.asarray(mass, dtype=cp.float64)
    if d_mass.ndim == 0:
        d_mass = cp.full(n, d_mass, dtype=cp.float64)
    d_mass = cp.ascontiguousarray(d_mass)
    if d_mass.shape != (n,):
        raise ValueError(f"mass must be a scalar or have shape ({n},); got {d_mass.shape}")
    if _timing is not None:
        cp.cuda.Stream.null.synchronize()
    t_upload = clock()

    # --- grid (chooseGridRadii, createNonuniformGrid) -------------------------
    mod = _get_fit_module(single, derivs)
    classify = mod.get_function("cfit_classify")
    d_flag = cp.empty(n, dtype=cp.uint8)

    def run_classify(Rlim, zlim, d_r2=None):
        classify(*_launch_shape(n),
                 (d_xyz, d_mass, np.int64(n), np.float64(Rlim), np.float64(zlim), d_flag,
                  d_r2 if d_r2 is not None else np.intp(0)))
        counts = cp.asnumpy(cp.bincount(d_flag, minlength=6))
        if counts[2]:
            raise ValueError("CylSpline: particle masses must be finite")
        if counts[4]:
            raise ValueError("CylSpline: positions of massive particles must be finite")
        if counts[0] + counts[5] == 0:
            raise ValueError("CylSpline: no particles provided as input")
        if counts[3]:
            raise ValueError("CylSpline: no massive particles at r=0 allowed")
        return counts

    explicit = rmin != 0 and rmax != 0 and zmin != 0 and zmax != 0
    if not explicit:
        need_radii = rmin == 0 or rmax == 0
        d_r2 = cp.empty(n, dtype=cp.float64) if need_radii else None
        nbody = int(run_classify(math.inf, math.inf, d_r2)[0])

        def radius_of_rank(ranks):
            d_r2.sort()                         # particles that do not count were given r = inf
            return [math.sqrt(v) for v in cp.asnumpy(d_r2[cp.asarray(ranks)])]

        rmin, rmax, zmin, zmax = _grid_extent(gridSizeR, gridSizez, rmin, rmax, zmin, zmax,
                                              nbody, radius_of_rank)
        del d_r2
    if not (rmin > 0 and rmax > rmin and zmin > 0 and zmax > zmin
            and math.isfinite(rmax) and math.isfinite(zmax)):
        raise ValueError(f"CylSpline: invalid grid parameters (R in [{rmin}, {rmax}], "
                         f"z in [{zmin}, {zmax}])")
    gridR = _nonuniform_grid(gridSizeR, rmin, rmax)
    gridz = _nonuniform_grid(gridSizez, zmin, zmax)
    if not zsym:
        gridz = _mirror_grid(gridz)
    counts = run_classify(rmax, zmax)
    if _timing is not None:
        cp.cuda.Stream.null.synchronize()
    t_grid = clock()

    # --- weights of every particle (computeAzimuthalHarmonicsFromParticles) ----
    d_idx = cp.flatnonzero(d_flag == 0)
    n_used = int(d_idx.shape[0])
    mlist = sorted({abs(m) for m in indices})
    ccol = [harmonics.index(m) if m in harmonics else -1 for m in mlist]
    scol = [harmonics.index(-m) if m and -m in harmonics else -1 for m in mlist]
    ccol[0] = scol[0] = -1
    nR, nz = len(gridR), len(gridz)
    nq = 3 if derivs else 1
    info: dict = {}
    wunit = 1.0
    if n_used:
        if single:
            wunit = float(cp.abs(d_mass[d_idx]).max())
        d_geom = cp.empty((n_used, 3), dtype=cp.float64)
        d_hw = cp.empty((n_used, max(nc, 1)), dtype=cp.float32 if single else cp.float64)
        mod.get_function("cfit_pack")(
            *_launch_shape(n_used),
            (d_xyz, d_mass, d_idx, np.int64(n_used),
             cp.asarray(np.asarray(harmonics + [0], dtype=np.int32)), np.int32(nc),
             np.int32(max(mlist)), np.float64(wunit), d_geom, d_hw))
    if _timing is not None:
        cp.cuda.Stream.null.synchronize()
    t_harm = clock()

    # --- sums over particles at the nodes (computePotentialCoefsFromParticles) --
    if n_used:
        sums = _node_sums_gpu(mod, d_geom, d_hw, gridR, gridz, zsym, mlist, ccol, scol, nc,
                              wunit, single, derivs, lanes=_lanes, info=info)
    else:
        sums = np.zeros((nz, nR, nq, 1 + nc))
    t_sums = clock()

    # --- coefficients -----------------------------------------------------------
    scale = -G * (0.5 if zsym else 1.0)
    tables = scale * np.transpose(sums, (2, 3, 1, 0)) + 0.0     # (nq, column, nR, nz); no -0
    if not np.all(np.isfinite(tables)):
        # the only way to an infinite sum: a point mass seen from zero distance
        raise ValueError(
            "CylSpline: the potential is not finite at a grid node on the z axis: a massive "
            "particle lies exactly on that node (Agama fails on this input, too)")
    column = {0: 0, **{m: 1 + c for c, m in enumerate(harmonics)}}
    # like Agama, keep m = 0 and every other harmonic that is not identically zero
    m_values = sorted(m for m in indices if m == 0 or np.any(tables[0, column[m]] != 0))
    phi = {m: np.ascontiguousarray(tables[0, column[m]]) for m in m_values}
    dphi_dR = dphi_dz = None
    if derivs:
        dphi_dR = {m: np.ascontiguousarray(tables[1, column[m]]) for m in m_values}
        dphi_dz = {m: np.ascontiguousarray(tables[2, column[m]]) for m in m_values}
    sym_out = _output_symmetry(zsym, m_values)
    coefs = CylSplineCoefs(
        m_values=m_values,
        R_grid=gridR,
        z_grid=gridz,
        phi=phi,
        metadata={"type": "CylSpline", "gridSizeR": nR, "gridSizez": nz, "mmax": mmax,
                  "symmetry": _SYM_NAMES.get(sym_out, str(sym_out))},
        dphi_dR=dphi_dR,
        dphi_dz=dphi_dz,
    )
    if _timing is not None:
        t_end = clock()
        _timing.update(
            upload=t_upload - t_start, grid=t_grid - t_upload, harmonics=t_harm - t_grid,
            sums=t_sums - t_harm, post=t_end - t_sums, total=t_end - t_start,
            n_used=n_used, n_outside=int(counts[5]), n_massless=int(counts[1]),
            nodes=nR * nz, orders=len(mlist), harmonics_fitted=1 + nc, **info,
        )
    return coefs
