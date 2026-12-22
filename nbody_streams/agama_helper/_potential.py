"""
_potential.py
~~~~~~~~~~~~~~~~
GPU-accelerated evaluation of Agama potentials using CuPy.

Kernels live in ``_*_kernel.cu`` compiled once via ``cp.RawModule``
with nvcc and ``--use_fast_math``.

API mirrors agama.Potential:
    .potential(xyz, t=0.)   -> (N,)      [km/s]^2
    .force(xyz, t=0.)       -> (N,3)     [km/s]^2/kpc    (= -gradPhi)
    .density(xyz, t=0.)    -> (N,)      [Msol/kpc^3]
    .forceDeriv(xyz, t=0.)  -> (force(N,3), deriv(N,6))
                               deriv[i] = [dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]
                               (matches agama.Potential.forceDeriv exactly)
    .evalDeriv(xyz, t=0.)   -> (phi(N,), force(N,3), deriv(N,6))

All methods accept:
    - CuPy or NumPy arrays
    - Shape (3,) for a single point  -> output shape is squeezed accordingly
    - Shape (N,3) for N points

Units (Agama convention): mass=Msol, length=kpc, velocity=km/s
    PHI in (km/s)^2,  force in (km/s)^2/kpc,  rho in Msol/kpc^3

Spline accuracy: Agama-compatible quintic splines with log-scaling of the
radial coefficients (replicates MultipoleInterp1d from potential_multipole.cpp).
Requires dPhi/dr data : use _DR coefficient files.

Requirements:
    CuPy >= 10.0,  nvcc accessible,  CUDA GPU
    scipy (for quintic spline construction and Lambert W : falls back to
    invPhi0=0 if unavailable, still quintic but without inner asymptote scaling)

CuPy is an optional dependency of the package.  This module imports fine
without it --- everything that does not touch the GPU (``_GPUPotBase``,
``_AgamaTimeSpline``, the CPU spline preprocessing helpers) keeps working, and
any GPU call raises a descriptive ImportError instead.
"""

from __future__ import annotations

import math
import os
import tempfile
import uuid
import warnings
from bisect import bisect_right
from pathlib import Path
from typing import Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# CuPy guard
# ---------------------------------------------------------------------------
# CuPy is optional: this module must stay importable on CPU-only installs so
# that ``agama_helper``'s NumPy-only readers/loaders keep working.  Without
# CuPy, ``cp`` is a stub that raises a descriptive ImportError as soon as a GPU
# code path is touched (see _cupy.py).

try:
    from .._constants import G_DEFAULT as _G_AGAMA
    from ._cupy import cp, require_cupy
except ImportError:                             # direct script execution
    from nbody_streams._constants import G_DEFAULT as _G_AGAMA
    from _cupy import cp, require_cupy          # noqa: E402

# ---------------------------------------------------------------------------
# Compile the CUDA module once (lazy, cached on first use)
# ---------------------------------------------------------------------------

_KERNEL_FILE = Path(__file__).parent / "_multipole_potential_kernel.cu"
_MODULE: cp.RawModule | None = None

_CYLSPL_KERNEL_FILE = Path(__file__).parent / "_cylspl_potential_kernel.cu"
_CYLSPL_MODULE: cp.RawModule | None = None

# Radius-sort threshold.
# On modern GPUs (L40/A100 with 96 MB L2 cache), the poly array for any
# realistic lmax fits entirely in L2 without sorting.  argsort+scatter adds
# ~0.15 ms at N=100k and ~0.76 ms at N=1M : pure overhead with no cache benefit.
# Sorting would only help if poly_size > GPU L2, which requires lmax > ~50 or
# a grid with >100k nodes.  Set to a very large value to disable effectively.
_SORT_THRESHOLD = 999_999_999


# ---------------------------------------------------------------------------
# Mixin : shared by all GPU potential classes
# ---------------------------------------------------------------------------

class _GPUPotBase:
    """
    Mixin giving every GPU potential class ``+`` composition and ``sum()`` support.

    ``pot_a + pot_b``  ->  ``CompositePotentialGPU([pot_a, pot_b])``
    ``pot_a + composite``  ->  flattened composite (avoids nesting)
    ``sum([pot_a, pot_b, pot_c])``  ->  works via ``__radd__(0)``

    Also the single choke point for the optional CuPy dependency: instantiating
    *any* GPU potential without CuPy fails immediately with a clear message
    rather than deep inside a kernel launch.
    """
    def __new__(cls, *args, **kwargs):
        require_cupy(cls.__name__)
        return super().__new__(cls)

    def __add__(self, other):
        from_self  = self._components  if isinstance(self,  CompositePotentialGPU) else [self]
        from_other = other._components if isinstance(other, CompositePotentialGPU) else [other]
        return CompositePotentialGPU(from_self + from_other)

    def __radd__(self, other):
        if other == 0:          # support sum([pot1, pot2, ...])
            return self
        return NotImplemented


def _get_module() -> cp.RawModule:
    global _MODULE
    if _MODULE is None:
        require_cupy("Multipole GPU kernels")
        if not _KERNEL_FILE.exists():
            raise FileNotFoundError(
                f"CUDA kernel file not found: {_KERNEL_FILE}\n"
                "Expected _multipole_potential_kernel.cu in the same directory as _potential.py."
            )
        _MODULE = cp.RawModule(
            code=_KERNEL_FILE.read_text(),
            backend="nvcc",
            options=("--use_fast_math", "-std=c++14"),
        )
    return _MODULE


def _get_kernel(name: str) -> cp.RawKernel:
    return _get_module().get_function(name)


def _get_cylspl_module() -> cp.RawModule:
    global _CYLSPL_MODULE
    if _CYLSPL_MODULE is None:
        require_cupy("CylSpline GPU kernels")
        if not _CYLSPL_KERNEL_FILE.exists():
            raise FileNotFoundError(
                f"CylSpline CUDA kernel file not found: {_CYLSPL_KERNEL_FILE}\n"
                "Expected _cylspl_potential_kernel.cu in the same directory as _potential.py."
            )
        # -Xptxas -O0: disable PTX-level (ptxas) optimizations on sm_90+.
        # Required on sm_90 (Hopper) with CUDA 12/13: the ptxas optimizer
        # miscompiles the bicubic Hermite evaluation loop in this kernel,
        # producing catastrophically wrong potential values for interior grid
        # cells (while grid-node evaluations remain exact).  -G (full debug)
        # and -Xptxas -O0 both suppress the bug; -Xptxas -O0 is cheaper
        # because it only disables PTX assembly-time optimizations, not
        # nvcc-level transformations.  Earlier architectures are not affected
        # and keep the optimizer: on an RTX 3080 (sm_86) -O0 makes the m12i
        # mmax=8 force 17% slower in float64 and 80% slower in float32.
        options = ("--use_fast_math", "-std=c++14")
        if int(cp.cuda.Device().compute_capability) >= 90:
            options += ("-Xptxas", "-O0")
        _CYLSPL_MODULE = cp.RawModule(
            code=_CYLSPL_KERNEL_FILE.read_text(),
            backend="nvcc",
            options=options,
        )
    return _CYLSPL_MODULE


def _get_cylspl_kernel(name: str) -> cp.RawKernel:
    return _get_cylspl_module().get_function(name)


# ---------------------------------------------------------------------------
# Physical constants (Agama units: Msol, kpc, km/s)
# ---------------------------------------------------------------------------

_INV_4PIG = 1.0 / (4.0 * math.pi * _G_AGAMA)      # Msol kpc^-1 (km/s)^-2

_THREADS_PER_BLOCK = 256


# ---------------------------------------------------------------------------
# Helpers: normalise xyz input / squeeze output
# ---------------------------------------------------------------------------

def _prep_xyz(xyz) -> Tuple[cp.ndarray, bool]:
    """Accept (3,) or (N,3) numpy/cupy array. Returns (cp float64 (N,3), was_single)."""
    xyz = cp.asarray(xyz, dtype=cp.float64)
    if xyz.ndim == 1:
        if xyz.shape[0] != 3:
            raise ValueError(f"Single-point xyz must have shape (3,), got {xyz.shape}")
        return xyz.reshape(1, 3), True
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N,3), got {xyz.shape}")
    return cp.ascontiguousarray(xyz), False


# ---------------------------------------------------------------------------
# CPU preprocessing helpers (quintic spline + log-scaling)
# ---------------------------------------------------------------------------

def _power_law_coefs(Phi1, Phi2, dPhi1, r1, r2, v, s0):
    """
    Three-parameter power-law continuation of harmonics beyond the grid,

        Phi(r) = U (r/r1)^s + W (r/r1)^v      (U (r/r1)^s ln(r/r1) if s == v),

    from Phi at the edge node r1 and the next node r2 and dPhi/dr at r1.
    ``v`` is ``l`` for the inward and ``-l-1`` for the outward continuation;
    ``s0`` is the slope of the l=0 term on the same side, which the other
    terms may not overtake.  Vectorised over harmonics.

    Port of the second half of ``computeExtrapolationCoefs`` in Agama's
    ``potential_multipole.cpp``.  Returns ``s, U, W``.
    """
    from scipy.special import lambertw

    Phi1, Phi2, dPhi1, v = (np.asarray(a, dtype=np.float64) for a in (Phi1, Phi2, dPhi1, v))
    lnr = np.log(r2 / r1)
    num1, num2, den1, den2 = r1 * dPhi1, v * Phi1, Phi1, Phi2 * np.exp(-v * lnr)
    safety = 100.0 * np.finfo(np.float64).eps
    with np.errstate(all="ignore"):
        A = lnr * (num1 - num2) / (den1 - den2)
        # no solution, or one dominated by rounding: keep only the W term
        bad = (~np.isfinite(A) | (A >= 0)
               | (np.abs(num1 - num2) < np.maximum(np.abs(num1), np.abs(num2)) * safety)
               | (np.abs(den1 - den2) < np.maximum(np.abs(den1), np.abs(den2)) * safety))
        Ag = np.where(bad, -0.5, A)
        # x = (s-v) ln(r2/r1) solves x = A (1 - exp(x)).  x = 0 is always a
        # solution; the other one is on the branch of W that A itself is not on.
        arg = Ag * np.exp(Ag)
        lw = np.where(Ag > -1.0, np.real(lambertw(arg, k=-1)), np.real(lambertw(arg, k=0)))
        s = np.where(np.abs(Ag + 1.0) < np.sqrt(np.finfo(np.float64).eps), v, v + (Ag - lw) / lnr)
        s = np.where((v >= 0) & ~np.isfinite(s), 2.0, s)                 # constant-density core
        s = np.where((v < 0) & (~np.isfinite(s) | (s >= 0)), -2.0, s)    # rho ~ r^-4 outside
        s = np.where(v > 0, np.maximum(s, s0), s)
        s = np.where(v < -1, np.minimum(s, s0), s)
        deg = s == v
        dsv = np.where(deg, 1.0, s - v)
        U = np.where(deg, r1 * dPhi1 - v * Phi1, (r1 * dPhi1 - v * Phi1) / dsv)
        W = np.where(deg, Phi1, (r1 * dPhi1 - s * Phi1) / (-dsv))
    return np.where(bad, 0.0, s), np.where(bad, 0.0, U), np.where(bad, Phi1, W)


def _central_coefs(Phi1, Phi2, dPhi1, dPhi2, r1, r2):
    """
    Inward continuation of the l=0 term: ``s, U, W, Q`` of

        Phi(r) = W + U (r/r1)^s + Q (r/r1)^2,

    i.e. a density ``rho ~ r^(s-2) + const``, from Phi and dPhi/dr at the first
    two nodes.  Used when it has a solution with s > 2 and a density of one
    sign; otherwise Q = 0 and the three-parameter form of
    :func:`_power_law_coefs` is used.

    Port of the first half of ``computeExtrapolationCoefs`` (v = 0) in Agama's
    ``potential_multipole.cpp``.
    """
    from scipy.optimize import brentq

    eps = np.finfo(np.float64).eps
    ratio, coef = r2 / r1, (Phi2 - Phi1) / r1

    def fnc(s):
        rs = ratio ** (s - 1.0)
        return (coef * (rs - ratio) + (dPhi2 - dPhi1 * rs) * 0.5 * (ratio * ratio - 1.0)
                + (dPhi1 * ratio - dPhi2) * (ratio * rs - 1.0) / s)

    lo, hi = 2.0 + 3.0 * np.sqrt(eps), 8.0        # s = 2 is always a root
    with np.errstate(all="ignore"):
        flo, fhi = fnc(lo), fnc(hi)
        if np.isfinite(flo) and np.isfinite(fhi) and flo * fhi <= 0.0:
            s = brentq(fnc, lo, hi, xtol=1e-15, rtol=4.0 * eps)
            rs = ratio ** (s - 1.0)
            U = (dPhi2 * r1 - dPhi1 * r2) / (rs - ratio) / s
            Q = (dPhi1 * rs - dPhi2) * r1 / (rs - ratio) * 0.5
            # accept only if the density has one sign between r = 0 and r1
            if 6.0 * Q * (6.0 * Q + s * (s + 1.0) * U) > 0.0:
                return float(s), float(U), float(Phi1 - U - Q), float(Q)
    s, U, W = _power_law_coefs(Phi1, Phi2, dPhi1, r1, r2, 0.0, np.nan)
    return float(s), float(U), float(W), 0.0


def _asymptotes(r_grid: np.ndarray, phi: np.ndarray, dphi_dr: np.ndarray,
                lm_l: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Power-law continuation of every harmonic inside the first and outside the
    last radial node (Agama's ``initAsympt`` / ``PowerLawMultipole``).

    Parameters
    ----------
    r_grid : (nR,)        radial nodes
    phi, dphi_dr : (nR, n_lm)   coefficients and their radial derivatives,
        column 0 being the l=0 term
    lm_l : (n_lm,)        l of each column

    Returns
    -------
    asym : (1 + 6 n_lm,) float64
        ``[Q, (s, U, W) per column inside, (s, U, W) per column outside]``, the
        layout ``multipole_asym_term`` reads.
    invPhi0 : float
        1 / Phi_0(r=0) when the central potential is finite and deeper than at
        every node, else 0: the constant of Agama's log-scaling of the l=0 term.
    """
    n_lm = phi.shape[1]
    l = np.asarray(lm_l, dtype=np.float64)
    inner = np.zeros((n_lm, 3))
    outer = np.zeros((n_lm, 3))

    s0, U0, W0, Q = _central_coefs(phi[0, 0], phi[1, 0], dphi_dr[0, 0], dphi_dr[1, 0],
                                   r_grid[0], r_grid[1])
    inner[0] = s0, U0, W0
    if n_lm > 1:
        inner[1:] = np.column_stack(_power_law_coefs(
            phi[0, 1:], phi[1, 1:], dphi_dr[0, 1:], r_grid[0], r_grid[1], l[1:], s0))
    so, Uo, Wo = _power_law_coefs(phi[-1, :1], phi[-2, :1], dphi_dr[-1, :1],
                                  r_grid[-1], r_grid[-2], -1.0, np.nan)
    outer[0] = so[0], Uo[0], Wo[0]
    if n_lm > 1:
        outer[1:] = np.column_stack(_power_law_coefs(
            phi[-1, 1:], phi[-2, 1:], dphi_dr[-1, 1:], r_grid[-1], r_grid[-2],
            -l[1:] - 1.0, so[0]))

    invPhi0 = 1.0 / W0 if s0 > 0 else 0.0
    # a potential that is not monotonic cannot follow its central power law
    if np.any(phi[:, 0] * invPhi0 >= 1.0):
        invPhi0 = 0.0
    asym = np.concatenate([[Q], inner.ravel(), outer.ravel()]).astype(np.float64)
    return asym, float(invPhi0)


def _solve_quintic_d2(logr: np.ndarray,
                      phi_sc: np.ndarray,
                      dphi_dlogr_sc: np.ndarray) -> np.ndarray:
    """
    Compute second derivatives for Agama-compatible quintic C2 splines.

    Replicates ``constructQuinticSpline(xval, fval, fder)`` from
    ``math_spline.cpp``, lines 473-505.  The tridiagonal system imposes
    4th-derivative = 0 at both endpoints (the "standard" quintic spline).

    Parameters
    ----------
    logr          : (nR,)       x-grid (log r values)
    phi_sc        : (nR, n_lm)  function values (possibly log-scaled)
    dphi_dlogr_sc : (nR, n_lm)  first derivatives w.r.t. logr (log-scaled)

    Returns
    -------
    d2 : (nR, n_lm)   second derivatives w.r.t. logr
    """
    from scipy.linalg import solve_banded

    n, n_lm = phi_sc.shape

    diag = np.zeros(n)
    sup  = np.zeros(n)   # sup[i]  = A[i, i+1]
    sub  = np.zeros(n)   # sub[i]  = A[i, i-1]
    rhs  = np.zeros((n, n_lm))

    # Interior rows
    for i in range(n):
        if i > 0:
            hi = 1.0 / (logr[i] - logr[i-1])
            diag[i] += hi * 3.0
            sup[i-1] = -hi                          # A[i-1, i]
            rhs[i] -= (20.0*(phi_sc[i]-phi_sc[i-1])*hi
                       - 12.0*dphi_dlogr_sc[i]
                       - 8.0 *dphi_dlogr_sc[i-1]) * hi * hi
        if i < n - 1:
            hi = 1.0 / (logr[i+1] - logr[i])
            diag[i] += hi * 3.0
            sub[i+1] = -hi                          # A[i+1, i]
            rhs[i] += (20.0*(phi_sc[i+1]-phi_sc[i])*hi
                       - 12.0*dphi_dlogr_sc[i]
                       - 8.0 *dphi_dlogr_sc[i+1]) * hi * hi

    # Boundary conditions: 4th derivative = 0 at endpoints
    hi0 = 1.0 / (logr[1] - logr[0])
    sup[0]   = -2.0 * hi0
    rhs[0]   = (30.0*(phi_sc[1]-phi_sc[0])*hi0
                - 14.0*dphi_dlogr_sc[1]
                - 16.0*dphi_dlogr_sc[0]) * hi0 * hi0

    hin = 1.0 / (logr[n-1] - logr[n-2])
    sub[n-1] = -2.0 * hin
    rhs[n-1] = (-30.0*(phi_sc[n-1]-phi_sc[n-2])*hin
                + 14.0*dphi_dlogr_sc[n-2]
                + 16.0*dphi_dlogr_sc[n-1]) * hin * hin

    # Pack banded storage (scipy convention):
    #   ab[0, j] = A[j-1, j]  (superdiag)
    #   ab[1, j] = A[j, j]    (diagonal)
    #   ab[2, j] = A[j+1, j]  (subdiag)
    # sup[i] = A[i, i+1] -> ab[0, i+1] = sup[i]
    # sub[i] = A[i, i-1] -> ab[2, i-1] = sub[i]
    ab = np.zeros((3, n))
    ab[0, 1:]   = sup[:n-1]
    ab[1, :]    = diag
    ab[2, :n-1] = sub[1:]

    return solve_banded((1, 1), ab, rhs)    # (nR, n_lm)


#: Fine log-uniform nodes per node of a non-uniform grid, and the least and
#: the largest number of them (a grid of more than _RESAMPLE_MAX_NODES / 4
#: nodes still gets four per node).
_RESAMPLE_PER_NODE = 128
_RESAMPLE_MIN_NODES = 1000
_RESAMPLE_MAX_NODES = 8192


def _resample_size(n: int) -> int:
    """Number of fine log-uniform nodes for a non-uniform grid of ``n`` nodes."""
    return max(min(max(_RESAMPLE_MIN_NODES, _RESAMPLE_PER_NODE * n),
                   _RESAMPLE_MAX_NODES), 4 * n)


def _resample_quintic(logr: np.ndarray, f: np.ndarray, df: np.ndarray,
                      d2f: np.ndarray, n_new: int | None = None):
    """
    Tabulate a quintic spline given on a non-uniform grid on a uniform one.

    The spline is the one ``_solve_quintic_d2`` completes: on every interval
    the quintic through the values, first and second derivatives at its two
    ends (Agama's ``QuinticSpline``).  Its value and first two derivatives are
    evaluated exactly at ``n_new`` equally spaced points from ``logr[0]`` to
    ``logr[-1]``; the quintics through *those* are what the kernels evaluate.
    A fine interval that lies inside one interval of the original grid
    reproduces the spline to rounding.  One that contains an original node
    cannot (the fourth derivative jumps there), and differs from it by
    ~(h/H)^4 of the function, ~(h/H)^3 of its first and ~(h/H)^2 of its
    second derivative, with ``h``, ``H`` the fine and the original spacing.
    Measured on Agama's King models (27-49 nodes, crowded at the truncation
    radius) at the default density: 1e-8 or less of the force, 2e-7 or less
    of its derivatives.

    Parameters
    ----------
    logr : (n,) increasing nodes
    f, df, d2f : (n, n_lm) values and derivatives with respect to ``logr``
    n_new : number of fine nodes; default ``_resample_size(n)``

    Returns
    -------
    logr_new (n_new,), f_new, df_new, d2f_new (n_new, n_lm)
    """
    n = len(logr)
    if n_new is None:
        n_new = _resample_size(n)
    x = np.linspace(logr[0], logr[-1], n_new)
    i = np.clip(np.searchsorted(logr, x, side="right") - 1, 0, n - 2)
    H = (logr[i + 1] - logr[i])[:, None]
    s = (x - logr[i])[:, None] / H

    f0, f1 = f[i], f[i + 1]
    m0, m1 = df[i] * H, df[i + 1] * H
    q0, q1 = d2f[i] * (H * H), d2f[i + 1] * (H * H)
    dfv = f1 - f0
    a1, a2 = m0, 0.5 * q0
    a3 = 10.0 * dfv - 6.0 * m0 - 4.0 * m1 - 1.5 * q0 + 0.5 * q1
    a4 = -15.0 * dfv + 8.0 * m0 + 7.0 * m1 + 1.5 * q0 - q1
    a5 = 6.0 * dfv - 3.0 * m0 - 3.0 * m1 + 0.5 * (q1 - q0)

    f_new   = f0 + s * (a1 + s * (a2 + s * (a3 + s * (a4 + s * a5))))
    df_new  = (a1 + s * (2.0 * a2 + s * (3.0 * a3 + s * (4.0 * a4 + s * 5.0 * a5)))) / H
    d2f_new = (2.0 * a2 + s * (6.0 * a3 + s * (12.0 * a4 + s * 20.0 * a5))) / (H * H)
    # the two ends are nodes of both grids
    f_new[0], df_new[0], d2f_new[0] = f[0], df[0], d2f[0]
    f_new[-1], df_new[-1], d2f_new[-1] = f[-1], df[-1], d2f[-1]
    return x, f_new, df_new, d2f_new


# ---------------------------------------------------------------------------
# CPU preprocessing: MultipoleCoefs -> GPU-ready arrays
# ---------------------------------------------------------------------------

def _build_multipole_data(coefs, prune_threshold: float = 1e-16) -> dict:
    """
    Convert a MultipoleCoefs dataclass into quintic-spline coefficient arrays
    for the GPU, replicating Agama's ``MultipoleInterp1d`` constructor exactly.

    Spline representation (Agama-compatible)
    ----------------------------------------
    Agama applies a log-scaling before fitting the quintic:
      - l=0 term: Phi_scaled  = log(invPhi0 - 1/Phi_0)
      - l>0 terms: Phi_scaled = Phi_c / Phi_0

    The quintic C2 spline is fit on these scaled values; second derivatives
    are determined by the tridiagonal system (constructQuinticSpline).

    Polynomial layout per interval:
        C(s) = a0 + s*(a1 + s*(a2 + s*(a3 + s*(a4 + s*a5))))   s in [0,1]
    with boundary conditions C(0)=f0, C'(0)=m0, C''(0)=q0,
                              C(1)=f1, C'(1)=m1, C''(1)=q1

    Returns
    -------
    dict with keys:
        poly        : (n_lm, n_intervals, 6) float64
        logr_min    : float
        dlogr       : float
        inv_dlogr   : float
        n_intervals : int
        n_lm        : int
        lmax        : int
        lm_l        : (n_lm,) int32
        lm_m        : (n_lm,) int32
        r_grid      : (nR,) float64
        log_scaling : int  (0 or 1)
        invPhi0     : float
        asym        : (1 + 6 n_lm,) float64, the power laws that continue every
                      harmonic inside the first and outside the last node
                      (see :func:`_asymptotes`)
    """
    if coefs.dphi_dr is None:
        raise ValueError(
            "MultipoleCoefs.dphi_dr is None; dPhi/dr data is required.\n"
            "Use a .coef_mul_DR file (not plain .coef_mul)."
        )

    r_grid  = np.asarray(coefs.R_grid,  dtype=np.float64)
    phi     = np.asarray(coefs.phi,     dtype=np.float64)   # (nR, n_lm)
    dphi_dr = np.asarray(coefs.dphi_dr, dtype=np.float64)   # (nR, n_lm)
    nR      = len(r_grid)
    n_lm    = phi.shape[1]

    if nR < 2:
        raise ValueError(f"Need at least 2 radial grid points, got {nR}.")

    logr    = np.log(r_grid)
    dlogr_v = np.diff(logr)
    dlogr   = float(dlogr_v.mean())
    max_err = float(np.max(np.abs(dlogr_v - dlogr)) / dlogr)

    # dPhi/dr -> dPhi/d(logr) = r * dPhi/dr
    dphi_dlogr = dphi_dr * r_grid[:, np.newaxis]    # (nR, n_lm)
    # The power laws beyond the grid are fixed by the nodes of the grid as
    # given (as in Agama), not by a resampled one.
    r_nodes, phi_nodes, dphi_dr_nodes = r_grid, phi, dphi_dr

    # A grid that is not log-uniform (Agama's King and other models built from
    # a tabulated profile: nodes a factor ~4 apart at the centre, crowded at the
    # truncation radius) is handled further down: Agama's spline is built on
    # the grid as given and then tabulated on a fine log-uniform one, which is
    # what the kernels' O(1) interval lookup needs.
    resample = max_err > 1e-3
    if not resample and max_err > 1e-6:
        warnings.warn(
            f"Radial grid is not perfectly log-uniform "
            f"(max relative spacing error = {max_err:.2e}). "
            "O(1) grid lookup may be slightly inaccurate.",
            stacklevel=3,
        )

    lm_l = np.array([l for l, m in coefs.lm_labels], dtype=np.int32)
    lm_m = np.array([m for l, m in coefs.lm_labels], dtype=np.int32)
    lmax = int(lm_l.max())

    if lmax > 32:
        raise ValueError(f"lmax={lmax} exceeds the kernel's compile-time limit of 32.")

    # Sort lm pairs by (|m|, l, cos-before-sin) so the kernel can run the
    # Legendre recurrence sequentially (on-the-fly) instead of pre-filling a
    # 289-element Plm_arr.  (l=0,m=0) maps to sort key (0,0,0) -> stays first.
    _srt = np.lexsort((lm_m < 0, lm_l, np.abs(lm_m)))
    lm_l       = lm_l[_srt]
    lm_m       = lm_m[_srt]
    phi        = phi[:, _srt]
    dphi_dlogr = dphi_dlogr[:, _srt]
    phi_nodes, dphi_dr_nodes = phi_nodes[:, _srt], dphi_dr_nodes[:, _srt]

    # ------------------------------------------------------------------
    # Zero-coefficient pruning: drop (l,m) columns where all phi values
    # are below threshold.  Column 0 (monopole) is always kept : Agama's
    # log-scaling and inner-boundary code depend on it.
    # For axisymmetric potentials (type='Disk', lmax=32): 1089 -> 17 terms.
    # ------------------------------------------------------------------
    keep_mask = np.ones(n_lm, dtype=bool)
    if prune_threshold > 0:
        keep_mask[1:] = np.any(np.abs(phi[:, 1:]) >= prune_threshold, axis=0)
    if not np.all(keep_mask):
        n_pruned = int(n_lm - keep_mask.sum())
        phi          = phi[:, keep_mask]
        dphi_dlogr   = dphi_dlogr[:, keep_mask]
        phi_nodes, dphi_dr_nodes = phi_nodes[:, keep_mask], dphi_dr_nodes[:, keep_mask]
        lm_l         = lm_l[keep_mask]
        lm_m         = lm_m[keep_mask]
        n_lm         = int(keep_mask.sum())
        lmax         = int(lm_l.max())

    # ------------------------------------------------------------------
    # Log-scaling (Agama: only when all Phi[l=0] < 0)
    # ------------------------------------------------------------------
    phi_l0      = phi[:, 0]
    log_scaling = bool(np.all(phi_l0 < 0.0))

    # Power laws beyond the grid, and the constant of the l=0 log-scaling
    asym, invPhi0 = _asymptotes(r_nodes, phi_nodes, dphi_dr_nodes, lm_l)
    if not log_scaling or np.any(phi_l0 * invPhi0 >= 1.0):
        invPhi0 = 0.0

    phi_sc         = phi.copy()
    dphi_dlogr_sc  = dphi_dlogr.copy()

    if log_scaling:
        # c=0 (l=0, m=0): Phi_scaled = log(invPhi0 - 1/Phi_0)
        denom0                = phi_l0 * (invPhi0 * phi_l0 - 1.0)
        phi_sc[:, 0]          = np.log(invPhi0 - 1.0 / phi_l0)
        dphi_dlogr_sc[:, 0]   = dphi_dlogr[:, 0] / denom0

        # c>0: Phi_scaled = Phi_c / Phi_0,  dPhi_scaled = (dPhi_c - ratio*dPhi_0)/Phi_0
        phi0               = phi_l0[:, np.newaxis]           # (nR, 1)
        dphi0_dlr          = dphi_dlogr[:, 0:1]              # (nR, 1) : actual dPhi_0/d(logr)
        ratio              = phi[:, 1:] / phi0               # (nR, n_lm-1)
        phi_sc[:, 1:]       = ratio
        dphi_dlogr_sc[:, 1:] = (dphi_dlogr[:, 1:] - ratio * dphi0_dlr) / phi0

    # ------------------------------------------------------------------
    # Quintic spline: solve for second derivatives on the (scaled) grid
    # ------------------------------------------------------------------
    d2phi_sc = _solve_quintic_d2(logr, phi_sc, dphi_dlogr_sc)   # (nR, n_lm)

    if resample:
        logr, phi_sc, dphi_dlogr_sc, d2phi_sc = _resample_quintic(
            logr, phi_sc, dphi_dlogr_sc, d2phi_sc)
        r_grid = np.exp(logr)
        nR     = len(logr)
        dlogr  = float(np.diff(logr).mean())

    logr_min    = float(logr[0])
    inv_dlogr   = 1.0 / dlogr
    n_intervals = nR - 1

    # ------------------------------------------------------------------
    # Build 6-coefficient Horner polynomials per (lm, interval)
    #   C(s) = a0 + s*(a1 + s*(a2 + s*(a3 + s*(a4 + s*a5))))
    # Boundary conditions:
    #   C(0)=f0, C'(0)=m0 (=dC/ds|0), C''(0)=q0 (=d2C/ds^2|0)
    #   C(1)=f1, C'(1)=m1,           C''(1)=q1
    # where  m = dphi_dlogr_scaled * h,  q = d2phi_sc * h^2
    # ------------------------------------------------------------------
    h  = dlogr
    ni = n_intervals

    f0 = phi_sc[:ni, :]                       # (ni, n_lm)
    f1 = phi_sc[1:, :]
    m0 = dphi_dlogr_sc[:ni, :] * h           # dC/ds at s=0
    m1 = dphi_dlogr_sc[1:,  :] * h
    q0 = d2phi_sc[:ni, :] * (h * h)          # d2C/ds^2 at s=0
    q1 = d2phi_sc[1:,  :] * (h * h)
    df = f1 - f0

    a0 = f0
    a1 = m0
    a2 = 0.5 * q0
    a3 = 10.0*df - 6.0*m0 - 4.0*m1 - 1.5*q0 + 0.5*q1
    a4 = -15.0*df + 8.0*m0 + 7.0*m1 + 1.5*q0 - q1
    a5 = 6.0*df - 3.0*m0 - 3.0*m1 + 0.5*(q1 - q0)

    # (ni, n_lm, 6) -> transpose -> (n_lm, ni, 6)
    poly = np.ascontiguousarray(
        np.stack([a0, a1, a2, a3, a4, a5], axis=-1).transpose(1, 0, 2)
    ).astype(np.float64)

    return dict(
        poly        = poly,
        logr_min    = logr_min,
        dlogr       = dlogr,
        inv_dlogr   = inv_dlogr,
        n_intervals = n_intervals,
        n_lm        = n_lm,
        lmax        = lmax,
        lm_l        = lm_l,
        lm_m        = lm_m,
        r_grid      = r_grid,
        log_scaling = int(log_scaling),
        invPhi0     = float(invPhi0),
        asym        = asym,
    )


# ---------------------------------------------------------------------------
# MultipolePotentialGPU
# ---------------------------------------------------------------------------

class MultipolePotentialGPU(_GPUPotBase):
    """
    GPU evaluator for an Agama Multipole BFE potential.

    Replicates Agama's ``MultipoleInterp1d`` with quintic C2 splines and
    log-scaling of radial coefficients (see potential_multipole.cpp).

    API matches ``agama.Potential``:
        .potential(xyz, t=0.)   -> Phi
        .force(xyz, t=0.)       -> -gradPhi
        .density(xyz, t=0.)     -> rho = div(grad(Phi)) / (4piG)
        .forceDeriv(xyz, t=0.)  -> (force, deriv)
              deriv layout: [dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]
        .evalDeriv(xyz, t=0.)   -> (phi, force, deriv)

    Parameters
    ----------
    coefs : MultipoleCoefs
        Must include ``dphi_dr`` (use ``_DR`` coefficient files).
    precision : {'float64', 'float32'}
        ``'float32'`` runs the l > 0 harmonic sums of ``potential``/``force``
        in single precision (mixed precision): r, log r, the l = 0 term with
        its log-scaling and the final combination stay float64, so the error
        is ~1e-7 times the non-spherical fraction of the force.  Hessian and
        density stay float64.  Inputs and outputs are float64 either way.
    """

    def __init__(self, coefs, prune_threshold: float = 1e-16,
                 precision: str = 'float64') -> None:
        data = _build_multipole_data(coefs, prune_threshold=prune_threshold)
        self._init_from_data(data, precision)

    def _init_from_data(self, data: dict, precision: str) -> None:
        self._d_poly = cp.asarray(data["poly"].ravel(), dtype=cp.float64)
        self._d_lm_l = cp.asarray(data["lm_l"],        dtype=cp.int32)
        self._d_lm_m = cp.asarray(data["lm_m"],        dtype=cp.int32)

        self._logr_min    = float(data["logr_min"])
        self._dlogr       = float(data["dlogr"])
        self._inv_dlogr   = float(data["inv_dlogr"])
        self._n_intervals = int(data["n_intervals"])
        self._n_lm        = int(data["n_lm"])
        self._lmax        = int(data["lmax"])
        self._log_scaling = int(data["log_scaling"])
        self._invPhi0     = float(data["invPhi0"])
        self._d_asym      = cp.asarray(data["asym"], dtype=cp.float64)
        self._inv_4piG    = _INV_4PIG
        self._set_precision(precision)

    def _set_precision(self, precision: str) -> None:
        if precision not in ('float64', 'float32'):
            raise ValueError(f"precision must be 'float64' or 'float32', got {precision!r}.")
        mmax = int(cp.abs(self._d_lm_m).max()) if self._n_lm else 0
        if precision == 'float32' and mmax > 28:
            # PREFACT[m] underflows float below 1e-38 for m > 28
            raise ValueError(f"precision='float32' supports |m| <= 28, got mmax={mmax}.")
        self._precision = precision
        self._d_polyF = (self._d_poly.astype(cp.float32) if precision == 'float32'
                         else None)

    @property
    def precision(self) -> str:
        """``'float64'``, or ``'float32'`` (mixed precision l > 0 sums)."""
        return self._precision

    # ---- constructors -------------------------------------------------------

    @classmethod
    def from_file(cls, path: Union[str, Path], **kw) -> "MultipolePotentialGPU":
        """Load from an Agama .coef_mul_DR file or HDF5 archive."""
        try:
            from nbody_streams.agama_helper import read_coefs
        except ImportError:
            from _coefs import read_coefs
        return cls(read_coefs(str(path)), **kw)

    @classmethod
    def _from_data(cls, data: dict, precision: str = 'float64') -> "MultipolePotentialGPU":
        """Construct from a pre-built data dict (output of _build_multipole_data).

        Skips the CPU spline-construction step.  GPU uploads happen here in
        the calling thread.  Used by load_agama_evolving_potential(gpu=True)
        to separate parallel CPU work from sequential GPU upload.
        """
        obj = cls.__new__(cls)
        obj._init_from_data(data, precision)
        return obj

    @classmethod
    def from_agama(cls, pot, **kw) -> "MultipolePotentialGPU":
        """
        Build from an ``agama.Potential`` by exporting its coefficients.

        Works for potentials that Agama stores internally as Multipole
        expansions - e.g. ``Multipole``, ``King``, ``Spheroid``.

        Analytic types (NFW, Plummer, Dehnen, ...) do NOT export their
        parameters (Agama writes only ``type=NFW  # other params not stored``).
        For those, construct the GPU class directly::

            gpu = NFWPotentialGPU(mass=1e12, scaleRadius=20)

        or accept the potential as-is using the analytic GPU classes in
        ``_analytic_potentials.py``.
        """
        shm = "/dev/shm"
        tmp_dir  = shm if (os.path.isdir(shm) and os.access(shm, os.W_OK)) \
                       else tempfile.gettempdir()
        tmp_path = os.path.join(tmp_dir, f"agama_gpu_{uuid.uuid4().hex}.coef")
        try:
            pot.export(tmp_path)
            # Check if this is an actual expansion file (has "Coefficients" block)
            with open(tmp_path) as _f:
                _head = _f.read(512)
            if "Coefficients" not in _head:
                raise ValueError(
                    "from_agama(): the potential does not export expansion coefficients.\n"
                    "Agama analytic types (NFW, Plummer, Dehnen, ...) do not store their\n"
                    "parameters on export.  Construct the GPU class directly instead:\n"
                    "  NFWPotentialGPU(mass=..., scaleRadius=...)\n"
                    "For King/Spheroid, Agama materialises them as Multipole : those work."
                )
            return cls.from_file(tmp_path, **kw)
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass

    # ---- kernel launch helpers ----------------------------------------------

    def _common_args(self):
        """Scalar args common to all kernels.

        All int/double scalars are explicitly typed (np.int32 / np.float64).
        Without this, CuPy wraps Python int as np.intp (int64) and Python float
        as np.float64.  np.float64 is fine; but np.intp (8 bytes) for a kernel
        `int` (4 bytes) parameter causes the CUDA driver to read the wrong bytes
        on sm_90 / Hopper, corrupting every subsequent kernel argument.
        """
        return (self._d_poly,
                np.float64(self._logr_min),
                np.float64(self._dlogr),
                np.float64(self._inv_dlogr),
                np.int32(self._n_intervals),
                np.int32(self._n_lm),
                np.int32(self._lmax),
                self._d_lm_l, self._d_lm_m,
                np.int32(self._log_scaling),
                np.float64(self._invPhi0),
                self._d_asym)

    def _launch_eval(self, arr, do_grad: bool):
        """Potential, and the force when *do_grad*, for a C-contiguous float64
        (N,3) array: the kernel reads it directly and writes -grad(Phi)."""
        N = arr.shape[0]
        phi_out   = cp.empty(N, dtype=cp.float64)
        force_out = cp.empty((N, 3), dtype=cp.float64) if do_grad \
                    else cp.empty(0, dtype=cp.float64)
        if N == 0:
            return phi_out, (force_out if do_grad else None)

        kname = "multipole_force_kernel" if do_grad else "multipole_potential_kernel"
        tables = (self._d_poly,)
        if self._d_polyF is not None:
            kname += "_f32"
            tables = (self._d_poly, self._d_polyF)
        blocks = (N + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _get_kernel(kname)(
            (blocks,), (_THREADS_PER_BLOCK,),
            (arr,) + tables + self._common_args()[1:] + (phi_out, force_out, np.int32(N)),
        )
        return phi_out, (force_out if do_grad else None)

    def _sorted_xyz(self, xyz):
        """Return (arr, was_single, sort_idx_or_None) with arr C-contiguous
        float64 (N,3), sorted by radius when N >= _SORT_THRESHOLD."""
        arr, was_single = _prep_xyz(xyz)
        if arr.shape[0] >= _SORT_THRESHOLD:
            sidx = cp.argsort(cp.sum(arr * arr, axis=1))
            return cp.ascontiguousarray(arr[sidx]), was_single, sidx
        return arr, was_single, None

    def _launch_hess(self, d_x, d_y, d_z, N: int):
        """Run potential+gradient+Hessian kernel."""
        phi_out  = cp.empty(N,     dtype=cp.float64)
        grad_out = cp.empty(3 * N, dtype=cp.float64)
        hess_out = cp.empty(6 * N, dtype=cp.float64)

        blocks = (N + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _get_kernel("multipole_hess_kernel")(
            (blocks,), (_THREADS_PER_BLOCK,),
            (d_x, d_y, d_z) + self._common_args() + (phi_out, grad_out, hess_out, np.int32(N)),
        )
        return phi_out, grad_out, hess_out

    def _launch_density(self, d_x, d_y, d_z, N: int):
        """Run density kernel."""
        rho_out = cp.empty(N, dtype=cp.float64)

        blocks = (N + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _get_kernel("multipole_density_kernel")(
            (blocks,), (_THREADS_PER_BLOCK,),
            (d_x, d_y, d_z) + self._common_args() + (np.float64(self._inv_4piG), rho_out, np.int32(N)),
        )
        return rho_out

    def _unpack_xyz(self, xyz):
        """Return (d_x, d_y, d_z, N, was_single, sort_idx_or_None).

        When N >= _SORT_THRESHOLD, particles are sorted by radius so that threads
        in the same warp land in the same radial interval -> L1/L2 cache reuse on
        the poly coefficient array.  The caller must call _desort() on outputs.
        """
        arr, was_single = _prep_xyz(xyz)
        N   = arr.shape[0]

        if N >= _SORT_THRESHOLD:
            r2   = arr[:, 0]**2 + arr[:, 1]**2 + arr[:, 2]**2
            sidx = cp.argsort(r2)        # sort ascending by r^2
            arr  = arr[sidx]             # reordered (N,3)
        else:
            sidx = None

        d_x = cp.ascontiguousarray(arr[:, 0])
        d_y = cp.ascontiguousarray(arr[:, 1])
        d_z = cp.ascontiguousarray(arr[:, 2])
        return d_x, d_y, d_z, N, was_single, sidx

    @staticmethod
    def _desort(arr: cp.ndarray, sidx: cp.ndarray) -> cp.ndarray:
        """Scatter sorted output back to the original particle order."""
        out = cp.empty_like(arr)
        out[sidx] = arr
        return out

    # ---- public Agama-compatible API ----------------------------------------

    def potential(self, xyz, t: float = 0.0) -> cp.ndarray:
        """Evaluate Phi.  Returns (N,) or scalar CuPy float64 in (km/s)^2."""
        arr, single, sidx = self._sorted_xyz(xyz)
        phi, _ = self._launch_eval(arr, do_grad=False)
        if sidx is not None:
            phi = self._desort(phi, sidx)
        return phi[0] if single else phi

    def force(self, xyz, t: float = 0.0) -> cp.ndarray:
        """Evaluate F = -gradPhi.  Returns (3,) or (N,3) CuPy float64 in (km/s)^2/kpc."""
        arr, single, sidx = self._sorted_xyz(xyz)
        _, force = self._launch_eval(arr, do_grad=True)
        if sidx is not None:
            force = self._desort(force, sidx)
        return force[0] if single else force

    def density(self, xyz, t: float = 0.0) -> cp.ndarray:
        """Evaluate rho = div(grad(Phi))/(4piG).  Returns (N,) or scalar CuPy float64 in Msol/kpc^3."""
        d_x, d_y, d_z, N, single, sidx = self._unpack_xyz(xyz)
        rho = self._launch_density(d_x, d_y, d_z, N)
        if sidx is not None:
            rho = self._desort(rho, sidx)
        return rho[0] if single else rho

    def forceDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray]:
        """
        Force and force derivatives, matching ``agama.Potential.forceDeriv``.

        Returns
        -------
        force : (3,) or (N,3) CuPy float64
            F = -gradPhi in (km/s)^2/kpc
        deriv : (6,) or (N,6) CuPy float64
            [dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]
            = -[Hxx, Hyy, Hzz, Hxy, Hyz, Hxz]
        """
        d_x, d_y, d_z, N, single, sidx = self._unpack_xyz(xyz)
        phi_raw, grad_raw, hess_raw = self._launch_hess(d_x, d_y, d_z, N)

        if sidx is not None:
            phi_raw  = self._desort(phi_raw, sidx)
            grad_raw = self._desort(grad_raw.reshape(N, 3), sidx).ravel()
            hess_raw = self._desort(hess_raw.reshape(N, 6), sidx).ravel()

        force = -grad_raw.reshape(N, 3)
        deriv = -hess_raw.reshape(N, 6)

        if single:
            return force[0], deriv[0]
        return force, deriv

    def evalDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """
        Potential, force, and force derivatives in one kernel call.

        Returns
        -------
        phi   : (N,) or scalar : Phi in (km/s)^2
        force : (N,3) or (3,) : F = -gradPhi
        deriv : (N,6) or (6,) : force derivatives (see forceDeriv)
        """
        d_x, d_y, d_z, N, single, sidx = self._unpack_xyz(xyz)
        phi_raw, grad_raw, hess_raw = self._launch_hess(d_x, d_y, d_z, N)

        if sidx is not None:
            phi_raw  = self._desort(phi_raw, sidx)
            grad_raw = self._desort(grad_raw.reshape(N, 3), sidx).ravel()
            hess_raw = self._desort(hess_raw.reshape(N, 6), sidx).ravel()

        force = -grad_raw.reshape(N, 3)
        deriv = -hess_raw.reshape(N, 6)

        if single:
            return phi_raw[0], force[0], deriv[0]
        return phi_raw, force, deriv

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        """
        Agama-compatible eval : returns any combination of potential, acceleration,
        and its derivatives.

        Matches ``agama.Potential.eval(xyz, pot=False, acc=False, der=False, t=0)``.

        Returns a single array when only one quantity is requested, otherwise a
        tuple in the order (phi, force, deriv) for whichever subset is requested.

        Parameters
        ----------
        pot : bool   : include potential Phi
        acc : bool   : include acceleration (= force = -gradPhi)
        der : bool   : include force derivatives (-d2Phi/dx_i dx_j, shape (N,6))
        """
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            if der: results.append(deriv_r)
        elif acc:
            force_r = self.force(xyz, t)
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(force_r)
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


# ---------------------------------------------------------------------------
# CylSpline preprocessing helpers
# ---------------------------------------------------------------------------

# Agama normalization constants : match _cylspl_potential_kernel.cu exactly
_CS_PREFACT = np.array([
    0.2820947917738782,   0.3454941494713355,   0.1287580673410632,
    0.02781492157551894,  0.004214597070904597, 0.0004911451888263050,
    4.647273819914057e-05, 3.700296470718545e-06, 2.542785532478802e-07,
    1.536743406172476e-08, 8.287860012085477e-10, 4.035298721198747e-11,
    1.790656309174350e-12, 7.299068453727266e-14, 2.751209457796109e-15,
    9.643748535232993e-17, 3.159120301003413e-18,
])
_CS_COEF = np.array([
     0.2820947917738782, -0.3454941494713355,  0.3862742020231896,
    -0.4172238236327841,  0.4425326924449826, -0.4641322034408582,
     0.4830841135800662, -0.5000395635705506,  0.5154289843972843,
    -0.5295529414924496,  0.5426302919442215, -0.5548257538066191,
     0.5662666637421912, -0.5770536647012670,  0.5872677968601020,
    -0.5969753602424046,  0.6062313441538353,
])
_CS_MUL0 = 3.5449077018110318   # 2*sqrt(pi)
_CS_MUL1 = 5.0132565492620005   # 2*sqrt(2*pi)


def _sph_harm_agama(lmax: int, m: int, ct: float, st: float) -> np.ndarray:
    """
    Compute Agama-normalized P_l^m(ct, st) for l = m .. lmax.

    Matches the corrected sphHarm_device in _cylspl_potential_kernel.cu exactly.
    ct = cos(theta) = z/r,  st = sin(theta) = R/r.

    Returns array of shape (lmax - m + 1,).
    """
    n = lmax - m + 1
    result = np.zeros(n)

    # P_m^m = COEF[m] * st^m
    val = _CS_COEF[m] * float(st) ** m
    result[0] = val
    if lmax == m:
        return result

    prefact = _CS_PREFACT[m]
    Plm1 = result[0] / prefact        # un-normalized P_m^m
    Plm  = ct * (2*m + 1) * Plm1     # un-normalized P_{m+1}^m

    # l = m+1: N_{m+1,m} = N_{m,m} * sqrt((2m+3)/(2m+1) / (2m+1))
    prefact *= math.sqrt((2*m + 3) / (2*m + 1) / (2.0*m + 1.0))
    result[1] = Plm * prefact

    for l in range(m + 2, lmax + 1):
        # P_l = ((2l-1) ct P_{l-1} - (l+m-1) P_{l-2}) / (l-m), with Plm = P_{l-1}
        # and Plm1 = P_{l-2} (this used the stale P_{l-3} before)
        Plm_new = (ct * (2*l - 1) * Plm - (l + m - 1) * Plm1) / (l - m)
        prefact *= math.sqrt((2*l + 1) / (2*l - 1) * (l - m) / (l + m))
        result[l - m] = Plm_new * prefact
        Plm1 = Plm
        Plm  = Plm_new

    return result


def _sph_harm_agama_vect(lmax: int, m: int,
                         ct: np.ndarray, st: np.ndarray) -> np.ndarray:
    """
    Vectorized form of ``_sph_harm_agama``: processes all points simultaneously.

    Parameters
    ----------
    lmax, m : int
    ct, st  : (npoints,) cos/sin(theta) for all boundary points

    Returns
    -------
    Plm : (npoints, lmax - m + 1) normalized harmonics for l = m .. lmax
    """
    npoints = len(ct)
    ncols   = lmax - m + 1
    result  = np.zeros((npoints, ncols))

    val = _CS_COEF[m] * st ** m          # (npoints,)
    result[:, 0] = val
    if lmax == m:
        return result

    prefact = _CS_PREFACT[m]
    Plm1 = result[:, 0] / prefact        # (npoints,)
    Plm  = ct * (2*m + 1) * Plm1

    prefact *= math.sqrt((2*m + 3) / (2*m + 1) / (2.0*m + 1.0))
    result[:, 1] = Plm * prefact

    for l in range(m + 2, lmax + 1):
        # P_l = ((2l-1) ct P_{l-1} - (l+m-1) P_{l-2}) / (l-m), with Plm = P_{l-1}
        # and Plm1 = P_{l-2} (this used the stale P_{l-3} before)
        Plm_new = (ct * (2*l - 1) * Plm - (l + m - 1) * Plm1) / (l - m)
        prefact *= math.sqrt((2*l + 1) / (2*l - 1) * (l - m) / (l + m))
        result[:, l - m] = Plm_new * prefact
        Plm1 = Plm
        Plm  = Plm_new

    return result


def _determine_asympt_cylspline(
    R_grid: np.ndarray,
    z_grid: np.ndarray,
    phi_dict: dict,
    mmax: int,
    lmax_fit: int = 8,
) -> Tuple[np.ndarray, float]:
    """
    Fit outer PowerLaw multipole coefficients matching Agama's determineAsympt().

    Parameters
    ----------
    R_grid   : (nR,) radial grid (original, before asinh scaling) [kpc]
    z_grid   : (nz,) z grid (full range or half-space) [kpc]
    phi_dict : {m: (nR, nz) array} : Fourier amplitude tables (original, not log-scaled)
    mmax     : max azimuthal order present in the data
    lmax_fit : number of spherical harmonics to fit (Agama: LMAX_EXTRAPOLATION=8)

    Returns
    -------
    W_outer  : (lmax_fit+1)^2 array indexed as W[l*(l+1)+m]
    r0_outer : reference radius = min(R_grid[-1], max(|z_grid|))
    """
    from scipy.linalg import lstsq as _lstsq

    mmax_fit = min(lmax_fit, mmax)
    iRp, izp, rp, r0, design = _asympt_geometry(R_grid, z_grid, lmax_fit)
    ncoefs = (lmax_fit + 1) ** 2
    W = np.zeros(ncoefs)

    for m in range(-mmax_fit, mmax_fit + 1):
        if m not in phi_dict:
            continue
        absm  = abs(m)
        ncols = lmax_fit - absm + 1
        rhs = phi_dict[m][iRp, izp]                               # (npoints,)
        sol, _, _, _ = _lstsq(design[absm], rhs)
        for l_idx in range(ncols):
            W[(absm + l_idx) * (absm + l_idx + 1) + m] = float(sol[l_idx])

    # All fitted (l, m) terms are kept.  Agama fits the same terms but then
    # evaluates only the m = 0, even-l ones: PowerLawMultipole takes its (l, m)
    # set from the U array, which CylSpline's determineAsympt passes as zeros,
    # so the asymptote gets full symmetry (agama 1.0.160).  That drops the
    # non-axisymmetric and z-asymmetric part of the potential off the grid;
    # here it is kept, so the potential is continuous across the grid edge.
    # Only Rscale is computed from Agama's terms (see _build_cylspline_data).

    # Safeguard: if W[0] is not finite, fall back to average monopole amplitude
    if not np.isfinite(W[0]):
        phi0 = phi_dict.get(0)
        W[:] = 0.0
        if phi0 is not None:
            W[0] = float(np.mean(phi0[iRp, izp] * rp / r0))

    return W, float(r0)


_ASYMPT_GEOMETRY: dict = {}


def _asympt_geometry(R_grid: np.ndarray, z_grid: np.ndarray, lmax_fit: int):
    """
    The part of the outer-asymptote fit that depends on the grid alone: the
    boundary points and, for every |m|, the design matrix of the least-squares
    fit.  The last few grids are remembered, so the snapshots of an evolving
    potential (one grid, hundreds of coefficient sets) set it up once.

    Returns
    -------
    iRp, izp : (npoints,) grid indices of the boundary points
    rp       : (npoints,) their spherical radii
    r0       : reference radius = min(R_grid[-1], max(|z_grid|))
    design   : list over |m| = 0..lmax_fit of (npoints, lmax_fit - |m| + 1) arrays
    """
    key = (R_grid.tobytes(), z_grid.tobytes(), int(lmax_fit))
    hit = _ASYMPT_GEOMETRY.get(key)
    if hit is not None:
        return hit

    nR   = len(R_grid)
    nz   = len(z_grid)
    zsym = (z_grid[0] == 0)

    # --- boundary points (vectorised) ----------------------------------------
    # Top/bottom z-edge (all iR < nR-1)
    iR_top = np.arange(nR - 1)
    Rp_top = R_grid[iR_top]
    if zsym:
        # mirror: top edge + its reflection
        Rp_edge = np.tile(Rp_top, 2)
        zp_edge = np.concatenate([np.full(nR-1, z_grid[-1]),
                                   np.full(nR-1, -z_grid[-1])])
        iRp_edge = np.tile(iR_top, 2)
        izp_edge = np.full(2*(nR-1), nz-1)
    else:
        Rp_edge = np.concatenate([Rp_top, Rp_top])
        zp_edge = np.concatenate([np.full(nR-1, z_grid[-1]),
                                   np.full(nR-1, z_grid[0])])
        iRp_edge = np.tile(iR_top, 2)
        izp_edge = np.concatenate([np.full(nR-1, nz-1), np.zeros(nR-1, dtype=int)])

    # Max-R edge (all iz)
    iz_all  = np.arange(nz)
    Rp_rmax = np.full(nz, R_grid[-1])
    zp_rmax = z_grid[iz_all]
    iRp_rmax = np.full(nz, nR-1)
    izp_rmax = iz_all
    if zsym:
        # mirror non-zero z only
        iz_nz = iz_all[1:]
        Rp_rmax   = np.concatenate([Rp_rmax, np.full(len(iz_nz), R_grid[-1])])
        zp_rmax   = np.concatenate([zp_rmax, -z_grid[iz_nz]])
        iRp_rmax  = np.concatenate([iRp_rmax, np.full(len(iz_nz), nR-1)])
        izp_rmax  = np.concatenate([izp_rmax, iz_nz])

    Rp   = np.concatenate([Rp_edge,  Rp_rmax]).astype(np.float64)
    zp   = np.concatenate([zp_edge,  zp_rmax]).astype(np.float64)
    iRp  = np.concatenate([iRp_edge, iRp_rmax]).astype(int)
    izp  = np.concatenate([izp_edge, izp_rmax]).astype(int)

    rp   = np.hypot(Rp, zp)
    ct_p = zp / rp
    st_p = Rp / rp

    r0 = min(float(R_grid[-1]), float(np.max(np.abs(z_grid))))

    # Precompute (rp/r0)^{-(l+1)} for all l at once: shape (npoints, lmax_fit+1)
    log_rp_r0 = np.log(rp / r0)                                  # (npoints,)
    l_arr      = np.arange(lmax_fit + 1, dtype=np.float64)
    pow_table  = np.exp(-np.outer(log_rp_r0, l_arr + 1))         # (npoints, lmax+1)

    # Design matrix of every |m|: fully vectorised over all boundary points
    design = []
    for absm in range(lmax_fit + 1):
        ncols = lmax_fit - absm + 1
        MUL   = _CS_MUL0 if absm == 0 else _CS_MUL1
        Plm_all = _sph_harm_agama_vect(lmax_fit, absm, ct_p, st_p)  # (npoints, ncols)
        M = Plm_all * pow_table[:, absm:absm + ncols] * MUL          # (npoints, ncols)
        M.setflags(write=False)
        design.append(M)

    if len(_ASYMPT_GEOMETRY) >= 8:
        _ASYMPT_GEOMETRY.pop(next(iter(_ASYMPT_GEOMETRY)))
    hit = _ASYMPT_GEOMETRY[key] = (iRp, izp, rp, r0, design)
    return hit


def _natural_cubic_deriv_batch(t: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    First derivatives at all knots for natural cubic splines — batched over columns.

    Equivalent to calling scipy CubicSpline(t, Y[:, k], bc_type='natural') and
    evaluating the derivative at each knot for every column k, but solved with a
    single banded linear system whose RHS has m columns.

    Parameters
    ----------
    t : (n,) strictly increasing knots
    Y : (n, m) values — m independent splines on the same grid

    Returns
    -------
    dy : (n, m) first derivatives at each knot
    """
    from scipy.linalg import solve_banded as _slvb
    n, m = Y.shape
    h     = np.diff(t)                              # (n-1,)
    slope = np.diff(Y, axis=0) / h[:, None]         # (n-1, m)
    if n < 3:
        return np.vstack([slope, slope[-1:]])

    size = n - 2
    ab       = np.zeros((3, size))
    ab[1, :] = 2.0 * (h[:size] + h[1:size + 1])    # main diagonal
    ab[0, 1:] = h[1:size]                           # superdiagonal
    ab[2, :-1] = h[1:size]                          # subdiagonal (symmetric system)

    sig_int = _slvb((1, 1), ab, 6.0 * np.diff(slope, axis=0))  # (size, m)
    sigma = np.zeros((n, m))
    sigma[1:-1] = sig_int                           # σ[0] = σ[n-1] = 0

    dy      = slope - h[:, None] * (2.0 * sigma[:-1] + sigma[1:]) / 6.0
    dy_last = slope[-1:] + h[-1] * sigma[-2:-1] / 6.0
    return np.vstack([dy, dy_last])


# Hyman (1983) slope limiter uses 3 shaved by one ulp, exactly as Agama's
# math_spline.cpp::regularizeSpline, so that monotonic input stays monotonic.
_HYMAN_THREE = 3 - 3e-15


def _regularize_deriv(t: np.ndarray, F: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Hyman (1983) slope limiter applied to natural-cubic-spline derivatives.

    Port of Agama ``math_spline.cpp::regularizeSpline``, batched over the
    columns of *F* / *D*.

    Parameters
    ----------
    t : (n,) strictly increasing knots
    F : (n, m) values at the knots
    D : (n, m) first derivatives from the natural cubic spline

    Returns
    -------
    (n, m) limited derivatives (a copy; *D* is not modified)
    """
    n = t.shape[0]
    D = np.array(D, dtype=np.float64, copy=True)
    if n < 2:
        return D

    sec = np.diff(F, axis=0) / np.diff(t)[:, None]        # (n-1, m) secants

    # Boundary knots: clip into [0, 3*sec] (or [3*sec, 0] when sec < 0).
    for i, k in ((0, 0), (n - 1, n - 2)):
        s  = sec[k]
        lo = np.where(s >= 0, 0.0, _HYMAN_THREE * s)
        hi = np.where(s >= 0, _HYMAN_THREE * s, 0.0)
        D[i] = np.clip(D[i], lo, hi)

    # Interior knots: limit |D| to 3*min(|secL|, |secR|); the sign follows the
    # secants when they agree, otherwise the unlimited derivative keeps its sign.
    if n > 2:
        secL, secR = sec[:-1], sec[1:]
        mag = np.minimum(np.abs(D[1:-1]),
                         _HYMAN_THREE * np.minimum(np.abs(secL), np.abs(secR)))
        sgn = np.where(secL * secR >= 0, np.sign(secL), np.sign(D[1:-1]))
        D[1:-1] = mag * sgn

    return D


class _AgamaTimeSpline:
    """Time interpolation of a K-vector, bit-compatible with Agama.

    Reproduces ``potential_factory.cpp::readTimeDependentArray`` +
    ``math::CubicSpline``:

    * values only   : natural cubic spline with the Hyman regularization filter
      (``agama.Spline(t, y, reg=True)``) --- **not** SciPy's default
      ``not-a-knot`` spline, which gives visibly different results near the
      endpoints.
    * values + first derivatives : cubic Hermite spline, no regularization.
    * a single row  : constant.

    Outside the knot range the spline is extrapolated **linearly** using the
    endpoint value and derivative, matching Agama's ``CubicSpline::evalDeriv``.

    Evaluated on the CPU at a scalar time --- O(log n) per call, negligible
    next to any GPU kernel launch.
    """

    def __init__(self, times: np.ndarray, vals: np.ndarray,
                 ders: np.ndarray | None = None) -> None:
        times = np.ascontiguousarray(times, dtype=np.float64)
        vals  = np.ascontiguousarray(vals,  dtype=np.float64)
        if times.ndim != 1 or vals.ndim != 2 or vals.shape[0] != times.size:
            raise ValueError("times must be (n,) and vals (n, K) with matching n.")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(vals)):
            raise ValueError("Non-finite entries in the time-dependent table.")

        if times.size > 1 and not np.all(np.diff(times) > 0):
            order = np.argsort(times, kind='stable')
            times, vals = times[order], vals[order]
            if ders is not None:
                ders = np.asarray(ders, dtype=np.float64)[order]
            if not np.all(np.diff(times) > 0):
                raise ValueError("Duplicate timestamps in the time-dependent table.")

        self._t = times
        self._f = vals

        if times.size == 1:
            self._d = np.zeros_like(vals)
        elif ders is not None:
            # Hermite: Agama does not regularize when derivatives are supplied.
            self._d = np.ascontiguousarray(ders, dtype=np.float64)
            if self._d.shape != vals.shape:
                raise ValueError("Derivative table must have the same shape as the values.")
        else:
            self._d = _regularize_deriv(times, vals,
                                        _natural_cubic_deriv_batch(times, vals))

        # Python-list mirrors of the knot data.  __call__ runs once per
        # potential/force evaluation, so scalar float arithmetic on lists is
        # ~9x cheaper than NumPy row arithmetic here (and bit-identical).
        self._tl = self._t.tolist()
        self._fl = [tuple(r) for r in self._f.tolist()]
        self._dl = [tuple(r) for r in self._d.tolist()]

    @property
    def times(self) -> np.ndarray:
        return self._t

    def __call__(self, t: float) -> tuple:
        """Value of the K-vector at scalar time *t*, as a tuple of K floats."""
        tk, fl, dl = self._tl, self._fl, self._dl
        if len(tk) == 1:
            return fl[0]

        if t < tk[0]:                       # linear extrapolation, as Agama
            dt, f0, d0 = t - tk[0], fl[0], dl[0]
            return tuple(f0[k] + d0[k] * dt for k in range(len(f0)))
        if t >= tk[-1]:
            dt, fN, dN = t - tk[-1], fl[-1], dl[-1]
            return tuple(fN[k] + dN[k] * dt for k in range(len(fN)))

        i  = bisect_right(tk, t) - 1
        ta = tk[i]
        h  = tk[i + 1] - ta
        s  = (t - ta) / h
        s2 = s * s
        s3 = s2 * s
        # Cubic Hermite basis on [t_i, t_i+1]
        c0 = 2 * s3 - 3 * s2 + 1
        m0 = (s3 - 2 * s2 + s) * h
        c1 = -2 * s3 + 3 * s2
        m1 = (s3 - s2) * h
        fa, fb, da, db = fl[i], fl[i + 1], dl[i], dl[i + 1]
        return tuple(c0 * fa[k] + m0 * da[k] + c1 * fb[k] + m1 * db[k]
                     for k in range(len(fa)))

def _clamped_left_cubic_deriv_batch(t: np.ndarray, Y: np.ndarray,
                                    left_deriv: float = 0.0) -> np.ndarray:
    """
    First derivatives at all knots for cubic splines with clamped-left
    (f'(t[0]) = left_deriv) and natural-right (f''(t[-1]) = 0) BC — batched.

    Equivalent to scipy CubicSpline(t, Y[:, k], bc_type=((1, left_deriv), 'natural'))
    evaluated at all knots for every column k.

    Parameters
    ----------
    t          : (n,) strictly increasing knots
    Y          : (n, m) values — m independent splines on the same grid
    left_deriv : float, imposed first derivative at t[0] (default 0)

    Returns
    -------
    dy : (n, m) first derivatives at each knot
    """
    from scipy.linalg import solve_banded as _slvb
    n, m  = Y.shape
    h     = np.diff(t)                              # (n-1,)
    slope = np.diff(Y, axis=0) / h[:, None]         # (n-1, m)

    size = n - 1                                    # unknowns: σ[0..n-2], σ[n-1]=0
    ab        = np.zeros((3, size))
    ab[1, 0]  = 2.0 * h[0]
    ab[1, 1:] = 2.0 * (h[:-1] + h[1:])             # 2(h[i-1]+h[i]) for i=1..n-2
    ab[0, 1:] = h[:size - 1]                        # superdiagonal
    ab[2, :-1] = h[:size - 1]                       # subdiagonal (symmetric)

    rhs      = np.empty((size, m))
    rhs[0]   = 6.0 * (slope[0] - left_deriv)
    rhs[1:]  = 6.0 * np.diff(slope, axis=0)

    sigma = np.zeros((n, m))
    sigma[:-1] = _slvb((1, 1), ab, rhs)             # σ[n-1] = 0

    dy      = slope - h[:, None] * (2.0 * sigma[:-1] + sigma[1:]) / 6.0
    dy_last = slope[-1:] + h[-1] * sigma[-2:-1] / 6.0
    return np.vstack([dy, dy_last])


def _setup_cubic2d_nodes(lR: np.ndarray, lz: np.ndarray, fval: np.ndarray) -> np.ndarray:
    """
    Build CubicSpline2d node data (fval, fx, fy, fxy) for one harmonic.

    Replicates Agama's CubicSpline2d constructor with:
      deriv_xmin=0 (clamped at R=0), deriv_xmax=NAN (natural),
      deriv_ymin=NAN, deriv_ymax=NAN (natural in z).

    Uses 3 batched tridiagonal solves instead of (nR + 2*nz) individual
    scipy CubicSpline calls, which is ~100x faster for many-snapshot evolving
    potentials (e.g. 301 FIRE snapshots: reduces ~1.3M scipy calls to ~900).

    Parameters
    ----------
    lR   : (nR,) asinh-scaled R grid
    lz   : (nz,) asinh-scaled z grid
    fval : (nR, nz) values on the grid (possibly log-scaled)

    Returns
    -------
    nodes : (nR, nz, 4) float64 : [fval, fx, fy, fxy] per node
    """
    # Step 1: natural cubic spline in lz for each R row (all nR at once)
    fy  = _natural_cubic_deriv_batch(lz, fval.T).T          # (nR, nz)
    # Step 2: clamped-left (f'=0 at R=0) in lR for each z column (all nz at once)
    fx  = _clamped_left_cubic_deriv_batch(lR, fval)          # (nR, nz)
    # Step 3: cross derivative d(fy)/dlR (same BC as step 2)
    fxy = _clamped_left_cubic_deriv_batch(lR, fy)            # (nR, nz)
    return np.stack([fval, fx, fy, fxy], axis=-1).astype(np.float64)


def _setup_cubic2d_nodes_batch(lR: np.ndarray, lz: np.ndarray, fval: np.ndarray) -> np.ndarray:
    """
    :func:`_setup_cubic2d_nodes` for a stack of harmonics on one grid.

    The splines of all harmonics are columns of the right-hand side of the
    same three tridiagonal systems, so three solves serve the whole stack
    (a CylSpline with mmax = 8 has 17 harmonics: 3 solves instead of 51).
    Every column is eliminated with the same arithmetic as when it is solved
    alone, so the result is bit-identical to the per-harmonic function.

    Parameters
    ----------
    lR   : (nR,) asinh-scaled R grid
    lz   : (nz,) asinh-scaled z grid
    fval : (n_harm, nR, nz) values on the grid (possibly log-scaled)

    Returns
    -------
    nodes : (n_harm, nR, nz, 4) float64 : [fval, fx, fy, fxy] per node
    """
    n_harm, nR, nz = fval.shape

    def along_z(f):          # natural in lz, one column per (harmonic, R)
        cols = f.reshape(n_harm * nR, nz).T                      # (nz, n_harm*nR)
        return _natural_cubic_deriv_batch(lz, cols).T.reshape(n_harm, nR, nz)

    def along_R(f):          # f' = 0 at R = 0, natural at R_max; one column per (harmonic, z)
        cols = f.transpose(1, 0, 2).reshape(nR, n_harm * nz)     # (nR, n_harm*nz)
        return _clamped_left_cubic_deriv_batch(lR, cols).reshape(nR, n_harm, nz).transpose(1, 0, 2)

    fy  = along_z(fval)
    fx  = along_R(fval)
    fxy = along_R(fy)
    return np.stack([fval, fx, fy, fxy], axis=-1).astype(np.float64)


def _build_cylspline_data(coefs) -> dict:
    """
    Preprocess a CylSplineCoefs object into GPU-ready arrays.

    Replicates the CylSpline C++ constructor from potential_cylspline.cpp:
      - Rscale from -Mtot/Phi0
      - asinh coordinate transform
      - optional log-scaling of m=0 term and normalization of m not 0
      - CubicSpline2d node arrays (fval, fx, fy, fxy) per harmonic
      - outer PowerLaw multipole fit via determineAsympt

    Returns
    -------
    dict with keys:
      Rscale, lR_grid, lz_grid, node_arr, m_arr, n_harm, mmax,
      log_scaling, W_outer, r0_outer, lmax_outer, mmax_outer
    """
    R_grid   = np.asarray(coefs.R_grid, dtype=np.float64)
    z_grid_0 = np.asarray(coefs.z_grid, dtype=np.float64)
    phi_orig = {m: np.asarray(v, dtype=np.float64) for m, v in coefs.phi.items()}

    nR       = len(R_grid)
    mmax     = max(abs(m) for m in phi_orig)

    # ---------- Handle z-grid symmetry (matches Agama CylSpline constructor) --
    zsym = (z_grid_0[0] == 0)   # half-space: z >= 0 only

    if zsym:
        # Mirror grid: [-z_N, ..., -z_1, 0, z_1, ..., z_N]
        z_grid = np.concatenate([-z_grid_0[:0:-1], z_grid_0])
        nz_0   = len(z_grid_0)
        phi_dict = {}
        for m, tab in phi_orig.items():
            # tab is (nR, nz_0) covering z >= 0
            # Mirror: Phi(R, -z) = Phi(R, z) for all m terms
            full = np.empty((nR, 2 * nz_0 - 1))
            full[:, nz_0 - 1:] = tab           # z >= 0 half
            full[:, :nz_0]     = tab[:, ::-1]  # z <= 0 half (mirror)
            phi_dict[m] = full
        # Phi0 at R=0, z=0 -> first column of mirrored grid at iz = nz_0-1
        Phi0 = phi_dict[0][0, nz_0 - 1]
    else:
        z_grid   = z_grid_0
        phi_dict = phi_orig
        nz       = len(z_grid)
        # Phi0 at R=0, iz = (nz+1)//2  (matches C++: (sizez+1)/2)
        iz_mid   = (nz + 1) // 2
        Phi0     = phi_dict[0][0, iz_mid]

    nz = len(z_grid)

    # ---------- Outer asymptote fit (on original unscaled grids) ---------------
    W_outer, r0_outer = _determine_asympt_cylspline(R_grid, z_grid, phi_dict, mmax)
    lmax_outer  = 8
    mmax_outer  = min(lmax_outer, mmax)

    # Mtot = -(asymptOuter at r = R_max) * R_max, as Agama's CylSpline
    # constructor: asymptOuter->value(PosSph(gridR.back(), 0, 0)), the asymptote
    # on the z axis.  Agama evaluates its asymptote with only the m = 0, even-l
    # terms (see _determine_asympt_cylspline), so those are used here:
    #   Phi = MUL0 * sum_{l even} W[l(l+1)] (r0/R_max)^(l+1) P_l^0(1)
    # Rscale only sets the asinh coordinates of the spline, but the spline
    # interpolation depends on it, so it must equal Agama's to reproduce
    # Agama on the grid.
    R_max = float(R_grid[-1])
    Pl0 = _sph_harm_agama_vect(lmax_outer, 0, np.ones(1), np.zeros(1))[0]
    Phi_pole = _CS_MUL0 * sum(W_outer[l * (l + 1)] * (r0_outer / R_max) ** (l + 1) * Pl0[l]
                              for l in range(0, lmax_outer + 1, 2))
    Mtot = -Phi_pole * R_max

    if Phi0 < 0.0 and Mtot > 0.0:
        Rscale = -Mtot / Phi0
    else:
        Rscale = float(R_grid[nR // 2])

    # ---------- Asinh-scaled coordinate grids ----------------------------------
    lR_grid = np.arcsinh(R_grid / Rscale)
    lz_grid = np.arcsinh(z_grid / Rscale)

    # ---------- Log-scaling flag (all Phi[m=0] < 0?) --------------------------
    log_scaling = bool(np.all(phi_dict[0] < 0.0))

    # ---------- Build spline nodes for every harmonic --------------------------
    m_values = sorted(phi_dict.keys())
    n_harm   = len(m_values)
    m_arr    = np.array(m_values, dtype=np.int32)

    phi0_tab = phi_dict[0]   # (nR, nz) m=0 amplitudes : needed for normalisation

    fval_sc = np.empty((n_harm, nR, nz))
    for k, m in enumerate(m_values):
        fval = phi_dict[m]   # (nR, nz)

        if log_scaling:
            if m == 0:
                fval_sc[k] = np.log(-fval)             # log(-Phi_0)
            else:
                fval_sc[k] = fval / phi0_tab           # Phi_m / Phi_0
        else:
            fval_sc[k] = fval

    # All harmonics share the grid, so their splines are the right-hand sides
    # of the same three tridiagonal systems: solve them together.
    node_arr = _setup_cubic2d_nodes_batch(lR_grid, lz_grid, fval_sc)   # (n_harm, nR, nz, 4)

    return dict(
        Rscale      = float(Rscale),
        lR_grid     = lR_grid.astype(np.float64),
        lz_grid     = lz_grid.astype(np.float64),
        node_arr    = node_arr.astype(np.float64),
        m_arr       = m_arr,
        n_harm      = n_harm,
        mmax        = int(mmax),
        log_scaling = int(log_scaling),
        W_outer     = W_outer.astype(np.float64),
        r0_outer    = float(r0_outer),
        lmax_outer  = int(lmax_outer),
        mmax_outer  = int(mmax_outer),
    )


# ---------------------------------------------------------------------------
# CylSplinePotentialGPU
# ---------------------------------------------------------------------------

class CylSplinePotentialGPU(_GPUPotBase):
    """
    GPU evaluator for an Agama CylSpline potential.

    Replicates Agama's CylSpline::evalCyl with 2D bicubic Hermite splines in
    asinh-scaled coordinates (lR, lz), log-scaling of the m=0 term, and a
    PowerLaw outer asymptotic (lmax=8 fit to grid boundary).

    API matches ``agama.Potential``:
        .potential(xyz, t=0.)   -> Phi
        .force(xyz, t=0.)       -> -gradPhi
        .density(xyz, t=0.)     -> rho  (computed via Laplacian of Hessian)
        .forceDeriv(xyz, t=0.)  -> (force, deriv)
        .evalDeriv(xyz, t=0.)   -> (phi, force, deriv)

    Parameters
    ----------
    coefs : CylSplineCoefs
        Parsed coefficient object (from ``read_cylspl_coefs``).
    precision : {'float64', 'float32'}
        ``'float32'`` evaluates the m != 0 harmonics of ``potential``/``force``
        in single precision (mixed precision): the asinh coordinates, the grid
        search, the m = 0 term with its log-scaling, the region off the grid
        and the final combination stay float64, so the error is ~1e-7 times
        the non-axisymmetric part of the force.  Hessian and density stay
        float64.  Inputs and outputs are float64 either way.
    """

    def __init__(self, coefs, precision: str = 'float64') -> None:
        self._init_from_data(_build_cylspline_data(coefs), precision)

    def _init_from_data(self, data: dict, precision: str) -> None:
        nR = len(data["lR_grid"])
        nz = len(data["lz_grid"])

        self._d_lR_grid  = cp.asarray(data["lR_grid"])
        self._d_lz_grid  = cp.asarray(data["lz_grid"])
        self._d_node_arr = cp.asarray(data["node_arr"].ravel())
        self._d_m_arr    = cp.asarray(data["m_arr"], dtype=cp.int32)
        self._d_W_outer  = cp.asarray(data["W_outer"])

        self._Rscale      = float(data["Rscale"])
        self._nR          = nR
        self._nz          = nz
        self._n_harm      = int(data["n_harm"])
        self._mmax        = int(data["mmax"])
        self._log_scaling = int(data["log_scaling"])
        self._r0_outer    = float(data["r0_outer"])
        self._lmax_outer  = int(data["lmax_outer"])
        self._mmax_outer  = int(data["mmax_outer"])
        self._inv_4piG    = _INV_4PIG
        self._set_precision(precision)

    def _set_precision(self, precision: str) -> None:
        if precision not in ('float64', 'float32'):
            raise ValueError(f"precision must be 'float64' or 'float32', got {precision!r}.")
        self._precision = precision
        self._d_node_arrF = (self._d_node_arr.astype(cp.float32) if precision == 'float32'
                             else None)

    @property
    def precision(self) -> str:
        """``'float64'``, or ``'float32'`` (mixed precision m != 0 sums)."""
        return self._precision

    # ---- constructors -------------------------------------------------------

    @classmethod
    def from_file(cls, path, **kw) -> "CylSplinePotentialGPU":
        """Load from an Agama .coef_cylsp file."""
        try:
            from nbody_streams.agama_helper import read_coefs as _rc
        except ImportError:
            from _coefs import read_coefs as _rc
        return cls(_rc(str(path)), **kw)

    @classmethod
    def _from_data(cls, data: dict, precision: str = 'float64') -> "CylSplinePotentialGPU":
        """Construct from a pre-built data dict (output of _build_cylspline_data).

        Skips the CPU spline-construction step.  Used by
        load_agama_evolving_potential(gpu=True) for parallel loading.
        """
        obj = cls.__new__(cls)
        obj._init_from_data(data, precision)
        return obj

    # ---- kernel launch helpers ----------------------------------------------

    def _common_args(self):
        # Scalars must be explicitly typed: CuPy wraps Python int as np.intp
        # (int64) but the kernel declares them as int (int32).  On sm_90 /
        # Hopper the CUDA driver reads the wrong bytes, corrupting base-index
        # calculations (base = mm * nR * nz) and producing garbage / inf output.
        # Explicit np.int32 / np.float64 casts guarantee the correct 4/8-byte
        # values regardless of CuPy or driver version.
        return (
            np.float64(self._Rscale),
            self._d_lR_grid, np.int32(self._nR),
            self._d_lz_grid, np.int32(self._nz),
            self._d_node_arr,
            np.int32(self._n_harm),
            self._d_m_arr,
            np.int32(self._mmax),
            np.int32(self._log_scaling),
            self._d_W_outer, np.float64(self._r0_outer),
            np.int32(self._lmax_outer), np.int32(self._mmax_outer),
        )

    def _unpack_xyz(self, xyz):
        arr, was_single = _prep_xyz(xyz)
        N   = arr.shape[0]
        d_x = cp.ascontiguousarray(arr[:, 0])
        d_y = cp.ascontiguousarray(arr[:, 1])
        d_z = cp.ascontiguousarray(arr[:, 2])
        return d_x, d_y, d_z, N, was_single

    def _launch_eval(self, arr, do_grad: bool):
        """Potential, and the force when *do_grad*, for a C-contiguous float64
        (N,3) array: the kernel reads it directly and writes -grad(Phi)."""
        N = arr.shape[0]
        phi_out   = cp.empty(N, dtype=cp.float64)
        force_out = cp.empty((N, 3), dtype=cp.float64) if do_grad \
                    else cp.empty(0, dtype=cp.float64)
        if N == 0:
            return phi_out, (force_out if do_grad else None)

        kname = "cylspl_force_kernel" if do_grad else "cylspl_potential_kernel"
        args  = self._common_args()
        if self._d_node_arrF is not None:       # node table is args[5]
            kname += "_f32"
            args = args[:6] + (self._d_node_arrF,) + args[6:]
        blocks = (N + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _get_cylspl_kernel(kname)(
            (blocks,), (_THREADS_PER_BLOCK,),
            (arr,) + args + (phi_out, force_out, np.int32(N)),
        )
        return phi_out, (force_out if do_grad else None)

    def _launch_hess(self, d_x, d_y, d_z, N: int):
        phi_out  = cp.empty(N,     dtype=cp.float64)
        grad_out = cp.empty(3 * N, dtype=cp.float64)
        hess_out = cp.empty(6 * N, dtype=cp.float64)

        blocks = (N + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _get_cylspl_kernel("cylspl_hess_kernel")(
            (blocks,), (_THREADS_PER_BLOCK,),
            (d_x, d_y, d_z) + self._common_args() + (phi_out, grad_out, hess_out, np.int32(N)),
        )
        return phi_out, grad_out, hess_out

    # ---- public Agama-compatible API ----------------------------------------

    def potential(self, xyz, t: float = 0.0) -> cp.ndarray:
        arr, single = _prep_xyz(xyz)
        phi, _ = self._launch_eval(arr, do_grad=False)
        return phi[0] if single else phi

    def force(self, xyz, t: float = 0.0) -> cp.ndarray:
        arr, single = _prep_xyz(xyz)
        _, force = self._launch_eval(arr, do_grad=True)
        return force[0] if single else force

    def density(self, xyz, t: float = 0.0) -> cp.ndarray:
        """Evaluate rho via Poisson's equation: rho = (Hxx+Hyy+Hzz)/(4piG),
        with H the Hessian of Phi (``_launch_hess`` returns the Hessian
        itself; ``forceDeriv`` returns its negative)."""
        d_x, d_y, d_z, N, single = self._unpack_xyz(xyz)
        _, _, hess = self._launch_hess(d_x, d_y, d_z, N)
        H = hess.reshape(N, 6)
        rho = (H[:, 0] + H[:, 1] + H[:, 2]) * self._inv_4piG
        return rho[0] if single else rho

    def forceDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray]:
        d_x, d_y, d_z, N, single = self._unpack_xyz(xyz)
        _, grad_raw, hess_raw = self._launch_hess(d_x, d_y, d_z, N)
        force = -grad_raw.reshape(N, 3)
        deriv = -hess_raw.reshape(N, 6)
        if single:
            return force[0], deriv[0]
        return force, deriv

    def evalDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        d_x, d_y, d_z, N, single = self._unpack_xyz(xyz)
        phi_raw, grad_raw, hess_raw = self._launch_hess(d_x, d_y, d_z, N)
        force = -grad_raw.reshape(N, 3)
        deriv = -hess_raw.reshape(N, 6)
        if single:
            return phi_raw[0], force[0], deriv[0]
        return phi_raw, force, deriv

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            if der: results.append(deriv_r)
        elif acc:
            force_r = self.force(xyz, t)
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(force_r)
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


# ---------------------------------------------------------------------------
# CompositePotentialGPU
# ---------------------------------------------------------------------------

class CompositePotentialGPU(_GPUPotBase):
    """
    Sum of GPU potential components : mirrors agama.Potential composite.

    Each component may be any object exposing the standard GPU potential API.
    """

    def __init__(self, components: list) -> None:
        if not components:
            raise ValueError("CompositePotentialGPU requires at least one component.")
        self._components = list(components)

    def __repr__(self):
        return f"CompositePotentialGPU({len(self._components)} components)"

    @classmethod
    def from_agama(cls, pot) -> "CompositePotentialGPU":
        """
        Build from an agama.Potential by materialising it as a single Multipole
        expansion via ``pot.export()``.

        This works for any Agama potential that *Agama itself* can write as a
        Multipole coefficient file : in practice: ``Multipole``, ``King``,
        ``Spheroid``, or any composite that Agama auto-expands on export.

        Analytic potentials (NFW, Plummer, ...) export only ``type=NFW`` with no
        parameters, so ``from_agama`` raises a clear error for those.  Build
        the analytic GPU class directly instead.

        Note on multi-section exports (composite agama.Potential with multiple
        components): Agama writes one ``[Potential]`` block per component.  The
        nbody_streams ``read_coefs`` parser handles only single-component files;
        multi-section files must be passed to Agama directly.  This method will
        raise a ``ValueError`` in that case : split the composite into individual
        Agama components and call ``MultipolePotentialGPU.from_agama()`` on each.
        """
        return cls([MultipolePotentialGPU.from_agama(pot)])

    def potential(self, xyz, t: float = 0.0) -> cp.ndarray:
        result = self._components[0].potential(xyz, t)
        for c in self._components[1:]:
            result = result + c.potential(xyz, t)
        return result

    def force(self, xyz, t: float = 0.0) -> cp.ndarray:
        result = self._components[0].force(xyz, t)
        for c in self._components[1:]:
            result = result + c.force(xyz, t)
        return result

    def density(self, xyz, t: float = 0.0) -> cp.ndarray:
        result = self._components[0].density(xyz, t)
        for c in self._components[1:]:
            result = result + c.density(xyz, t)
        return result

    def forceDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray]:
        F, dF = self._components[0].forceDeriv(xyz, t)
        for c in self._components[1:]:
            Fi, dFi = c.forceDeriv(xyz, t)
            F  = F  + Fi
            dF = dF + dFi
        return F, dF

    def evalDeriv(self, xyz, t: float = 0.0) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        phi, F, dF = self._components[0].evalDeriv(xyz, t)
        for c in self._components[1:]:
            pi, Fi, dFi = c.evalDeriv(xyz, t)
            phi = phi + pi
            F   = F   + Fi
            dF  = dF  + dFi
        return phi, F, dF

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        """Agama-compatible eval : see ``MultipolePotentialGPU.eval`` for details."""
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            if der: results.append(deriv_r)
        elif acc:
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(self.force(xyz, t))
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


# ---------------------------------------------------------------------------
# EvolvingPotentialGPU
# ---------------------------------------------------------------------------

class EvolvingPotentialGPU(_GPUPotBase):
    """
    Time-evolving GPU potential: wraps a sequence of static GPU potentials
    at known snapshot times with linear interpolation.

    Parameters
    ----------
    potentials  : list of GPU potential objects
    times       : array-like of float : snapshot times
    interpolate : bool : True (default) = linear; False = nearest snapshot
    """

    def __init__(self, potentials: list, times, interpolate: bool = True) -> None:
        if len(potentials) != len(times):
            raise ValueError(
                f"len(potentials)={len(potentials)} != len(times)={len(times)}"
            )
        if len(potentials) < 1:
            raise ValueError("Need at least one snapshot.")
        self._pots        = list(potentials)
        self._times       = np.asarray(times, dtype=np.float64)
        self._interpolate = interpolate

    def _bracket(self, t: float):
        times = self._times
        n     = len(times)
        if t <= times[0] or n == 1:
            return 0, 0.0
        if t >= times[-1]:
            return n - 2, 1.0
        lo, hi = 0, n - 2
        while lo < hi:
            mid = (lo + hi) // 2
            if times[mid + 1] <= t:
                lo = mid + 1
            else:
                hi = mid
        i     = lo
        alpha = float((t - times[i]) / (times[i + 1] - times[i]))
        return i, alpha

    def _interp(self, method_name: str, xyz, t: float):
        n = len(self._pots)
        if n == 1 or not self._interpolate:
            i = int(np.argmin(np.abs(self._times - t)))
            return getattr(self._pots[i], method_name)(xyz, t)
        i, alpha = self._bracket(t)
        if alpha == 0.0:
            return getattr(self._pots[i], method_name)(xyz, t)
        if alpha == 1.0:
            return getattr(self._pots[i + 1], method_name)(xyz, t)
        v0 = getattr(self._pots[i],     method_name)(xyz, t)
        v1 = getattr(self._pots[i + 1], method_name)(xyz, t)
        return _lerp(v0, v1, alpha)

    def potential(self, xyz, t: float = 0.0):
        return self._interp("potential", xyz, t)

    def force(self, xyz, t: float = 0.0):
        return self._interp("force", xyz, t)

    def density(self, xyz, t: float = 0.0):
        return self._interp("density", xyz, t)

    def forceDeriv(self, xyz, t: float = 0.0):
        if not self._interpolate or len(self._pots) == 1:
            i = int(np.argmin(np.abs(self._times - t)))
            return self._pots[i].forceDeriv(xyz, t)
        i, alpha = self._bracket(t)
        F0, dF0 = self._pots[i].forceDeriv(xyz, t)
        if alpha == 0.0:
            return F0, dF0
        F1, dF1 = self._pots[i + 1].forceDeriv(xyz, t)
        return _lerp(F0, F1, alpha), _lerp(dF0, dF1, alpha)

    def evalDeriv(self, xyz, t: float = 0.0):
        if not self._interpolate or len(self._pots) == 1:
            i = int(np.argmin(np.abs(self._times - t)))
            return self._pots[i].evalDeriv(xyz, t)
        i, alpha = self._bracket(t)
        p0, F0, dF0 = self._pots[i].evalDeriv(xyz, t)
        if alpha == 0.0:
            return p0, F0, dF0
        p1, F1, dF1 = self._pots[i + 1].evalDeriv(xyz, t)
        return _lerp(p0, p1, alpha), _lerp(F0, F1, alpha), _lerp(dF0, dF1, alpha)

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        """Agama-compatible eval : see ``MultipolePotentialGPU.eval`` for details."""
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            if der: results.append(deriv_r)
        elif acc:
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(self.force(xyz, t))
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


def _lerp(a, b, alpha: float):
    """Linear interp a*(1-alpha) + b*alpha."""
    return a * (1.0 - alpha) + b * alpha


# ---------------------------------------------------------------------------
# Modifiers: Shifted and Scaled
# ---------------------------------------------------------------------------

class ShiftedPotentialGPU(_GPUPotBase):
    """
    Shifted modifier: evaluates ``inner`` at ``xyz - center(t)``.

    Parameters
    ----------
    inner  : any GPU potential
    center : array-like, two accepted forms (mirrors Agama):

        * **Static** : shape ``(3,)``: ``[x0, y0, z0]``
        * **Trajectory** : shape ``(T, 4)``: each row is ``[t, x, y, z]``,
          interpolated with a **regularized natural** cubic spline (Agama's
          ``math::CubicSpline(..., reg=true)`` --- *not* SciPy's default
          not-a-knot spline).
        * **Trajectory with velocities** : shape ``(T, 7)``:
          ``[t, x, y, z, vx, vy, vz]``, interpolated with a cubic Hermite
          spline.

        Outside the tabulated range the center is extrapolated linearly from
        the endpoint value and slope, matching Agama.

    Examples
    --------
    Static::

        ShiftedPotentialGPU(pot_lmc, center=LMC_xyz_100)

    Trajectory (Agama-style)::

        ShiftedPotentialGPU(pot_lmc, center=LMC_traj[0::100, :4])
    """

    def __init__(self, inner, center) -> None:
        self._inner = inner
        center = np.asarray(center, dtype=np.float64)

        if center.ndim == 1 and center.shape == (3,):
            self._is_static = True
            self._center_static = center
        elif center.ndim == 2 and center.shape[1] >= 4:
            self._is_static = False
            # 4-column: [t, x, y, z]        -> regularized natural cubic spline
            # 7-column: [t, x, y, z, vx, vy, vz] -> Hermite spline
            # Agama reads center= through the same readTimeDependentArray<3> it
            # uses for UniformAcceleration, so the interpolation must match:
            # natural BC + Hyman filter, and linear extrapolation at both ends.
            vel = center[:, 4:7] if center.shape[1] >= 7 else None
            self._spline = _AgamaTimeSpline(center[:, 0], center[:, 1:4], vel)
        else:
            raise ValueError("Center must be (3,) or (T, 4) or (T, 7).")

    def _center_at(self, t: float):
        if self._is_static:
            return self._center_static
        return self._spline(t)

    def _shift(self, xyz, t: float = 0.0):
        # 1. Evaluate center at time t (CPU side, O(1))
        c_cpu = self._center_at(t)
        # 2. Push 3 floats to GPU
        xyz = cp.asarray(xyz)                      # NumPy input -> GPU (as the other modifiers)
        c_gpu = cp.asarray(c_cpu, dtype=xyz.dtype)
        # 3. CuPy elementwise broadcast (extremely fast, VRAM bandwidth bound)
        return xyz - c_gpu

    # --- Pass-through to inner ---
    def potential(self, xyz, t: float = 0.0):
        return self._inner.potential(self._shift(xyz, t), t)

    def force(self, xyz, t: float = 0.0):
        return self._inner.force(self._shift(xyz, t), t)

    def density(self, xyz, t: float = 0.0):
        return self._inner.density(self._shift(xyz, t), t)

    def forceDeriv(self, xyz, t: float = 0.0):
        return self._inner.forceDeriv(self._shift(xyz, t), t)

    def evalDeriv(self, xyz, t: float = 0.0):
        return self._inner.evalDeriv(self._shift(xyz, t), t)

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        return self._inner.eval(self._shift(xyz, t), pot=pot, acc=acc, der=der, t=t)


class ScaledPotentialGPU(_GPUPotBase):
    """
    Scaled modifier: ``Phi_s(x,t) = a(t)*s(t) * Phi(x*s(t))`` where ``s(t) = 1/scale(t)``.

    From Agama's ``potential_composite.cpp``:

    * Phi      scaled by  ``a * s``
    * Force    scaled by  ``a * s^2``
    * Hessian  scaled by  ``a * s^3``

    Parameters
    ----------
    inner : any GPU potential
    scale : float  **or**  array-like
        * ``float`` : static spatial scale factor.
        * ``(T, 2)`` : time-varying scale: each row is ``[t, scale(t)]``.
          Regularized natural cubic spline (matching Agama); linear
          extrapolation outside the time range.
          ``ampl`` stays at the provided scalar value.
        * ``(T, 3)`` : time-varying scale *and* amplitude: rows ``[t, ampl(t), scale(t)]``.
          Matches Agama's ``scale=`` file format (K=2 values per row).
    ampl : float : static amplitude multiplier (ignored when scale is (T,3), default 1.0)
    """

    def __init__(self, inner, scale, ampl: float = 1.0) -> None:
        self._inner = inner

        # --- detect shape ---
        if isinstance(scale, (int, float)):
            arr = None
        else:
            arr = np.asarray(scale, dtype=np.float64)
            if arr.ndim == 0:
                arr = None

        if arr is None:
            # Static scalar
            self._is_static  = True
            self._scale_val  = float(scale)
            self._ampl_val   = float(ampl)
            return

        if arr.ndim != 2 or arr.shape[1] not in (2, 3):
            raise ValueError(
                "scale must be a float, (T,2) array [t, scale(t)], "
                "or (T,3) array [t, ampl(t), scale(t)]. "
                f"Got shape {arr.shape}."
            )

        # Ensure monotonically increasing times
        times = arr[:, 0]
        if not np.all(times[1:] > times[:-1]):
            idx   = np.argsort(times)
            arr   = arr[idx]
            times = arr[:, 0]

        self._is_static = False

        # Agama reads scale= through readTimeDependentArray<2>, i.e. the same
        # regularized natural cubic spline (and linear extrapolation) used for
        # center= and UniformAcceleration --- not SciPy's default not-a-knot.
        # (T,2) -> one spline for scale; (T,3) -> [ampl, scale] together.
        self._spline   = _AgamaTimeSpline(times, arr[:, 1:])
        self._has_ampl = arr.shape[1] == 3
        self._ampl_val = float(ampl)   # scalar fallback / override for (T,2) case

    def _sa(self, t: float):
        """Return (s, a) = (1/scale(t), ampl(t)) with linear extrapolation."""
        if self._is_static:
            return 1.0 / self._scale_val, self._ampl_val

        vals = self._spline(t)
        s    = 1.0 / vals[-1]          # last column is always scale
        a    = vals[0] if self._has_ampl else self._ampl_val
        return s, a

    def potential(self, xyz, t: float = 0.0):
        s, a = self._sa(t)
        return a * s * self._inner.potential(cp.asarray(xyz) * s, t)

    def force(self, xyz, t: float = 0.0):
        s, a = self._sa(t)
        return a * s * s * self._inner.force(cp.asarray(xyz) * s, t)

    def density(self, xyz, t: float = 0.0):
        s, a = self._sa(t)
        return a * s * s * s * self._inner.density(cp.asarray(xyz) * s, t)

    def forceDeriv(self, xyz, t: float = 0.0):
        s, a  = self._sa(t)
        xs    = cp.asarray(xyz) * s
        F, dF = self._inner.forceDeriv(xs, t)
        return a * s * s * F, a * s * s * s * dF

    def evalDeriv(self, xyz, t: float = 0.0):
        s, a       = self._sa(t)
        xs         = cp.asarray(xyz) * s
        phi, F, dF = self._inner.evalDeriv(xs, t)
        return a * s * phi, a * s * s * F, a * s * s * s * dF

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            if der: results.append(deriv_r)
        elif acc:
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(self.force(xyz, t))
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


# ---------------------------------------------------------------------------
# Rotation modifiers: orientation= (Tilted) and rotation= (Rotating)
# ---------------------------------------------------------------------------

def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Agama's ``orientation=[alpha, beta, gamma]`` rotation matrix.

    ``R = Rz(alpha) @ Rx(beta) @ Rz(gamma)`` (z-x-z Euler angles, radians).
    The modified potential is ``Phi(x) = Phi_inner(R^T x)``, i.e. the inner
    potential's own axes are rotated by ``R``.  ``[0, beta, 0]`` is a rotation
    by ``beta`` about the x-axis.
    """
    cb, sb = np.cos(beta), np.sin(beta)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    return _rot_z(alpha) @ rx @ _rot_z(gamma)


def _rotate_sym6(d, R):
    """Rotate symmetric tensors stored as (..., 6) [xx, yy, zz, xy, yz, zx]: R D R^T."""
    d = cp.asarray(d)
    single = d.ndim == 1
    d = d.reshape(-1, 6)
    M = cp.empty((d.shape[0], 3, 3), dtype=d.dtype)
    M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = d[:, 0], d[:, 1], d[:, 2]
    M[:, 0, 1] = M[:, 1, 0] = d[:, 3]
    M[:, 1, 2] = M[:, 2, 1] = d[:, 4]
    M[:, 0, 2] = M[:, 2, 0] = d[:, 5]
    Rg = cp.asarray(R, dtype=d.dtype)
    M = cp.einsum('ij,njk,lk->nil', Rg, M, Rg)
    out = cp.stack([M[:, 0, 0], M[:, 1, 1], M[:, 2, 2],
                    M[:, 0, 1], M[:, 1, 2], M[:, 2, 0]], axis=1)
    return out[0] if single else out


class _RotatedBase(_GPUPotBase):
    """Common machinery for ``Phi(x, t) = Phi_inner(R(t)^T x, t)``.

    Nested rotation modifiers collapse into one matrix product, so a stack
    like Tilted(Rotating(Tilted(inner))) costs a single pair of (N,3)x(3,3)
    products per call, not three.
    """

    def __init__(self, inner) -> None:
        if isinstance(inner, _RotatedBase):
            self._inner_rot, self._base = inner, inner._base
        else:
            self._inner_rot, self._base = None, inner

    def _own_matrix(self, t: float) -> np.ndarray:
        raise NotImplementedError

    def matrix(self, t: float = 0.0) -> np.ndarray:
        """Total rotation R(t) (3, 3): ``Phi(x, t) = Phi_base(R(t)^T x, t)``."""
        R = self._own_matrix(t)
        if self._inner_rot is not None:
            R = R @ self._inner_rot.matrix(t)
        return R

    def _to_inner(self, xyz, t):
        R = self.matrix(t)
        xyz = cp.asarray(xyz, dtype=cp.float64)
        return xyz @ cp.asarray(R), R           # row form of R^T x

    @staticmethod
    def _vec_out(v, R):
        return v @ cp.asarray(R).T              # row form of R v

    def potential(self, xyz, t: float = 0.0):
        xi, _ = self._to_inner(xyz, t)
        return self._base.potential(xi, t)

    def force(self, xyz, t: float = 0.0):
        xi, R = self._to_inner(xyz, t)
        return self._vec_out(self._base.force(xi, t), R)

    def density(self, xyz, t: float = 0.0):
        xi, _ = self._to_inner(xyz, t)
        return self._base.density(xi, t)

    def forceDeriv(self, xyz, t: float = 0.0):
        xi, R = self._to_inner(xyz, t)
        F, dF = self._base.forceDeriv(xi, t)
        return self._vec_out(F, R), _rotate_sym6(dF, R)

    def evalDeriv(self, xyz, t: float = 0.0):
        xi, R = self._to_inner(xyz, t)
        phi, F, dF = self._base.evalDeriv(xi, t)
        return phi, self._vec_out(F, R), _rotate_sym6(dF, R)

    def eval(self, xyz, pot: bool = False, acc: bool = False,
             der: bool = False, t: float = 0.0):
        if not (pot or acc or der):
            raise ValueError("eval(): at least one of pot, acc, der must be True.")
        if der:
            phi_r, force_r, deriv_r = self.evalDeriv(xyz, t)
            results = []
            if pot: results.append(phi_r)
            if acc: results.append(force_r)
            results.append(deriv_r)
        elif acc:
            results = []
            if pot: results.append(self.potential(xyz, t))
            results.append(self.force(xyz, t))
        else:
            results = [self.potential(xyz, t)]
        return results[0] if len(results) == 1 else tuple(results)


class TiltedPotentialGPU(_RotatedBase):
    """
    Static rotation: Agama's ``orientation=`` modifier.

    ``Phi(x) = Phi_inner(R^T x)`` with ``R = euler_matrix(alpha, beta, gamma)``
    (z-x-z Euler angles in radians; see :func:`euler_matrix`).

    Parameters
    ----------
    inner : any GPU potential
    orientation : (3,) array-like ``[alpha, beta, gamma]``, or a string
        ``"alpha beta gamma"`` (INI form).
    """

    def __init__(self, inner, orientation) -> None:
        if isinstance(orientation, str):
            orientation = [float(v) for v in orientation.replace(',', ' ').split()]
        ang = np.asarray(orientation, dtype=np.float64)
        if ang.shape != (3,):
            raise ValueError("orientation must be three Euler angles [alpha, beta, gamma].")
        self.orientation = ang
        self._R = euler_matrix(*ang)
        super().__init__(inner)

    def _own_matrix(self, t: float) -> np.ndarray:
        return self._R


class RotatingPotentialGPU(_RotatedBase):
    """
    Rotation about the z-axis: Agama's ``rotation=`` modifier.

    ``Phi(x, t) = Phi_inner(Rz(angle(t))^T x, t)``: the inner potential is
    turned counter-clockwise by ``angle(t)`` about z.

    Parameters
    ----------
    inner : any GPU potential
    rotation : float, (T, 2) array, or path
        * ``float`` : constant angle [rad] (as in Agama, *not* a pattern
          speed).  For uniform rotation pass a two-row table
          ``[[t0, 0], [t1, Omega * (t1 - t0)]]``.
        * ``(T, 2)`` ``[t, angle]`` table : regularized natural cubic spline,
          linear extrapolation outside the table (Agama's
          ``readTimeDependentArray``).
        * ``(T, 3)`` ``[t, angle, dangle/dt]`` : cubic Hermite spline.
        * ``str`` / ``Path`` : a number, or a text file holding such a table.
    """

    def __init__(self, inner, rotation) -> None:
        if isinstance(rotation, (str, Path)):
            try:
                rotation = float(rotation)
            except ValueError:
                rotation = np.loadtxt(rotation, ndmin=2)
        arr = np.asarray(rotation, dtype=np.float64)
        if arr.ndim == 0:
            self._is_static, self._R = True, _rot_z(float(arr))
        elif arr.ndim == 2 and arr.shape[1] in (2, 3):
            self._is_static = False
            ders = arr[:, 2:3] if arr.shape[1] == 3 else None
            self._spline = _AgamaTimeSpline(arr[:, 0], arr[:, 1:2], ders)
        else:
            raise ValueError("rotation must be a float or a (T,2)/(T,3) [t, angle(, dangle/dt)] table.")
        super().__init__(inner)

    def angle(self, t: float = 0.0) -> float:
        """Rotation angle [rad] at time *t*."""
        if self._is_static:
            return float(np.arctan2(self._R[1, 0], self._R[0, 0]))
        return self._spline(t)[0]

    def _own_matrix(self, t: float) -> np.ndarray:
        if self._is_static:
            return self._R
        return _rot_z(self._spline(t)[0])


# ---------------------------------------------------------------------------
# Factory: PotentialGPU  (mirrors agama.Potential API)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Agama-CPU-routed factory functions
# These build agama.Potential, export to a temp Multipole file, load as GPU.
# ---------------------------------------------------------------------------

def _kl(kw: dict) -> dict:
    """Return a lowercase-no-underscore key dict for case-insensitive lookup."""
    return {k.lower().replace('_', ''): v for k, v in kw.items()}


def _build_spheroid_gpu(precision='float64', **kw):
    """Spheroid via Agama CPU -> Multipole export -> MultipolePotentialGPU.
    Caller may override with lmax=N (kernel supports up to lmax=32)."""
    import agama
    return MultipolePotentialGPU.from_agama(agama.Potential(type='Spheroid', **kw),
                                            precision=precision)


def _build_king_gpu(precision='float64', **kw):
    """King via Agama CPU -> Multipole export -> MultipolePotentialGPU."""
    import agama
    return MultipolePotentialGPU.from_agama(agama.Potential(type='King', **kw),
                                            precision=precision)


def _build_dehnen_gpu(**kw):
    """
    Dehnen factory (case-insensitive kwargs):
      - gamma in [0, 2] (inclusive).
      - Spherical + gamma != 2  ->  DehnenSphericalPotentialGPU (GPU kernel, fast).
      - Triaxial (axisRatioY or axisRatioZ != 1) or gamma == 2
                                ->  Agama CPU Spheroid(alpha=1, beta=4) -> MultipolePotentialGPU.
    """
    try:
        from nbody_streams.agama_helper._analytic_potentials import DehnenSphericalPotentialGPU as _DehSph
    except ImportError:
        from _analytic_potentials import DehnenSphericalPotentialGPU as _DehSph
    kl = _kl(kw)

    gamma = float(kl.get('gamma', 1.0))
    yr    = float(kl.get('axisratioy', 1.0))
    zr    = float(kl.get('axisratioz', 1.0))

    if not 0.0 <= gamma <= 2.0:
        raise ValueError(f"Dehnen gamma must be in [0, 2], got {gamma}")

    is_spherical = abs(yr - 1.0) < 1e-10 and abs(zr - 1.0) < 1e-10

    if is_spherical and abs(gamma - 2.0) > 1e-10:
        mass = float(kl.get('mass', 1.0))
        a    = float(kl.get('scaleradius', 1.0))
        return _DehSph(mass=mass, scaleRadius=a, gamma=gamma,
                       precision=kl.get('precision', 'float64'))

    # Triaxial or gamma=2: route through Agama as Spheroid(alpha=1, beta=4).
    prec = _pop_ci(kw, 'precision', 'float64')
    import agama
    return MultipolePotentialGPU.from_agama(
        agama.Potential(type='Spheroid', alpha=1, beta=4, **kw), precision=prec
    )


def _build_disk_gpu(precision='float64', **kw):
    """
    Full Disk potential via Agama CPU: DiskAnsatz + axisymmetric Multipole(lmax=32).

    Agama builds type='Disk' as a composite of DiskAnsatz + Multipole internally and
    exports a two-section INI.  The DiskAnsatz section contains no parameters (Agama
    limitation), so we reconstruct DiskAnsatzPotentialGPU directly from the input kwargs
    and extract only the Multipole section from the export for MultipolePotentialGPU.

    Accepts all Agama Disk kwargs: surfaceDensity, scaleRadius, scaleHeight,
    innerCutoffRadius, sersicIndex, etc.
    """
    import agama, re as _re
    try:
        from nbody_streams.agama_helper._analytic_potentials import DiskAnsatzPotentialGPU as _DiskAnsatz
    except ImportError:
        from _analytic_potentials import DiskAnsatzPotentialGPU as _DiskAnsatz

    kl = _kl(kw)

    # Build DiskAnsatz GPU directly from the original input params (Agama can't export them).
    disk_gpu = _DiskAnsatz(
        surfaceDensity    = float(kl.get('surfacedensity', kl.get('densitynorm', 1.0))),
        scaleRadius       = float(kl.get('scaleradius', 1.0)),
        scaleHeight       = float(kl.get('scaleheight', 0.1)),
        innerCutoffRadius = float(kl.get('innercutoffradius', 0.0)),
        precision         = precision,
    )

    # Build the Agama Disk and export to extract the Multipole section.
    pot_agama = agama.Potential(type='Disk', **kw)
    shm      = "/dev/shm"
    tmp_dir  = shm if (os.path.isdir(shm) and os.access(shm, os.W_OK)) \
                   else tempfile.gettempdir()
    tmp_path = os.path.join(tmp_dir, f"agama_disk_{uuid.uuid4().hex}.coef")
    try:
        pot_agama.export(tmp_path)
        with open(tmp_path, 'r') as _f:
            export_text = _f.read()
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass

    # Split on [Potential] headers and find the Multipole section with inline Coefficients.
    sections = _re.split(r'(?=^\[Potential)', export_text,
                         flags=_re.MULTILINE | _re.IGNORECASE)
    multipole_text = None
    for sec in sections:
        if (_re.search(r'type\s*=\s*Multipole', sec, _re.IGNORECASE)
                and 'Coefficients' in sec):
            multipole_text = sec
            break

    if multipole_text is None:
        raise RuntimeError(
            "Agama Disk export did not contain a Multipole section with Coefficients.\n"
            "Export preview:\n" + export_text[:500]
        )

    # Load Multipole from raw section text (read_coefs accepts raw strings).
    try:
        from nbody_streams.agama_helper import read_coefs as _read_coefs
    except ImportError:
        from _coefs import read_coefs as _read_coefs

    multipole_gpu = MultipolePotentialGPU(_read_coefs(multipole_text), precision=precision)
    return CompositePotentialGPU([disk_gpu, multipole_gpu])


# Keyword names of SpheroidPotentialGPU, keyed by lowercase-no-underscore form.
_SPHEROID_KW = {
    "densitynorm": "densityNorm", "rho0": "densityNorm", "mass": "mass",
    "scaleradius": "scaleRadius", "alpha": "alpha", "beta": "beta", "gamma": "gamma",
    "outercutoffradius": "outerCutoffRadius", "cutoffstrength": "cutoffStrength",
    "axisratioy": "axisRatioY", "p": "axisRatioY",
    "axisratioz": "axisRatioZ", "q": "axisRatioZ", "nodes": "nodes",
    "precision": "precision",
}
_SPHEROID_TIME_KW = ("axisratioy", "p", "axisratioz", "q", "mass", "densitynorm", "rho0")


def _has_time_table(kw: dict) -> bool:
    """True when a shape or normalisation keyword is a time table, not a scalar."""
    return any(k.lower().replace('_', '') in _SPHEROID_TIME_KW and np.ndim(v) >= 1
               and not isinstance(v, str) for k, v in kw.items())


def _build_spheroid_direct(key: str, kw: dict):
    """Spheroid/NFW/Dehnen with a time-dependent shape -> SpheroidPotentialGPU.

    Agama cannot express a time-dependent shape, so these skip the Multipole
    route and evaluate the density directly.  NFW and Dehnen fix the profile
    slopes as Agama does (NFW: 1/3/1; Dehnen: alpha=1, beta=4).
    """
    try:
        from nbody_streams.agama_helper._spheroid import SpheroidPotentialGPU
    except ImportError:
        from _spheroid import SpheroidPotentialGPU
    fixed = {"nfw": dict(alpha=1.0, beta=3.0, gamma=1.0),
             "dehnen": dict(alpha=1.0, beta=4.0)}.get(key, {})
    args = dict(fixed)
    for k, v in kw.items():
        name = _SPHEROID_KW.get(k.lower().replace('_', ''))
        if name is None:
            raise TypeError(
                f"Parameter {k!r} is not used by a {key} with a time-dependent shape "
                "(SpheroidPotentialGPU evaluates the density directly; Multipole "
                "settings such as lmax/gridSizeR do not apply).")
        if name in fixed:
            raise TypeError(f"{key} fixes {name}; use type='Spheroid' to set it.")
        args[name] = v
    return SpheroidPotentialGPU(**args)


# Map Agama type strings (lowercase) -> analytic GPU class or factory callable.
# Populated after _analytic_potentials is imported on first call.
_ANALYTIC_TYPE_MAP: dict | None = None


def _get_analytic_map() -> dict:
    global _ANALYTIC_TYPE_MAP
    if _ANALYTIC_TYPE_MAP is not None:
        return _ANALYTIC_TYPE_MAP
    try:
        from nbody_streams.agama_helper._analytic_potentials import (
            NFWPotentialGPU,
            PlummerPotentialGPU,
            HernquistPotentialGPU,
            IsochronePotentialGPU,
            MiyamotoNagaiPotentialGPU,
            LogHaloPotentialGPU,
            DiskAnsatzPotentialGPU,
            UniformAccelerationGPU,
        )
    except ImportError:
        from _analytic_potentials import (  # noqa: E402
            NFWPotentialGPU,
            PlummerPotentialGPU,
            HernquistPotentialGPU,
            IsochronePotentialGPU,
            MiyamotoNagaiPotentialGPU,
            LogHaloPotentialGPU,
            DiskAnsatzPotentialGPU,
            UniformAccelerationGPU,
        )
    _ANALYTIC_TYPE_MAP = {
        "nfw":                  NFWPotentialGPU,
        "plummer":              PlummerPotentialGPU,
        "hernquist":            HernquistPotentialGPU,
        "dehnen":               _build_dehnen_gpu,
        "isochrone":            IsochronePotentialGPU,
        "miyamotonagai":        MiyamotoNagaiPotentialGPU,
        "loghalo":              LogHaloPotentialGPU,
        "logarithmic":          LogHaloPotentialGPU,
        "diskansatz":           DiskAnsatzPotentialGPU,
        "uniformacceleration":  UniformAccelerationGPU,
        # Full Disk (DiskAnsatz + axisymmetric Multipole lmax=32) via Agama CPU export
        "disk":                 _build_disk_gpu,
        "spheroid":             _build_spheroid_gpu,
        "king":                 _build_king_gpu,
    }
    return _ANALYTIC_TYPE_MAP


def _apply_modifiers(pot, center, scale, ampl, orientation=None, rotation=None):
    """Wrap *pot* with Scaled/Rotating/Tilted/Shifted modifiers if requested.

    Order (innermost first) matches Agama: scale, rotation, orientation, center,
    i.e. ``Phi(x) = Phi_in(Rz(angle)^T R_orient^T (x - center))``.

    ``scale`` may be:
    * ``None`` or a float : passed through as-is.
    * A string ``"v"`` or ``"a s"`` (from INI parsing) : parsed as a single
      scale factor or as ``"ampl scale"`` pair (Agama's K=2 inline format).
    * A (T,2) or (T,3) ndarray : time-varying; forwarded directly.
    """
    if scale is not None or ampl != 1.0:
        # Handle string values that come from INI key=value parsing
        if isinstance(scale, str):
            parts = scale.strip().split()
            if len(parts) == 1:
                scale = float(parts[0])
            elif len(parts) == 2:
                # Agama inline format: "ampl scale_factor"
                ampl  = float(parts[0])
                scale = float(parts[1])
            else:
                raise ValueError(
                    f"Cannot parse scale= value {scale!r}. "
                    "Expected a float, 'ampl scale' pair, or (T,2)/(T,3) array."
                )
        pot = ScaledPotentialGPU(pot, scale=scale if scale is not None else 1.0, ampl=ampl)
    if rotation is not None:
        pot = RotatingPotentialGPU(pot, rotation=rotation)
    if orientation is not None:
        pot = TiltedPotentialGPU(pot, orientation=orientation)
    if center is not None:
        pot = ShiftedPotentialGPU(pot, center=center)
    return pot


def _coerce(v: str):
    """Convert a string value from an INI file to int / float / str."""
    try:
        return int(v)
    except (ValueError, TypeError):
        pass
    try:
        return float(v)
    except (ValueError, TypeError):
        pass
    return v


# Canonical camelCase param names keyed by their lowercased+no-underscore form.
# Used to normalise INI key=value pairs before dispatching to GPU constructors.
_CANONICAL_PARAM: dict[str, str] = {
    # Only GPU-native class constructor params are listed here.
    # Agama-routed types (Spheroid, King, Disk, Dehnen-triaxial) pass kwargs
    # directly to agama.Potential which is case-insensitive — no remapping needed.
    "mass":               "mass",
    "scaleradius":        "scaleRadius",
    "scaleheight":        "scaleHeight",
    "gamma":              "gamma",
    "alpha":              "alpha",
    "beta":               "beta",
    "velocity":           "velocity",
    "v0":                 "velocity",   # Agama Logarithmic uses v0; GPU class uses velocity
    "coreradius":         "coreRadius",
    "axisratioy":         "axisRatioY",
    "axisratioz":         "axisRatioZ",
    "surfacedensity":     "surfaceDensity",
    # NOTE: densityNorm is intentionally NOT aliased here.  For Spheroid/NFW
    # it is a distinct Agama parameter that must reach agama.Potential unchanged.
    # _build_disk_gpu handles densityNorm → surfaceDensity internally via _kl.
    "innercutoffradius":  "innerCutoffRadius",
    "outercutoffradius":  "outerCutoffRadius",
    "cutoffstrength":     "cutoffStrength",
    "w0":                 "W0",
    "trunc":              "trunc",
    "sersicindex":        "sersicIndex",
    "lmax":               "lmax",
    "gridsizer":          "gridSizeR",
    "gridsizez":          "gridSizeZ",
    "ax":                 "ax",
    "ay":                 "ay",
    "az":                 "az",
    "file":               "file",
    "potential":          "potential",
    "interplinear":       "interpLinear",
}


def _normalize_params(d: dict) -> dict:
    """Return *d* with keys mapped to their canonical camelCase equivalents.

    Keys not in ``_CANONICAL_PARAM`` are preserved verbatim so that unknown
    Agama params pass through unchanged.
    """
    out: dict = {}
    for k, v in d.items():
        norm = k.lower().replace("_", "").replace(" ", "")
        out[_CANONICAL_PARAM.get(norm, k)] = v
    return out


def _pop_ci(d: dict, key: str, default=None):
    """Case-insensitive pop from *d* (first matching key wins)."""
    for k in list(d.keys()):
        if k.lower() == key.lower():
            return d.pop(k)
    return default


def _is_potential_ini(p: Path) -> bool:
    """True when *p* looks like an Agama multi-section potential INI file."""
    if not p.exists():
        return False
    if p.suffix.lower() in ('.ini', '.pot'):
        return True
    # Peek at content : coef files start with '[Multipole]' or numeric data
    try:
        head = p.read_text(encoding='utf-8', errors='ignore')[:512]
    except OSError:
        return False
    return bool(__import__('re').search(r'^\[Potential', head, __import__('re').IGNORECASE | __import__('re').MULTILINE))


def _load_potential_ini(p: Path, precision: str = 'float64'):
    """
    Parse an Agama-style INI potential file (one or more ``[Potential ...]``
    sections) and return a single GPU potential or CompositePotentialGPU.

    Handles:
    * ``type=Multipole`` with **inline Coefficients** block : passes raw section
      text directly to ``read_coefs`` (avoids any temp-file round-trip).
    * ``type=Multipole`` with ``file=`` reference : loads the referenced coef file
      via ``MultipolePotentialGPU.from_file``, resolving relative paths w.r.t. *p*.
    * ``type=Evolving`` with ``Timestamps`` block : parses time/filename pairs and
      builds ``EvolvingPotentialGPU``.
    * ``type=DiskAnsatz`` : **skipped** (Agama exports this without parameters; use
      ``type=Disk`` to get a full DiskAnsatz+Multipole composite via ``_build_disk_gpu``).
    * Everything else : dispatched via ``_build_single(params_dict)``.

    *precision* is passed to every component (a ``precision=`` key in a
    section overrides it for that section).
    """
    import re as _re
    base = p.parent
    text  = p.read_text(encoding='utf-8')
    lines = text.splitlines()

    # Find all [Potential ...] section start indices
    starts = [i for i, ln in enumerate(lines)
               if _re.match(r'^\s*\[Potential', ln, _re.IGNORECASE)]
    if not starts:
        raise ValueError(f"No [Potential] sections found in {p}.")

    built = []
    for idx, start in enumerate(starts):
        end           = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        section_lines = lines[start:end]

        # Parse key=value params; stop at Coefficients or Timestamps data blocks
        params     = {}
        data_start = None       # line index (within section_lines) of data block
        data_kind  = None       # 'coef' | 'ts'
        for j, ln in enumerate(section_lines[1:], start=1):
            s = ln.strip()
            if not s or s.startswith('#') or s.startswith(';'):
                continue
            if s.lower() == 'coefficients':
                data_start = j
                data_kind  = 'coef'
                break
            if s.lower() == 'timestamps':
                data_start = j
                data_kind  = 'ts'
                break
            if '=' in s:
                k, _, v = s.partition('=')
                k_s = k.strip()
                # Strip inline comments from value
                v_s = v.split('#')[0].strip()
                params[k_s] = _coerce(v_s)

        _type_key = next((k for k in params if k.lower() == 'type'), None)
        type_ = str(params.get(_type_key, '')).lower().replace(' ', '').replace('_', '')

        # ---- DiskAnsatz: no stored params : skip silently ----
        if type_ == 'diskansatz':
            continue

        # ---- Multipole: inline coefficients ----
        if type_ == 'multipole' and data_kind == 'coef':
            section_text = '\n'.join(section_lines)
            try:
                from nbody_streams.agama_helper import read_coefs as _rc
            except ImportError:
                from _coefs import read_coefs as _rc
            built.append(MultipolePotentialGPU(_rc(section_text), precision=precision))
            continue

        # ---- Multipole: file= reference ----
        if type_ == 'multipole':
            coef_file = str(params.get('file') or params.get('File', ''))
            if not coef_file:
                raise ValueError(
                    f"Multipole section in {p} has neither inline Coefficients "
                    "nor a 'file' key."
                )
            coef_path = Path(coef_file)
            if not coef_path.is_absolute():
                coef_path = base / coef_path
            built.append(MultipolePotentialGPU.from_file(coef_path, precision=precision))
            continue

        # ---- CylSpline: inline Coefficients or file= reference ----
        if type_ == 'cylspline':
            if data_kind == 'coef':
                section_text = '\n'.join(section_lines)
                try:
                    from nbody_streams.agama_helper import read_coefs as _rc
                except ImportError:
                    from _coefs import read_coefs as _rc
                built.append(CylSplinePotentialGPU(_rc(section_text), precision=precision))
            else:
                coef_file = str(params.get('file') or params.get('File', ''))
                if not coef_file:
                    raise ValueError(
                        f"CylSpline section in {p} has neither inline Coefficients "
                        "nor a 'file' key."
                    )
                coef_path = Path(coef_file)
                if not coef_path.is_absolute():
                    coef_path = base / coef_path
                built.append(CylSplinePotentialGPU.from_file(coef_path, precision=precision))
            continue

        # ---- UniformAcceleration: file= holds the acceleration table ----
        if type_ == 'uniformacceleration':
            acc_file = params.get('file') or params.get('File')
            if acc_file is None:
                raise ValueError(
                    f"UniformAcceleration section in {p} has no 'file' key "
                    "(the time-dependent acceleration table)."
                )
            acc_path = Path(str(acc_file))
            if not acc_path.is_absolute():
                acc_path = base / acc_path
            built.append(PotentialGPU(type='UniformAcceleration', file=acc_path,
                                      precision=precision))
            continue

        # ---- Evolving: parse Timestamps block ----
        if type_ == 'evolving':
            if data_kind != 'ts':
                raise ValueError(
                    f"Evolving section in {p} is missing a 'Timestamps' block."
                )
            times = []
            pots  = []
            for ln in section_lines[data_start + 1:]:
                s = ln.strip()
                if not s or s.startswith('#') or s.startswith(';'):
                    continue
                parts = s.split()
                if len(parts) < 2:
                    continue
                try:
                    t_val = float(parts[0])
                except ValueError:
                    continue
                snap_path = Path(parts[1])
                if not snap_path.is_absolute():
                    snap_path = base / snap_path
                times.append(t_val)
                pots.append(_build_single(snap_path, {'precision': precision}))
            if not pots:
                raise ValueError(
                    f"Evolving section in {p} has no valid Timestamps entries."
                )
            interp_linear = bool(
                params.get('linearInterp', params.get('interpLinear', False))
            )
            built.append(EvolvingPotentialGPU(pots, times, interpolate=interp_linear))
            continue

        # ---- Everything else: dispatch via _build_single(dict) ----
        built.append(_build_single(params, {'precision': precision}))

    if not built:
        raise ValueError(
            f"No buildable components found in {p}. "
            "(All sections may have been DiskAnsatz stubs with no stored params.)"
        )
    return built[0] if len(built) == 1 else CompositePotentialGPU(built)


def _build_single(source, pot_kw: dict):
    """Dispatch a single source to the appropriate GPU potential class."""
    try:
        from nbody_streams.agama_helper._coefs import MultipoleCoefs, CylSplineCoefs
    except ImportError:
        MultipoleCoefs = None
        CylSplineCoefs = None

    if MultipoleCoefs is not None and isinstance(source, MultipoleCoefs):
        return MultipolePotentialGPU(source, **pot_kw)

    if CylSplineCoefs is not None and isinstance(source, CylSplineCoefs):
        return CylSplinePotentialGPU(source, **pot_kw)

    # dict : e.g. dict(type='Disk', surfaceDensity=...) : Agama-style component spec
    if isinstance(source, dict):
        d      = dict(source)
        type_s = _pop_ci(d, 'type')
        if type_s is None:
            raise ValueError("Component dict must include a 'type' key.")
        type_k = str(type_s).lower().replace(' ', '').replace('_', '')
        # modifier keys that belong to PotentialGPU, not the constructor
        cen_  = _pop_ci(d, 'center')
        sc_   = _pop_ci(d, 'scale')
        am_   = float(_pop_ci(d, 'ampl') or 1.0)
        or_   = _pop_ci(d, 'orientation')
        rot_  = _pop_ci(d, 'rotation')
        prec_ = _pop_ci(d, 'precision', pot_kw.get('precision', 'float64'))
        # Do NOT normalize here: Agama-routed factories (Spheroid, King, Disk)
        # pass kwargs directly to agama.Potential which is case-insensitive.
        # GPU-native constructors (NFW, Plummer, …) normalize inside PotentialGPU.
        # Expansion types with a file= reference must bypass PotentialGPU(type=)
        # because that path only handles analytic types.
        if type_k == 'cylspline':
            coef_ref = str(d.pop('file', None) or '')
            if not coef_ref:
                raise ValueError("CylSpline component dict requires a 'file' key.")
            pot = CylSplinePotentialGPU.from_file(coef_ref, precision=prec_)
        elif type_k == 'multipole':
            coef_ref = str(d.pop('file', None) or '')
            if not coef_ref:
                raise ValueError("Multipole component dict requires a 'file' key.")
            pot = MultipolePotentialGPU.from_file(coef_ref, precision=prec_)
        else:
            pot = PotentialGPU(type=type_s, precision=prec_, **d)
        return _apply_modifiers(pot, cen_, sc_, am_, or_, rot_)

    if isinstance(source, (str, Path)):
        p = Path(source)
        # Check for Agama-style coefficient/INI file (starts with [Potential])
        if _is_potential_ini(p):
            return _load_potential_ini(p, precision=pot_kw.get('precision', 'float64'))
        return MultipolePotentialGPU.from_file(source, **pot_kw)

    # NOTE: an agama.Potential also has callable .potential/.force, so it must be
    # matched *before* the duck-typed GPU pass-through below — otherwise the CPU
    # object is handed straight back and never converted.
    if type(source).__name__ == "Potential" and type(source).__module__ == "agama":
        try:
            n = source.nComponents
        except AttributeError:
            n = 1
        if n > 1:
            return CompositePotentialGPU(
                [_build_single(source[i], pot_kw) for i in range(n)]
            )
        # Agama exports no parameters for UniformAcceleration, so it cannot be
        # round-tripped through the object — say so instead of silently fitting
        # a Multipole to a potential that is linear in x.
        # (Agama's Python wrapper exposes the type only through repr().)
        if repr(source).startswith('UniformAcceleration'):
            raise TypeError(
                "Cannot convert an agama UniformAcceleration component: Agama does "
                "not expose its acceleration table.\nRebuild it on the GPU side from "
                "the same input, e.g.\n"
                "    PotentialGPU(type='UniformAcceleration', file=acc_table)\n"
                "and add it to the other components with '+' or PotentialGPU(...)."
            )
        return MultipolePotentialGPU.from_agama(source, **pot_kw)

    # Already a GPU potential object (any class) : pass through
    if callable(getattr(source, 'potential', None)) and callable(getattr(source, 'force', None)):
        return source

    raise TypeError(
        f"Cannot build a GPU potential from {type(source).__name__!r}. "
        "Pass a file path, MultipoleCoefs, agama.Potential, GPU potential object, "
        "or use type= for analytic potentials."
    )


def PotentialGPU(*args,
                 type:   str   | None = None,
                 file:   str   | None = None,
                 center        = None,
                 scale:  float | None = None,
                 ampl:   float        = 1.0,
                 orientation   = None,
                 rotation      = None,
                 **kw):
    """
    GPU potential factory : mirrors the ``agama.Potential`` API.

    Usage
    -----
    Analytic potential::

        PotentialGPU(type='NFW', mass=1e12, scaleRadius=20)
        PotentialGPU(type='Plummer', mass=5e10, scaleRadius=3)

    From file (Multipole coef or HDF5)::

        PotentialGPU(file='path/to/snap.coef_mult')
        PotentialGPU(file='path/to/snap.h5')

    From MultipoleCoefs dataclass or agama.Potential::

        PotentialGPU(coefs_obj)
        PotentialGPU(agama_pot)

    Composite : multiple positional arguments::

        PotentialGPU(pot_mw, pot_disk, pot_lmc)   # any mix of GPU pot objects
        PotentialGPU(coefs_mw, coefs_disk)

    Modifiers applied after building::

        PotentialGPU(coefs_lmc, center=LMC_traj[:, :4])   # time-varying shift
        PotentialGPU(coefs_lmc, center=[x0, y0, z0])       # static shift
        PotentialGPU(coefs_lmc, scale=2.0, ampl=0.5)       # scaled
        PotentialGPU(coefs_halo, orientation=[0, 0.3, 0])  # tilted 0.3 rad about x
        PotentialGPU(coefs_bar, rotation=angle_table)      # [t, angle] about z

    Parameters
    ----------
    *args
        One or more sources (file paths, coef objects, GPU pot objects,
        agama.Potential).  Two or more args -> CompositePotentialGPU.
    type : str, optional
        Agama-style type name (case-insensitive): 'NFW', 'Plummer',
        'Hernquist', 'Dehnen', 'Isochrone', 'MiyamotoNagai', 'LogHalo',
        'DiskAnsatz', 'Disk', 'Spheroid', 'King', 'UniformAcceleration'.
        'Disk' builds the full DiskAnsatz+Multipole composite via Agama CPU
        (supports innerCutoffRadius).  Remaining kwargs forwarded to the
        constructor or Agama CPU builder.

        'Spheroid', 'NFW' and 'Dehnen' accept a ``(T,2)`` ``[t, value]`` (or
        ``(T,3)`` with ``dvalue/dt``) table for ``axisRatioY``, ``axisRatioZ``,
        ``mass`` or ``densityNorm``; the shape then evolves in time and the
        potential is evaluated directly from the density
        (``SpheroidPotentialGPU``) instead of through Agama::

            PotentialGPU(type='NFW', mass=1e12, scaleRadius=15,
                         axisRatioY=0.9, axisRatioZ=[[0, 0.5], [5, 0.8]])
    file : str or Path, optional
        Shorthand for ``PotentialGPU('path/to/file')``.  Accepts:

        * A Multipole coefficient file (``.coef_mul_DR``, starts with
          ``[Potential]\\ntype=Multipole``).
        * A multi-section Agama INI file containing any mix of analytic
          types, ``type=Multipole`` (inline or ``file=`` reference), and
          ``type=Evolving`` (with ``Timestamps`` block) : returns a
          ``CompositePotentialGPU`` or ``EvolvingPotentialGPU`` as appropriate.
    center : array-like (3,) or (T, 4) or (T, 7), optional
        Wrap the result in ``ShiftedPotentialGPU``.
        Shape (3,) -> static shift; shape (T, 4) -> time-varying trajectory
        with columns [t, x, y, z] interpolated with regularized cubic spline 
        or [t, x, y, z, vx, vy, vz] inteproplated with Hermite spline.
    scale : float, optional
        Wrap the result in ``ScaledPotentialGPU(scale=scale, ampl=ampl)``.
    ampl : float, optional
        Amplitude multiplier for ``ScaledPotentialGPU`` (default 1.0).
    orientation : (3,) array-like, optional
        Euler angles ``[alpha, beta, gamma]`` (z-x-z, rad): wrap in
        ``TiltedPotentialGPU``, as Agama's ``orientation=``.
    rotation : float or (T, 2) / (T, 3) array, optional
        Angle about z (constant, or a ``[t, angle]`` table): wrap in
        ``RotatingPotentialGPU``, as Agama's ``rotation=``.  When several
        modifiers are given they nest as in Agama: scale, rotation,
        orientation, center (innermost first).
    **kw
        For analytic types: constructor kwargs (mass, scaleRadius, ...).
        For expansion types: forwarded to ``MultipolePotentialGPU``.
    """
    # --- collect modifier kwargs, leave rest for the potential constructor ---
    pot_kw = kw   # forwarded to expansion constructors; analytic uses kw directly

    # --- multiple positional args -> composite ---
    if len(args) > 1:
        components = [_build_single(a, pot_kw) for a in args]
        pot = CompositePotentialGPU(components)
        return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)

    # --- type= dispatch ---
    if type is not None:
        key = type.lower().replace(" ", "").replace("_", "")
        # Expansion types are not analytic; they require a coefficient file.
        # Route them directly so that file= is honoured instead of being ignored
        # by the analytic map lookup below.
        if key == 'cylspline':
            if file is None:
                raise ValueError(
                    "type='CylSpline' requires file= to specify the coefficient file."
                )
            pot = CylSplinePotentialGPU.from_file(file, **pot_kw)
            return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)
        if key == 'multipole':
            if file is None:
                raise ValueError(
                    "type='Multipole' requires file= to specify the coefficient file."
                )
            pot = MultipolePotentialGPU.from_file(file, **pot_kw)
            return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)
        # UniformAcceleration takes file= as the time-dependent acceleration
        # table, not as a coefficient file — route it so file= is honoured
        # instead of being silently dropped by the analytic map below.
        if key == 'uniformacceleration' and file is not None:
            amap = _get_analytic_map()
            pot  = amap[key](file=file, **_normalize_params(kw))
            return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)
        # A time table for the shape or normalisation is something Agama cannot
        # express: build the direct-density kernel instead.  Static shapes keep
        # their usual routes (Spheroid/triaxial Dehnen via Agama Multipole).
        if key in ("spheroid", "nfw", "dehnen") and _has_time_table(kw):
            pot = _build_spheroid_direct(key, kw)
            return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)
        amap = _get_analytic_map()
        cls  = amap.get(key)
        if cls is None:
            raise ValueError(
                f"Unknown GPU potential type {type!r}. "
                f"Available: {sorted(amap.keys())}"
            )
        import inspect as _inspect
        if _inspect.isclass(cls):
            # GPU-native analytic class: normalize kwargs to canonical camelCase
            # so that mixed-case INI params (Mass=, ScaleRadius=) work.
            pot = cls(**_normalize_params(kw))
        else:
            # Agama-routed factory (_build_spheroid_gpu, _build_disk_gpu, …):
            # pass kwargs through unchanged — agama.Potential is case-insensitive
            # and the factory handles its own internal normalization via _kl.
            # precision= is consumed by the factory (normalised to this name).
            prec = _pop_ci(kw, 'precision', 'float64')
            pot = cls(precision=prec, **kw)
        return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)

    # --- file= shorthand ---
    if file is not None:
        p = Path(file)
        pot = _load_potential_ini(p, precision=pot_kw.get('precision', 'float64')) \
              if _is_potential_ini(p) \
              else MultipolePotentialGPU.from_file(file, **pot_kw)
        return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)

    # --- single positional arg ---
    if len(args) == 1:
        pot = _build_single(args[0], pot_kw)
        return _apply_modifiers(pot, center, scale, ampl, orientation, rotation)

    raise TypeError(
        "PotentialGPU() requires at least one argument, type=, or file=."
    )
