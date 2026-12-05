"""
test_fit_cylspline.py
~~~~~~~~~~~~~~~~~~~~~
Tests for ``fit_cylspline_gpu``, the GPU port of
``agama.Potential(type='CylSpline', particles=...)``.

Tolerances
----------
The fit has no solver and no free parameter: every coefficient is a sum over
particles, so the GPU fit and Agama's must agree to rounding.  Errors are
quoted in units of the m = 0 term at the same grid node, ``|dPhi_m| / |Phi_0|``.

Three comparisons with Agama are made for every case, on identical particles:

*node values* (``NODES``, 1e-11)
    Agama's potential is evaluated at the grid nodes for 2 mmax + 1 azimuths
    and Fourier-analysed, which returns its node values in full precision.
    Measured: 3e-15 to 4e-14.  The floor is the order of the sums (Agama adds
    the particles one by one), the round trip of Agama's values through its
    log-scaled splines, and the rounding of its conversion to internal units.
    The outermost nodes are left out: a node of this grid can lie a rounding
    error outside Agama's, where Agama returns its outer extrapolation.

*exported coefficients* (``EXPORT``, 5e-12)
    Agama's ``export`` read back with ``read_coefs``.  Measured: 2e-13 to
    4e-13, the 13 significant digits of the file.  Grid nodes agree to the
    same digits; in full precision they agree to rounding of
    ``exp(A k) - 1`` (see ``test_grid_matches_agama``).

*forces* (``FORCE``, 1e-8)
    ``PotentialGPU`` on the fitted coefficients against Agama's own potential
    at random points inside the grid.  This is the accuracy of the GPU
    evaluator (``test_cylspline_agama.py``), not of the fit.

Covers
------
1.  The pieces on the host: allowed harmonics, the grid, the Green's function
    against the exact Legendre function.
2.  Agreement with Agama: symmetries, mmax, disc-like and bar-like particles,
    automatic, partly explicit and explicit grids, unequal and negative masses.
3.  The kernel against the NumPy transcription of Agama's loops, with and
    without derivatives; derivatives against finite differences.
4.  Edge cases: massless particles, a particle on a node, on the z axis,
    outside the grid; input types, determinism, units.
5.  ``precision='float32'`` against ``'float64'``.
6.  Errors, most of them also raised by Agama.
7.  Round trip through the text format; ``fit_potential(gpu=True)``;
    ``PotentialGPU`` on the result.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
agama = pytest.importorskip("agama")
agama.setUnits(mass=1, length=1, velocity=1)

from nbody_streams import agama_helper as ah                      # noqa: E402
from nbody_streams.agama_helper import _fit_cylspline as F        # noqa: E402
from nbody_streams.agama_helper import fit_cylspline_gpu          # noqa: E402
from nbody_streams.agama_helper._fit_multipole import (           # noqa: E402
    _ST_ZREFL, _ST_ZROT, _has, _parse_symmetry)

try:
    cp.cuda.Device(0).compute_capability
except Exception:                                                 # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

NODES = 1e-11           # node values, full precision
EXPORT = 5e-12          # coefficients of an exported file (13 digits)
FORCE = 1e-8            # GPU evaluator against Agama's
KERNEL = 1e-12          # GPU sums against the NumPy transcription
N = 6000


def _report(name, **values):
    print(f"\n  {name}: " + "  ".join(f"{k}={v:.2e}" for k, v in values.items()))


# ---------------------------------------------------------------------------
# particles
# ---------------------------------------------------------------------------

def _disk(n, seed):
    """An exponential disc, off centre and tilted out of the plane a little,
    so that every harmonic and both signs of z are excited."""
    rng = np.random.default_rng(seed)
    R, phi = rng.exponential(3.0, n), rng.uniform(0, 2 * np.pi, n)
    z = rng.normal(0.0, 0.3, n) + 0.02 * R * np.cos(phi)
    return np.column_stack([R * np.cos(phi) + 0.3, R * np.sin(phi) - 0.2, z + 0.05])


def _bar(n, seed):
    """A triaxial Gaussian bar, rotated in the plane and shifted."""
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(n, 3)) * np.array([3.0, 1.1, 0.6])
    c, s = np.cos(0.5), np.sin(0.5)
    return b @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + np.array([0.2, -0.1, 0.05])


@functools.lru_cache(maxsize=None)
def _sample(kind):
    rng = np.random.default_rng(42)
    if kind == "disk":
        return _disk(N, 1), np.full(N, 5e10 / N)
    if kind == "bar":
        return _bar(N, 2), np.full(N, 2e10 / N)
    if kind == "unequal":
        return _bar(N, 3), 10 ** rng.uniform(4, 8, N)
    if kind == "massless":
        m = 10 ** rng.uniform(4, 8, N)
        m[rng.random(N) < 0.3] = 0.0
        return _disk(N, 4), m
    if kind == "negative":               # the sum is linear: Agama takes any sign
        m = 10 ** rng.uniform(4, 8, N)
        m[rng.random(N) < 0.2] *= -1.0
        return _bar(N, 5), m
    raise KeyError(kind)


#: name -> (sample, keywords of the fit)
CASES = {
    "disk_none_m4":      ("disk", dict(mmax=4, symmetry="n", gridSizeR=12, gridSizez=9)),
    "disk_axi":          ("disk", dict(mmax=6, symmetry="a", gridSizeR=20, gridSizez=15)),
    "disk_sph_is_axi":   ("disk", dict(mmax=2, symmetry="s", gridSizeR=10, gridSizez=8)),
    "disk_triax_m6":     ("disk", dict(mmax=6, symmetry="t", gridSizeR=15, gridSizez=10)),
    "disk_none_m0":      ("disk", dict(mmax=0, symmetry="n", gridSizeR=12, gridSizez=9)),
    "disk_default_grid": ("disk", dict(mmax=2, symmetry="t")),
    "bar_none_m8":       ("bar", dict(mmax=8, symmetry="n", gridSizeR=10, gridSizez=7)),
    "bar_triax_m8":      ("bar", dict(mmax=8, symmetry="t", gridSizeR=14, gridSizez=10)),
    "bar_triax_m5":      ("bar", dict(mmax=5, symmetry="t", gridSizeR=10, gridSizez=8)),
    "bar_bisym_m4":      ("bar", dict(mmax=4, symmetry="b", gridSizeR=10, gridSizez=8)),
    "bar_refl_m3":       ("bar", dict(mmax=3, symmetry="r", gridSizeR=10, gridSizez=6)),
    "bar_none_m12":      ("bar", dict(mmax=12, symmetry="n", gridSizeR=7, gridSizez=5)),
    "bar_code_1_xrefl":  ("bar", dict(mmax=4, symmetry=1, gridSizeR=9, gridSizez=6)),
    "bar_code_2_yrefl":  ("bar", dict(mmax=4, symmetry=2, gridSizeR=9, gridSizez=6)),
    "bar_code_4_zrefl":  ("bar", dict(mmax=3, symmetry=4, gridSizeR=9, gridSizez=6)),
    "bar_code_20_zrot":  ("bar", dict(mmax=3, symmetry=20, gridSizeR=9, gridSizez=6)),
    "bar_name_Triaxial": ("bar", dict(mmax=2, symmetry="Triaxial", gridSizeR=9, gridSizez=6)),
    "bar_rmin_rmax":     ("bar", dict(mmax=4, symmetry="n", gridSizeR=10, gridSizez=7,
                                      rmin=0.1, rmax=30.0)),
    "bar_all_extents":   ("bar", dict(mmax=4, symmetry="t", gridSizeR=10, gridSizez=8,
                                      rmin=0.2, rmax=20.0, zmin=0.1, zmax=8.0)),
    "bar_small_grid":    ("bar", dict(mmax=2, symmetry="t", gridSizeR=10, gridSizez=8,
                                      rmin=0.2, rmax=4.0)),     # most particles outside
    "bar_zmax_only":     ("bar", dict(mmax=2, symmetry="t", gridSizeR=10, gridSizez=8, zmax=5.0)),
    "bar_grid_of_two":   ("bar", dict(mmax=2, symmetry="t", gridSizeR=2, gridSizez=2)),
    "unequal_none_m4":   ("unequal", dict(mmax=4, symmetry="n", gridSizeR=10, gridSizez=7)),
    "massless_triax":    ("massless", dict(mmax=4, symmetry="t", gridSizeR=10, gridSizez=8)),
    "negative_none_m2":  ("negative", dict(mmax=2, symmetry="n", gridSizeR=10, gridSizez=7)),
}


@functools.lru_cache(maxsize=None)
def _agama_fit(name):
    """Agama's fit of a case: the potential and its exported coefficients."""
    import tempfile
    kind, kw = CASES[name]
    pos, mass = _sample(kind)
    pot = agama.Potential(type="CylSpline", particles=(pos, mass), **kw)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.coef_cylsp")
        pot.export(path)
        return pot, ah.read_coefs(path)


@functools.lru_cache(maxsize=None)
def _gpu_fit(name, precision="float64"):
    kind, kw = CASES[name]
    pos, mass = _sample(kind)
    return fit_cylspline_gpu(pos, mass, precision=precision, **kw)


def _agama_nodes(pot, gridR, gridz, m_values):
    """The harmonics of an Agama potential at grid nodes, in full precision:
    its values at 2 mmax + 1 azimuths, Fourier-analysed."""
    mmax = max(abs(m) for m in m_values)
    nphi = 2 * mmax + 1
    phis = 2 * np.pi * np.arange(nphi) / nphi
    RR, ZZ, PP = np.meshgrid(gridR, gridz, phis, indexing="ij")
    pts = np.column_stack([(RR * np.cos(PP)).ravel(), (RR * np.sin(PP)).ravel(), ZZ.ravel()])
    val = pot.potential(pts).reshape(len(gridR), len(gridz), nphi)
    out = {}
    for m in m_values:
        basis = np.ones(nphi) if m == 0 else (np.cos(m * phis) if m > 0 else np.sin(-m * phis))
        out[m] = (val * basis).sum(-1) / (nphi if m == 0 else nphi / 2)
    return out


def _inner(gridR, gridz):
    """Nodes that are not on the outer edge of the grid."""
    inner = np.ones((len(gridR), len(gridz)), dtype=bool)
    inner[-1] = False
    inner[:, -1] = False
    if gridz[0] < 0:
        inner[:, 0] = False
    return inner


def _node_error(phi, ref, mask=None):
    """max |dPhi_m| / |Phi_0| over harmonics and nodes."""
    scale = np.abs(ref[0])
    mask = np.ones(scale.shape, dtype=bool) if mask is None else mask
    return max((np.abs(phi[m] - ref[m]) / scale)[mask].max() for m in ref)


def _reference(pos, mass, mmax=6, symmetry=None, gridSizeR=25, gridSizez=25, rmin=0.0, rmax=0.0,
               zmin=0.0, zmax=0.0, derivs=False):
    """The fit by the NumPy transcription of Agama's loops (G = 1)."""
    sym = _parse_symmetry(symmetry)
    zsym = _has(sym, _ST_ZREFL)
    indices = F._azimuthal_indices(0 if _has(sym, _ST_ZROT) else mmax, sym)
    pos, mass = np.asarray(pos, dtype=float), np.asarray(mass, dtype=float)
    R, z = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2), pos[:, 2]
    r = np.sort(np.sqrt(R * R + z * z)[mass != 0])
    rmin, rmax, zmin, zmax = F._grid_extent(gridSizeR, gridSizez, rmin, rmax, zmin, zmax, len(r),
                                            lambda ranks: [float(r[k]) for k in ranks])
    gridR = F._nonuniform_grid(gridSizeR, rmin, rmax)
    gridz = F._nonuniform_grid(gridSizez, zmin, zmax)
    if not zsym:
        gridz = F._mirror_grid(gridz)
    keep = mass != 0
    weights = F._harmonic_weights_reference(pos[keep], mass[keep], indices)
    return (gridR, gridz) + F._node_sums_reference(R[keep], z[keep], weights, gridR, gridz,
                                                   zsym, derivs)


# ---------------------------------------------------------------------------
# 1. the pieces on the host
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("symmetry, mmax, expected", [
    ("n", 2, [0, -1, 1, -2, 2]),
    ("t", 5, [0, 2, 4]),
    ("a", 6, [0]),
    ("s", 6, [0]),
    ("b", 4, [0, -2, 2, -4, 4]),
    ("r", 2, [0, -1, 1, -2, 2]),
    (1, 3, [0, -1, 2, -3]),              # x-reflection: sin of odd m, cos of even m
    (2, 3, [0, 1, 2, 3]),                # y-reflection: cosines only
    (4, 2, [0, -1, 1, -2, 2]),           # z-reflection alone restricts nothing in m
    ("n", 0, [0]),
])
def test_azimuthal_indices(symmetry, mmax, expected):
    assert F._azimuthal_indices(mmax, _parse_symmetry(symmetry)) == expected


def test_grid_matches_agama(tmp_path):
    """``createNonuniformGrid``: the nodes of the CylSpline grids that Agama
    builds itself (here from an analytic density, which takes the same grid
    routine as the particle fit), read back from its export.  The export
    prints 12 to 13 significant digits, which is the tolerance.

    ``agama.nonuniformGrid`` is not the reference: it is a separate Python
    implementation with SciPy's root finder, and stops at a spacing parameter
    A that differs from the C++ one by up to ~1e-11.  Both are converged far
    inside the 1e-6 that Agama asks of A.
    """
    rng = np.random.default_rng(0)
    worst = worst_py = 0.0
    for n in (4, 5, 8, 25, 40, 100):
        for _ in range(3):
            xmin = 10 ** rng.uniform(-2, 0.5)
            xmax = xmin * n * 10 ** rng.uniform(0.01, 4)
            nz = int(rng.choice([4, 6, 9]))
            zmin = 10 ** rng.uniform(-2, 0)
            zmax = zmin * nz * 10 ** rng.uniform(0.01, 3)
            pot = agama.Potential(type="CylSpline", density="Plummer", mass=1.0, scaleRadius=1.0,
                                  mmax=0, gridSizeR=n, Rmin=xmin, Rmax=xmax,
                                  gridSizez=nz, zmin=zmin, zmax=zmax)
            path = str(tmp_path / "grid.coef_cylsp")
            pot.export(path)
            ref = ah.read_coefs(path)
            for mine, theirs in ((F._nonuniform_grid(n, xmin, xmax), ref.R_grid),
                                 (F._nonuniform_grid(nz, zmin, zmax), ref.z_grid)):
                assert mine.shape == theirs.shape
                assert mine[0] == 0 and mine[-1] == mine.max()
                worst = max(worst, np.abs(mine[1:] / theirs[1:] - 1).max())
            b = F._nonuniform_grid(n, xmin, xmax)
            assert b[1] == pytest.approx(xmin, rel=1e-13) and b[-1] == xmax
            worst_py = max(worst_py, np.abs(agama.nonuniformGrid(n, xmin, xmax)[1:] / b[1:] - 1).max())
    _report("grid", vs_agama_export=worst, vs_python_nonuniformGrid=worst_py)
    assert worst < 5e-12
    assert worst_py < 1e-9
    np.testing.assert_array_equal(F._nonuniform_grid(4, 1.0, 3.0), [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(F._nonuniform_grid(2, 1.0, 7.0), [0.0, 7.0])
    np.testing.assert_array_equal(F._mirror_grid(np.array([0.0, 1.0, 3.0])), [-3, -1, 0, 1, 3])


@pytest.mark.parametrize("m", [0, 1, 2, 4, 8, 12])
def test_green_function_against_exact_legendre(m):
    """Agama's approximation to Q_{m-1/2}, which this fit shares: its error
    against the Legendre function from SciPy's 2F1, value and derivative.
    Agama quotes ~1e-8 for m = 0 and a few 1e-6 for m = 12, ten times more for
    the derivative."""
    from scipy.special import gamma, hyp2f1
    n = m - 0.5
    u = 1 + np.logspace(-9, 3, 3000)
    x = 1 / u ** 2
    pref = (2 * u) ** (-1 - n) * np.sqrt(np.pi) * gamma(n + 1) / gamma(n + 1.5)
    q_exact = pref * hyp2f1(1 + n / 2, 0.5 + n / 2, 1.5 + n, x)
    dF = (1 + n / 2) * (0.5 + n / 2) / (1.5 + n) * hyp2f1(2 + n / 2, 1.5 + n / 2, 2.5 + n, x)
    dq_exact = ((-1 - n) * q_exact + pref * dF * (-2 * x)) / u
    q, dq = F._legendre_q(m, u, True)
    np.testing.assert_array_equal(q, F._legendre_q(m, u))
    e_q, e_dq = np.abs(q / q_exact - 1).max(), np.abs(dq / dq_exact - 1).max()
    _report(f"legendreQ m={m}", Q=e_q, dQ=e_dq)
    assert e_q < (3e-8 if m == 0 else 2e-5)
    assert e_dq < (1e-6 if m == 0 else 5e-4)


def test_green_function_is_not_finite_on_the_ring():
    """u = 1 (a particle on the node's ring) and u < 1 (by rounding) give
    NaN, which is what makes Agama, and the kernel, drop the term."""
    for m in (0, 1, 5, 12):
        assert not np.isfinite(F._legendre_q(m, np.array([1.0, 1.0 - 1e-16]))).any()
        assert np.isfinite(F._legendre_q(m, np.array([1.0 + 1e-15, 2.0, 1e6]))).all()


def test_single_precision_tables():
    T, S = F._legendre_tables(), F._single_tables()
    assert S.shape == (13, 35) and S.dtype == np.float32
    assert T["HYPERGEOM_0"].shape == (13, 9) and T["HYPERGEOM_1"].shape == (13, 10)
    np.testing.assert_allclose(S[:, 34], T["Q_PREFACTOR"], rtol=1e-7)
    np.testing.assert_allclose(S[:, 24:34], T["HYPERGEOM_1"], rtol=1e-7)
    # the nearly cancelling zero and pole of three of the fractions were taken out
    paired = {(m, b) for m in range(13) for b in (0, 1) if S[m, 12 * b + 11] != 0}
    assert paired == {(4, 0), (9, 0), (10, 0)}
    for m, b in paired:
        r = S[m, 12 * b + 10]
        low = 1 - T["X_THRESHOLD0"][m]
        assert (r > 1 or r < low) and abs(S[m, 12 * b + 11]) < 1e-5
        assert S[m, 12 * b + 4] == 0 and S[m, 12 * b + 9] == 0       # one degree lower


@pytest.mark.parametrize("m", range(13))
def test_single_precision_green_function(m):
    """F_m in single precision, as the float32 kernel evaluates it, against the
    double-precision function: the rounding of a float, for every order and
    branch.  (The continued fractions evaluated level by level in single
    precision are wrong by up to 1e-2 for m >= 8.)"""
    u = 1 + np.logspace(-9, 3, 100001)
    x = 1 / (u * u)
    ref, dref = F._hypergeom_m(m, x, True)
    val, der = F._hypergeom_single(m, x, True)
    assert val.dtype == np.float32
    ok = np.isfinite(ref)
    err, derr = np.abs(val[ok] / ref[ok] - 1), np.abs(der[ok] / dref[ok] - 1)
    _report(f"single F_{m}", F=err.max(), F_rms=np.sqrt((err ** 2).mean()), dF=derr.max())
    assert err.max() < 2e-6 and derr.max() < 2e-5


# ---------------------------------------------------------------------------
# 2. agreement with Agama
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CASES))
def test_node_values_match_agama(name):
    pot, _ = _agama_fit(name)
    c = _gpu_fit(name)
    ref = _agama_nodes(pot, c.R_grid, c.z_grid, c.m_values)
    err = _node_error(c.phi, ref, _inner(c.R_grid, c.z_grid))
    _report(name, nodes=err)
    assert err < NODES
    c.validate()


@pytest.mark.parametrize("name", sorted(CASES))
def test_exported_coefficients_match_agama(name):
    _, a = _agama_fit(name)
    c = _gpu_fit(name)
    assert c.m_values == a.m_values
    assert c.metadata["symmetry"] == a.metadata["symmetry"]
    for key in ("type", "gridSizeR", "gridSizez", "mmax"):
        assert str(c.metadata[key]) == str(a.metadata[key]), key
    assert c.dphi_dR is None and c.dphi_dz is None and a.dphi_dR is None
    np.testing.assert_allclose(c.R_grid, a.R_grid, rtol=2e-11, atol=0)
    np.testing.assert_allclose(c.z_grid, a.z_grid, rtol=2e-11, atol=0)
    err = _node_error(c.phi, a.phi)
    # each coefficient against itself, where it is not a small difference of large terms
    rel = []
    for m in a.m_values:
        sel = np.abs(a.phi[m]) > 1e-3 * np.abs(a.phi[0])
        rel.append(np.abs(c.phi[m][sel] / a.phi[m][sel] - 1))
    rel = np.concatenate(rel)
    _report(name, export=err, median_rel=float(np.median(rel)), max_rel=float(rel.max()))
    assert err < EXPORT and rel.max() < 1e-8


@pytest.mark.parametrize("name", ["disk_none_m4", "disk_axi", "bar_triax_m8", "bar_none_m8",
                                  "bar_rmin_rmax", "unequal_none_m4"])
def test_forces_match_agama(name):
    """The fitted coefficients in the GPU evaluator against Agama's fit in
    Agama's evaluator, and in Agama's evaluator against the same."""
    pot, _ = _agama_fit(name)
    c = _gpu_fit(name)
    rng = np.random.default_rng(17)
    R = rng.uniform(c.R_grid[1], 0.9 * c.R_grid[-1], 3000)
    phi = rng.uniform(0, 2 * np.pi, 3000)
    z = rng.uniform(-0.9, 0.9, 3000) * np.abs(c.z_grid).max()
    pts = np.column_stack([R * np.cos(phi), R * np.sin(phi), z])
    f_ref, p_ref = pot.force(pts), pot.potential(pts)
    fnorm = np.linalg.norm(f_ref, axis=1)

    gpu = ah.PotentialGPU(c)
    e_f = np.linalg.norm(cp.asnumpy(gpu.force(cp.asarray(pts))) - f_ref, axis=1) / fnorm
    e_p = np.abs(cp.asnumpy(gpu.potential(cp.asarray(pts))) / p_ref - 1)
    cpu = c.materialize_potential()             # through the text format (14 digits)
    e_fc = np.linalg.norm(cpu.force(pts) - f_ref, axis=1) / fnorm
    e_pc = np.abs(cpu.potential(pts) / p_ref - 1)
    _report(name, F_gpu=e_f.max(), F_gpu_median=float(np.median(e_f)), Phi_gpu=e_p.max(),
            F_agama=e_fc.max(), F_agama_median=float(np.median(e_fc)), Phi_agama=e_pc.max())
    assert e_f.max() < FORCE and e_p.max() < FORCE
    assert e_fc.max() < FORCE and e_pc.max() < 1e-10

    # beyond the grid the potential is the asymptote that the consumer of the
    # coefficients derives from the outermost node values: Agama derives the
    # same one from this fit as from its own.  (CylSplinePotentialGPU is not
    # compared there: it keeps the non-axisymmetric terms of the asymptote,
    # which Agama drops; see _determine_asympt_cylspline.)
    R = rng.uniform(1.05, 4.0, 500) * c.R_grid[-1]
    z = rng.uniform(-4.0, 4.0, 500) * np.abs(c.z_grid).max()
    phi = rng.uniform(0, 2 * np.pi, 500)
    out = np.column_stack([R * np.cos(phi), R * np.sin(phi), z])
    f_ref = pot.force(out)
    e_out = np.linalg.norm(cpu.force(out) - f_ref, axis=1) / np.linalg.norm(f_ref, axis=1)
    _report(name + " beyond the grid", F_agama=e_out.max())
    assert e_out.max() < 1e-10


def test_default_parameters_are_agamas():
    """mmax = 6, a 25 x 25 grid chosen from the particles."""
    pos, mass = _sample("bar")
    pot = agama.Potential(type="CylSpline", particles=(pos, mass), symmetry="t")
    c = fit_cylspline_gpu(pos, mass, symmetry="t")
    assert c.m_values == [0, 2, 4, 6] and c.metadata["mmax"] == 6
    assert c.R_grid.shape == (25,) and c.z_grid.shape == (25,)
    ref = _agama_nodes(pot, c.R_grid, c.z_grid, c.m_values)
    assert _node_error(c.phi, ref, _inner(c.R_grid, c.z_grid)) < NODES
    # without z-reflection symmetry the grid in z is mirrored
    c = fit_cylspline_gpu(pos, mass, symmetry="n", mmax=1, gridSizeR=6, gridSizez=5)
    assert c.z_grid.shape == (9,) and c.z_grid[4] == 0 and c.metadata["gridSizez"] == 9
    np.testing.assert_array_equal(c.z_grid, -c.z_grid[::-1])


# ---------------------------------------------------------------------------
# 3. the kernel against the NumPy transcription
# ---------------------------------------------------------------------------

KERNEL_CASES = [
    dict(mmax=3, symmetry="n", gridSizeR=6, gridSizez=4),
    dict(mmax=4, symmetry="t", gridSizeR=7, gridSizez=5),
    dict(mmax=0, symmetry="a", gridSizeR=8, gridSizez=6),
    dict(mmax=4, symmetry="b", gridSizeR=6, gridSizez=5, rmin=0.3, rmax=6.0, zmin=0.2, zmax=3.0),
    dict(mmax=12, symmetry=2, gridSizeR=5, gridSizez=4),
]


@pytest.mark.parametrize("kw", KERNEL_CASES, ids=lambda kw: f"{kw['symmetry']}_m{kw['mmax']}")
@pytest.mark.parametrize("derivs", [False, True], ids=["phi", "derivs"])
def test_kernel_matches_reference(kw, derivs):
    rng = np.random.default_rng(5)
    pos = _bar(700, 6)
    pos[:5, :2] = 0.0                    # particles on the z axis
    mass = 10 ** rng.uniform(4, 6, 700)
    gridR, gridz, Phi, dR, dz = _reference(pos, mass, derivs=derivs, **kw)
    c = fit_cylspline_gpu(pos, mass, useDerivs=derivs, G=1.0, **kw)
    np.testing.assert_array_equal(c.R_grid, gridR)
    np.testing.assert_array_equal(c.z_grid, gridz)
    assert c.m_values == sorted(Phi)
    err = _node_error(c.phi, Phi)
    assert err < KERNEL
    if not derivs:
        assert c.dphi_dR is None and c.dphi_dz is None
        return
    # derivatives in units of the largest m = 0 derivative
    e_R = max(np.abs(c.dphi_dR[m] - dR[m]).max() for m in Phi) / np.abs(dR[0]).max()
    e_z = max(np.abs(c.dphi_dz[m] - dz[m]).max() for m in Phi) / np.abs(dz[0]).max()
    _report(f"kernel {kw['symmetry']} m{kw['mmax']}", Phi=err, dPhidR=e_R, dPhidz=e_z)
    assert e_R < 1e-10 and e_z < 1e-10
    # the potential does not depend on whether derivatives are computed
    plain = fit_cylspline_gpu(pos, mass, G=1.0, **kw)
    assert _node_error(c.phi, plain.phi) < 1e-13
    # on the axis and in the symmetry plane the derivatives vanish
    for m in c.m_values:
        assert np.all(c.dphi_dR[m][0] == 0)
        if c.z_grid[0] == 0:
            assert np.all(c.dphi_dz[m][:, 0] == 0)


def test_derivatives_against_finite_differences():
    """dPhi/dR and dPhi/dz of the reference (and so of the kernel, by the test
    above) are the derivatives of its Phi: Agama's Python interface never
    requests them for particles, so there is nothing of Agama's to compare with."""
    rng = np.random.default_rng(9)
    pos = _bar(400, 7)
    mass = rng.uniform(0.5, 1.5, 400)
    R, z = np.hypot(pos[:, 0], pos[:, 1]), pos[:, 2]
    R0, z0, h = 1.7, 0.45, 2e-5
    gridR = np.array([0.0, R0 - h, R0, R0 + h, 60.0])
    gridz = np.array([-60.0, z0 - h, z0, z0 + h, 60.0])
    weights = F._harmonic_weights_reference(pos, mass, [0, -1, 1, 3, -4])
    Phi, dR, dz = F._node_sums_reference(R, z, weights, gridR, gridz, False, True)
    for m in weights:
        fd_R = (Phi[m][3, 2] - Phi[m][1, 2]) / (2 * h)
        fd_z = (Phi[m][2, 3] - Phi[m][2, 1]) / (2 * h)
        scale = np.abs(dR[0][2, 2]) + np.abs(dz[0][2, 2])
        assert abs(dR[m][2, 2] - fd_R) < 1e-5 * scale, m
        assert abs(dz[m][2, 2] - fd_z) < 1e-5 * scale, m


def test_derivative_sections_load_in_agama():
    """With useDerivs the file carries three sections and Agama interpolates
    with quintic splines; its node values are still the fitted ones."""
    pos, mass = _sample("bar")
    kw = dict(mmax=4, symmetry="t", gridSizeR=12, gridSizez=9)
    c = fit_cylspline_gpu(pos, mass, useDerivs=True, **kw)
    text = c.to_coef_string()
    assert "#dPhi/dR" in text and "#dPhi/dz" in text
    back = ah.read_coefs(text)
    assert back.dphi_dR is not None and back.dphi_dz is not None
    pot = c.materialize_potential()
    ref = _agama_nodes(pot, c.R_grid, c.z_grid, c.m_values)
    assert _node_error(c.phi, ref, _inner(c.R_grid, c.z_grid)) < 1e-11
    # ... and its force at a node is the fitted derivative: sign, scaling and
    # layout of the two extra sections are what Agama expects
    iR, iz = np.meshgrid(np.arange(1, len(c.R_grid) - 1), np.arange(0, len(c.z_grid) - 1), indexing="ij")
    R, z, phi = c.R_grid[iR].ravel(), c.z_grid[iz].ravel(), 0.3
    force = pot.force(np.column_stack([R * np.cos(phi), R * np.sin(phi), z]))
    trig = {m: np.cos(m * phi) if m >= 0 else np.sin(-m * phi) for m in c.m_values}
    dR = sum(c.dphi_dR[m][iR, iz].ravel() * trig[m] for m in c.m_values)
    dz = sum(c.dphi_dz[m][iR, iz].ravel() * trig[m] for m in c.m_values)
    scale = np.abs(dR).max()
    err_R = np.abs(force[:, 0] * np.cos(phi) + force[:, 1] * np.sin(phi) + dR).max() / scale
    err_z = np.abs(force[:, 2] + dz).max() / scale
    _report("derivative sections in Agama", dPhidR=err_R, dPhidz=err_z)
    assert err_R < 1e-10 and err_z < 1e-10
    # the two interpolations of the same particles agree between the nodes
    plain = fit_cylspline_gpu(pos, mass, **kw).materialize_potential()
    pts = _bar(500, 21)
    pts = pts[(np.hypot(pts[:, 0], pts[:, 1]) < c.R_grid[-2]) & (np.abs(pts[:, 2]) < c.z_grid[-2])]
    assert np.abs(pot.potential(pts) / plain.potential(pts) - 1).max() < 0.05


# ---------------------------------------------------------------------------
# 4. edge cases
# ---------------------------------------------------------------------------

EXPLICIT = dict(mmax=2, symmetry="t", gridSizeR=6, gridSizez=5, rmin=0.5, rmax=20.0)


def _assert_same_fit(a, b):
    assert a.m_values == b.m_values
    np.testing.assert_array_equal(a.R_grid, b.R_grid)
    np.testing.assert_array_equal(a.z_grid, b.z_grid)
    for m in a.m_values:
        np.testing.assert_array_equal(a.phi[m], b.phi[m])


def test_massless_particles_are_ignored():
    """Particles without mass change nothing, wherever they are: at the
    origin, on a node, outside the grid, even with a non-finite position.
    (Agama fails if a massless particle sits at the origin or on an axis node.)"""
    pos, mass = _bar(2000, 8), np.full(2000, 1e6)
    ref = fit_cylspline_gpu(pos, mass, **EXPLICIT)
    extra = np.array([[0.0, 0.0, 0.0], [ref.R_grid[2], 0.0, ref.z_grid[1]],
                      [0.0, 0.0, ref.z_grid[2]], [500.0, 0.0, 0.0], [np.nan, 1.0, 1.0]])
    # appended, so that the massive particles keep their places in the sums
    c = fit_cylspline_gpu(np.vstack([pos, extra]), np.append(mass, np.zeros(5)), **EXPLICIT)
    _assert_same_fit(c, ref)
    # interleaved: the same particles in other lanes, equal to rounding
    order = np.random.default_rng(1).permutation(2005)
    c = fit_cylspline_gpu(np.vstack([pos, extra])[order], np.append(mass, np.zeros(5))[order],
                          **EXPLICIT)
    assert _node_error(c.phi, ref.phi) < 1e-13
    # and the automatic grid does not see them either
    kw = dict(mmax=2, symmetry="t", gridSizeR=8, gridSizez=6)
    a = fit_cylspline_gpu(pos, mass, **kw)
    b = fit_cylspline_gpu(np.vstack([pos, extra]), np.append(mass, np.zeros(5)), **kw)
    _assert_same_fit(a, b)


def test_particles_outside_the_grid_are_ignored():
    """As in Agama: R > rmax or |z| > zmax takes a particle out of the sums."""
    pos, mass = _bar(2000, 8), np.full(2000, 1e6)
    kw = dict(mmax=2, symmetry="n", gridSizeR=6, gridSizez=5, rmin=0.5, rmax=6.0, zmin=0.3, zmax=1.0)
    inside = (np.hypot(pos[:, 0], pos[:, 1]) <= 6.0) & (np.abs(pos[:, 2]) <= 1.0)
    assert 0.2 < inside.mean() < 0.98
    timing = {}
    c = fit_cylspline_gpu(pos, mass, _timing=timing, **kw)
    assert timing["n_used"] == inside.sum() and timing["n_outside"] == (~inside).sum()
    _assert_same_fit(c, fit_cylspline_gpu(pos[inside], mass[inside], **kw))
    pot = agama.Potential(type="CylSpline", particles=(pos, mass), **kw)
    ref = _agama_nodes(pot, c.R_grid, c.z_grid, c.m_values)
    assert _node_error(c.phi, ref, _inner(c.R_grid, c.z_grid)) < NODES
    # nothing inside: a potential of zeros, as Agama returns
    far = fit_cylspline_gpu(pos + 100.0, mass, **kw)
    assert far.m_values == [0] and np.all(far.phi[0] == 0)
    assert np.all(agama.Potential(type="CylSpline", particles=(pos + 100.0, mass), **kw)
                  .potential(pos[:10]) == 0)


@pytest.mark.parametrize("where", ["node", "node_rotated", "last_R_node", "z_axis"])
def test_particle_on_a_node_or_on_the_axis(where):
    """A heavy particle exactly on the ring of a grid node contributes nothing
    to that node (its potential is infinite there): Agama drops the term, and
    so does the kernel.  A particle on the z axis only feeds m = 0."""
    pos, mass = _bar(1500, 10), np.full(1500, 1e6)
    grid = fit_cylspline_gpu(pos, mass, **EXPLICIT)
    gR, gz = grid.R_grid, grid.z_grid
    point = {"node": [gR[3], 0.0, gz[2]],
             "node_rotated": [0.6 * gR[3], 0.8 * gR[3], gz[2]],
             "last_R_node": [gR[-1], 0.0, gz[1]],
             "z_axis": [0.0, 0.0, 0.37]}[where]
    pos2, mass2 = np.vstack([pos, point]), np.append(mass, 5e7)
    c = fit_cylspline_gpu(pos2, mass2, **EXPLICIT)
    pot = agama.Potential(type="CylSpline", particles=(pos2, mass2), **EXPLICIT)
    ref = _agama_nodes(pot, gR, gz, c.m_values)
    err = _node_error(c.phi, ref, _inner(gR, gz))
    _report(where, nodes=err)
    assert err < NODES
    _, _, Phi, _, _ = _reference(pos2, mass2, **EXPLICIT)
    assert _node_error(c.phi, {m: F.G_AGAMA * v for m, v in Phi.items()}) < KERNEL
    if where == "node":
        # at that node only the image at -z is felt: half a point mass at distance ~2 z
        extra = c.phi[0][3, 2] - grid.phi[0][3, 2]
        assert extra < 0 and abs(extra) < 2 * F.G_AGAMA * 5e7 / gz[2]
        assert np.all(np.isfinite(c.phi[0]))
    if where == "z_axis":
        for m in c.m_values:
            if m != 0:
                np.testing.assert_array_equal(c.phi[m], grid.phi[m])


def test_massive_particle_on_an_axis_node_is_an_error():
    """The potential of a point mass at a node on the z axis is infinite;
    Agama fails on it as well (its spline refuses the infinite value)."""
    pos, mass = _bar(1500, 10), np.full(1500, 1e6)
    grid = fit_cylspline_gpu(pos, mass, **EXPLICIT)
    pos2, mass2 = np.vstack([pos, [0.0, 0.0, grid.z_grid[2]]]), np.append(mass, 1e6)
    with pytest.raises(ValueError, match="z axis"):
        fit_cylspline_gpu(pos2, mass2, **EXPLICIT)
    with pytest.raises(RuntimeError):
        agama.Potential(type="CylSpline", particles=(pos2, mass2), **EXPLICIT)


def test_input_types_and_determinism():
    pos, mass = _bar(3000, 11), np.full(3000, 2.5e5)
    kw = dict(mmax=3, symmetry="n", gridSizeR=7, gridSizez=5)
    ref = fit_cylspline_gpu(pos, mass, **kw)
    _assert_same_fit(ref, fit_cylspline_gpu(pos, mass, **kw))                    # repeatable
    _assert_same_fit(ref, fit_cylspline_gpu(cp.asarray(pos), cp.asarray(mass), **kw))
    _assert_same_fit(ref, fit_cylspline_gpu(pos.tolist(), 2.5e5, **kw))          # scalar mass
    _assert_same_fit(ref, fit_cylspline_gpu(np.asfortranarray(pos), mass, **kw))
    # single-precision input is converted, not rejected
    c32 = fit_cylspline_gpu(pos.astype(np.float32), mass.astype(np.float32), **kw)
    assert _node_error(c32.phi, ref.phi) < 1e-4
    assert isinstance(ref.phi[0], np.ndarray) and ref.phi[0].dtype == np.float64
    assert ref.phi[0].flags.c_contiguous and ref.phi[0].shape == (7, 9)
    # the result does not depend on how the particles are split among GPU threads
    for lanes in (32, 64, 1024):
        assert _node_error(fit_cylspline_gpu(pos, mass, _lanes=lanes, **kw).phi, ref.phi) < 1e-13


def test_units():
    """G scales the potential and nothing else."""
    pos, mass = _bar(2000, 12), np.full(2000, 1e6)
    kw = dict(mmax=2, symmetry="t", gridSizeR=7, gridSizez=5)
    a = fit_cylspline_gpu(pos, mass, **kw)
    b = fit_cylspline_gpu(pos, mass, G=1.0, **kw)
    np.testing.assert_array_equal(a.R_grid, b.R_grid)
    for m in a.m_values:
        np.testing.assert_allclose(a.phi[m], F.G_AGAMA * b.phi[m], rtol=1e-14)
    # the fit is linear in the masses and scale-free in the lengths
    c = fit_cylspline_gpu(2.0 * pos, 3.0 * mass, **kw)
    np.testing.assert_allclose(c.R_grid, 2.0 * a.R_grid, rtol=1e-13)
    for m in a.m_values:
        np.testing.assert_allclose(c.phi[m], 1.5 * a.phi[m], rtol=1e-9, atol=1e-12 * np.abs(a.phi[0]).max())


def test_timing_breakdown():
    pos, mass = _sample("bar")
    timing = {}
    fit_cylspline_gpu(pos, mass, mmax=4, symmetry="n", _timing=timing)
    parts = ("upload", "grid", "harmonics", "sums", "post")
    assert all(timing[k] >= 0 for k in parts)
    assert sum(timing[k] for k in parts) == pytest.approx(timing["total"], rel=1e-6)
    assert timing["nodes"] == 25 * 49 and timing["orders"] == 5 and timing["harmonics_fitted"] == 9
    assert timing["threads"] == timing["nodes"] * timing["lanes"] and timing["lanes"] % 32 == 0


# ---------------------------------------------------------------------------
# 5. single precision for the m != 0 terms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, limit", [
    ("disk_none_m4", 5e-8), ("bar_triax_m8", 5e-8), ("bar_none_m8", 5e-8),
    ("unequal_none_m4", 5e-8), ("bar_none_m12", 5e-8),
])
def test_float32_harmonics(name, limit):
    c64, c32 = _gpu_fit(name), _gpu_fit(name, "float32")
    np.testing.assert_array_equal(c32.phi[0], c64.phi[0])          # m = 0 is untouched
    assert c32.m_values == c64.m_values
    err = _node_error(c32.phi, c64.phi)
    # and every harmonic against its own size
    own = max(np.abs(c32.phi[m] - c64.phi[m]).max() / np.abs(c64.phi[m]).max()
              for m in c64.m_values if m != 0)
    _report(f"float32 {name}", Phi=err, per_harmonic=own)
    assert 0 < err < limit and own < 3e-6
    # nothing in single precision depends on the unit of mass
    kind, kw = CASES[name]
    pos, mass = _sample(kind)
    for unit in (1e45, 1e-45):
        a = fit_cylspline_gpu(pos, mass * unit, precision="float32", **kw)
        b = fit_cylspline_gpu(pos, mass * unit, **kw)
        assert _node_error(a.phi, b.phi) < limit


def test_float32_derivatives():
    pos, mass = _sample("bar")
    kw = dict(mmax=6, symmetry="n", gridSizeR=10, gridSizez=7, useDerivs=True)
    c64, c32 = fit_cylspline_gpu(pos, mass, **kw), fit_cylspline_gpu(pos, mass, precision="float32", **kw)
    for name in ("dphi_dR", "dphi_dz"):
        a, b = getattr(c64, name), getattr(c32, name)
        np.testing.assert_array_equal(a[0], b[0])
        err = max(np.abs(a[m] - b[m]).max() for m in a) / np.abs(a[0]).max()
        _report(f"float32 {name}", err=err)
        assert 0 < err < 1e-5


def test_float32_is_double_when_there_are_no_harmonics():
    pos, mass = _sample("disk")
    kw = dict(symmetry="a", gridSizeR=10, gridSizez=8)
    _assert_same_fit(fit_cylspline_gpu(pos, mass, **kw),
                     fit_cylspline_gpu(pos, mass, precision="float32", **kw))


# ---------------------------------------------------------------------------
# 6. errors
# ---------------------------------------------------------------------------

def _bad_inputs():
    pos, m = _bar(1000, 13), np.full(1000, 1e6)
    at_origin = pos.copy(); at_origin[7] = 0.0
    nan_pos = pos.copy(); nan_pos[9, 1] = np.nan
    inf_pos = pos.copy(); inf_pos[9, 2] = np.inf
    nan_mass = m.copy(); nan_mass[3] = np.nan
    grid = dict(gridSizeR=6, gridSizez=5)
    return {
        # name: (pos, mass, keywords, message, Agama raises too)
        "massive_at_origin": (at_origin, m, dict(symmetry="t", **grid), "r=0", True),
        "massive_at_origin_explicit_grid":
            (at_origin, m, dict(symmetry="t", rmin=0.1, rmax=50.0, **grid), "r=0", True),
        "all_massless": (pos, 0 * m, dict(symmetry="a", **grid), "no particles", True),
        "all_massless_explicit_grid":
            (pos, 0 * m, dict(symmetry="a", rmin=0.1, rmax=50.0, **grid), "no particles", False),
        "no_particles": (np.empty((0, 3)), np.empty(0), dict(symmetry="a"), "no particles", True),
        "symmetry_missing": (pos, m, dict(mmax=2, **grid), "symmetry is not specified", True),
        "symmetry_99": (pos, m, dict(symmetry=99, **grid), "Invalid symmetry type", True),
        "negative_mmax": (pos, m, dict(mmax=-1, symmetry="n", **grid), "non-negative", True),
        "mmax_13": (pos, m, dict(mmax=13, symmetry="n", **grid), "mmax up to 12", False),
        "rmax_below_rmin":
            (pos, m, dict(symmetry="a", rmin=10.0, rmax=1.0, **grid), "grid parameters", True),
        "zmax_below_zmin":
            (pos, m, dict(symmetry="a", zmin=10.0, zmax=1.0, **grid), "grid parameters", True),
        "negative_rmin": (pos, m, dict(symmetry="a", rmin=-1.0, **grid), "grid parameters", True),
        "grid_of_one": (pos, m, dict(symmetry="a", gridSizeR=1), "grid parameters", True),
        "grid_of_three": (pos, m, dict(symmetry="a", gridSizeR=3), "3 nodes", True),
        "grid_of_three_in_z": (pos, m, dict(symmetry="a", gridSizez=3), "3 nodes", True),
        "two_particles_automatic_grid":
            (pos[:2], m[:2], dict(symmetry="a", **grid), "grid parameters", True),
        "one_particle_automatic_grid":
            (pos[:1], m[:1], dict(symmetry="a", **grid), "two massive particles", None),
        "nan_position": (nan_pos, m, dict(symmetry="n", **grid), "finite", True),
        "infinite_position": (inf_pos, m, dict(symmetry="n", **grid), "finite", False),
        "nan_mass": (pos, nan_mass, dict(symmetry="n", **grid), "finite", False),
        "bad_precision": (pos, m, dict(symmetry="a", precision="float16"), "precision", False),
        "positions_not_n_by_3": (pos[:, :2], m, dict(symmetry="a"), "shape", False),
        "masses_of_wrong_length": (pos, m[:-1], dict(symmetry="a"), "mass", False),
    }


@pytest.mark.parametrize("name", sorted(_bad_inputs()))
def test_errors(name):
    pos, mass, kw, message, agama_too = _bad_inputs()[name]
    with pytest.raises(ValueError, match=message):
        fit_cylspline_gpu(pos, mass, **kw)
    if agama_too:
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            agama.Potential(type="CylSpline", particles=(pos, mass), **kw)


def test_one_particle_with_an_explicit_grid():
    """Legal, and the ring potential of one particle is easy to check: at a
    node on the z axis it is -G m / distance."""
    pos, mass = np.array([[1.5, 2.0, 0.4]]), np.array([3e6])
    c = fit_cylspline_gpu(pos, mass, symmetry="n", mmax=2, gridSizeR=5, gridSizez=4,
                          rmin=0.5, rmax=10.0)
    expected = -F.G_AGAMA * 3e6 / np.sqrt(2.5 ** 2 + (c.z_grid - 0.4) ** 2)
    np.testing.assert_allclose(c.phi[0][0], expected, rtol=1e-14)
    assert np.all(c.phi[1][0] == 0) and np.all(c.phi[-2][0] == 0)
    pot = agama.Potential(type="CylSpline", particles=(pos, mass), symmetry="n", mmax=2,
                          gridSizeR=5, gridSizez=4, rmin=0.5, rmax=10.0)
    ref = _agama_nodes(pot, c.R_grid, c.z_grid, c.m_values)
    assert _node_error(c.phi, ref, _inner(c.R_grid, c.z_grid)) < NODES


# ---------------------------------------------------------------------------
# 7. the text format, fit_potential(gpu=True), PotentialGPU
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["disk_none_m4", "bar_triax_m8", "bar_code_4_zrefl", "disk_axi"])
def test_round_trip_through_the_text_format(name):
    c = _gpu_fit(name)
    back = ah.read_coefs(c.to_coef_string())
    assert isinstance(back, ah.CylSplineCoefs)
    assert back.m_values == c.m_values
    for key in ("type", "gridSizeR", "gridSizez", "mmax", "symmetry"):
        assert str(back.metadata[key]) == str(c.metadata[key])
    np.testing.assert_allclose(back.R_grid, c.R_grid, rtol=1e-13)
    np.testing.assert_allclose(back.z_grid, c.z_grid, rtol=1e-13)
    for m in c.m_values:
        np.testing.assert_allclose(back.phi[m], c.phi[m], rtol=1e-13, atol=0)
    # the same text loads in Agama and gives the fitted node values back
    pot = agama.Potential(type="CylSpline", particles=_sample(CASES[name][0]), **CASES[name][1])
    mine = c.materialize_potential()
    pts = _bar(300, 14)
    pts = pts[(np.hypot(pts[:, 0], pts[:, 1]) < c.R_grid[-2]) & (np.abs(pts[:, 2]) < c.z_grid[-2])]
    assert np.abs(mine.potential(pts) / pot.potential(pts) - 1).max() < 1e-10


def test_fit_potential_gpu(tmp_path):
    rng = np.random.default_rng(15)
    halo = rng.normal(size=(20_000, 3)) * 20.0
    stars, gas = _disk(5000, 16), _disk(1500, 17)
    snap = ah.create_snapshot_dict(
        halo, np.full(20_000, 1e6), pos_star=stars, mass_star=np.full(5000, 1e5),
        pos_gas=gas, mass_gas=np.full(1500, 5e4),
        temperature_gas=10 ** rng.uniform(3.5, 6.0, 1500))
    kw = dict(nsnap=7, sym=["n", "t"], pole_l=[2, 4], rmax_sel=200.0, rmax_exp=60.0,
              halo="MW", verbose=False)
    cpu = ah.fit_potential(snap, save_dir=tmp_path / "cpu", kind="bar", **kw)
    gpu = ah.fit_potential(snap, save_dir=tmp_path / "gpu", kind="bar", gpu=True, **kw)
    assert [os.path.basename(p) for p in gpu["cylspline"]] == \
           [os.path.basename(p) for p in cpu["cylspline"]]
    assert len(gpu["cylspline"]) == 4 and gpu["multipole"] == []
    pts = _disk(400, 18)
    for a, b in zip(gpu["cylspline"], cpu["cylspline"]):
        ca, cb = ah.read_coefs(a), ah.read_coefs(b)
        assert ca.m_values == cb.m_values and ca.metadata == cb.metadata
        np.testing.assert_allclose(ca.R_grid, cb.R_grid, rtol=2e-11)
        assert _node_error(ca.phi, cb.phi) < EXPORT
        fa, fb = ah.load_agama_potential(a).force(pts), ah.load_agama_potential(b).force(pts)
        assert (np.linalg.norm(fa - fb, axis=1) / np.linalg.norm(fb, axis=1)).max() < FORCE
    # both expansions on the GPU
    both = ah.fit_potential(snap, save_dir=tmp_path / "both", gpu=True, **dict(kw, sym="a", pole_l=2))
    assert len(both["multipole"]) == len(both["cylspline"]) == 1
    assert ah.load_agama_potential(both["cylspline"][0]).potential([1.0, 2.0, 0.5]) < 0


def test_fit_potential_gpu_does_not_need_agama(tmp_path):
    """With gpu=True neither expansion touches Agama: run with the import blocked."""
    code = f"""
import sys
sys.modules["agama"] = None                 # 'import agama' now raises ImportError
import numpy as np
from nbody_streams import agama_helper as ah
rng = np.random.default_rng(3)
halo = rng.normal(size=(5000, 3)) * 20.0
R, phi = rng.exponential(3.0, 3000), rng.uniform(0, 2 * np.pi, 3000)
stars = np.column_stack([R * np.cos(phi), R * np.sin(phi), rng.normal(0, 0.3, 3000)])
snap = ah.create_snapshot_dict(halo, np.full(5000, 1e6), pos_star=stars, mass_star=np.full(3000, 1e5))
out = ah.fit_potential(snap, nsnap=3, sym="t", pole_l=2, rmax_sel=100.0, rmax_exp=50.0,
                       save_dir={str(tmp_path)!r}, gpu=True, verbose=False)
assert len(out["multipole"]) == 1 and len(out["cylspline"]) == 1
c = ah.read_coefs(out["cylspline"][0])
assert c.m_values == [0, 2] and (c.phi[0] < 0).all()
try:
    ah.fit_potential(snap, nsnap=3, rmax_sel=100.0, save_dir={str(tmp_path)!r}, verbose=False)
except ImportError:
    print("OK")
"""
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert run.returncode == 0 and run.stdout.strip().endswith("OK"), run.stderr[-2000:]


def test_potential_gpu_takes_the_result():
    """The coefficients go straight into the GPU evaluator, no text in between."""
    pos, mass = _sample("bar")
    c = fit_cylspline_gpu(pos, mass, mmax=4, symmetry="n")
    pot_gpu, pot_cpu = ah.PotentialGPU(c), c.materialize_potential()
    rng = np.random.default_rng(8)
    pts = _bar(2000, 19)
    pts = pts[(np.hypot(pts[:, 0], pts[:, 1]) < c.R_grid[-2]) & (np.abs(pts[:, 2]) < c.z_grid[-2])]
    f_gpu, f_cpu = cp.asnumpy(pot_gpu.force(cp.asarray(pts))), pot_cpu.force(pts)
    assert (np.linalg.norm(f_gpu - f_cpu, axis=1) / np.linalg.norm(f_cpu, axis=1)).max() < FORCE
    p_gpu, p_cpu = cp.asnumpy(pot_gpu.potential(cp.asarray(pts))), pot_cpu.potential(pts)
    assert np.abs(p_gpu / p_cpu - 1).max() < 1e-9
    # the fitted potential is the potential of the particles: against a direct sum
    far = rng.normal(size=(50, 3)) * np.array([4.0, 4.0, 1.0])
    far = far[(np.hypot(far[:, 0], far[:, 1]) < c.R_grid[-2]) & (np.abs(far[:, 2]) < c.z_grid[-2])]
    direct = np.array([-(F.G_AGAMA * mass / np.linalg.norm(pos - p, axis=1)).sum() for p in far])
    fitted = cp.asnumpy(pot_gpu.potential(cp.asarray(far)))
    assert np.median(np.abs(fitted / direct - 1)) < 0.05
