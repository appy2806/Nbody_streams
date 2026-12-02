"""
test_fit_multipole.py
~~~~~~~~~~~~~~~~~~~~~
Tests for ``fit_multipole_gpu``, the GPU port of
``agama.Potential(type='Multipole', particles=...)``.

Tolerances
----------
Errors are quoted in units of the l = 0 term at the same grid node:
``|dPhi_lm| / |Phi_00|`` for the potential and ``|d(dPhi_lm/dr)| r / |Phi_00|``
for its radial derivative.  The fit itself carries a sampling noise of order
``N**-0.5`` (4e-3 for the 60 000 particles used here) in the same units.

Two comparisons with Agama are made for every case, on identical particles:

*at Agama's smoothing parameter* (``PINNED``, 1e-7)
    Agama prints the smoothing parameter lambda of its l = 0 fit at
    ``LOGLEVEL=3``.  With lambda fixed to that value the two codes compute
    the same thing and must agree to rounding.  Measured: 7e-12 to 3e-9, and
    4e-8 in one case with empty grid nodes; limited by Agama's inner solver
    (which stops at |gradient| < 1e-8), by the six digits lambda is printed
    with, and by the text format of the coefficient file.

*free* (``FREE``, 1e-4, i.e. 2.5 % of the sampling noise)
    Each code searches for the lambda that maximises a cross-validation score
    which is flat near its optimum to ~1e-10, the level of Agama's solver
    noise.  The searches usually stop at the same lambda to ~1e-5, but can
    stop anywhere along the flat part, up to ~1e-3 apart.  Measured here:
    5e-13 to 2e-9; 2e-5 has been seen with other samples.

Where the radial grid has nodes without particles Agama's inner solver fails
to converge at some of the trial lambdas, its search takes a path that cannot
be followed, and the free comparison is looser (``FREE_EMPTY``, 3e-3; measured
1e-3 in one of the three such cases, 2e-8 or better in the other two).

Forces are compared through Agama's own evaluator, built from each set of
coefficients, at radii outside the innermost grid segments (Agama's inner
extrapolation amplifies differences of the coefficients there), in units of
``|Phi| / r``.

Covers
------
1.  Agreement with Agama: every symmetry class, lmax / mmax, explicit, partly
    explicit and automatic grids, grid sizes, smoothing, unequal masses,
    massless particles, empty radial shells.
2.  The cross-validation score itself, evaluation by evaluation.
3.  The particle sums of the kernel against NumPy and SciPy.
4.  Massless particles, input types, determinism, units.
5.  ``precision='float32'`` against ``'float64'``.
6.  Errors, each also raised by Agama.
7.  ``fit_potential(gpu=True)`` and ``PotentialGPU`` on the result.
"""

from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
agama = pytest.importorskip("agama")
agama.setUnits(mass=1, length=1, velocity=1)

from nbody_streams import agama_helper as ah                      # noqa: E402
from nbody_streams.agama_helper import _fit_multipole as F        # noqa: E402
from nbody_streams.agama_helper import fit_multipole_gpu          # noqa: E402

try:
    cp.cuda.Device(0).compute_capability
except Exception:                                                 # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

PINNED = 1e-7           # same smoothing parameter
FREE = 1e-4             # each code's own smoothing parameter
FREE_EMPTY = 3e-3       # ... where Agama's solver does not converge
N = 60_000


# ---------------------------------------------------------------------------
# particles
# ---------------------------------------------------------------------------

def _directions(n, rng):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1)[:, None]


def _halo(n=N, seed=1, a=5.0, q=(1.0, 0.8, 0.6), shift=(0.3, -0.2, 0.1), rcut=80.0):
    """A Hernquist sphere of scale radius *a*, flattened by *q* and shifted, so
    that every spherical harmonic is excited."""
    rng = np.random.default_rng(seed)
    s = np.sqrt(rng.uniform(0.0, (rcut / (rcut + a)) ** 2, n))    # sqrt(M(<r) / M)
    return (a * s / (1 - s))[:, None] * _directions(n, rng) * np.array(q) + np.array(shift)


def _shell(n, r0, r1, seed, q=(1.0, 0.8, 0.6)):
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(r0), np.log(r1), n))
    return r[:, None] * _directions(n, rng) * np.array(q)


@functools.lru_cache(maxsize=None)
def _sample(kind):
    rng = np.random.default_rng(99)
    if kind == "halo":
        return _halo(), np.full(N, 1e6)
    if kind == "unequal":
        return _halo(), 10 ** rng.uniform(4, 8, N)
    if kind == "massless":
        m = 10 ** rng.uniform(4, 8, N)
        m[rng.random(N) < 0.3] = 0.0
        return _halo(), m
    if kind == "heavy":                  # the unit of mass matters to Agama, see CASES
        return _halo(), np.full(N, 1e51)
    if kind == "light":
        return _halo(), np.full(N, 1e-24)
    if kind == "cluster":                # a star cluster: 1e5 Msun within a few pc
        return _halo(a=0.003, rcut=0.05, shift=(2e-4, -1e-4, 5e-5)), np.full(N, 1e5 / N)
    if kind == "nbody":                  # G = 1, total mass 1
        return _halo(a=1.0, rcut=20.0, shift=(0.05, -0.03, 0.02)), np.full(N, 1.0 / N)
    if kind == "two_shells":
        xyz = np.vstack([_shell(N // 2, 0.1, 1.0, 5), _shell(N // 2, 100.0, 1000.0, 6)])
        return xyz, np.full(N, 1e6)
    if kind == "one_shell":
        return _shell(N, 1.0, 10.0, 7), np.full(N, 1e6)
    raise KeyError(kind)


#: name -> (sample, keywords of the fit, grid has nodes without particles)
#:
#: The last block is about the unit of mass.  The l > 0 terms are ratios to the
#: l = 0 term and do not depend on it, but Agama finds their smoothing
#: parameter by a root search that stops 1e-4 of a scaled variable away from
#: the root, and where that leaves it depends on the numbers the search runs
#: on: the masses in Agama's internal units.  Far from unit masses the search
#: stops percents away from the root, and reproducing Agama then needs the
#: same internal units.
CASES = {
    # symmetry classes
    "spherical":            ("halo", dict(lmax=0, symmetry="s"), False),
    "no_symmetry_l0":       ("halo", dict(lmax=0), False),
    "spherical_drops_lmax": ("halo", dict(lmax=4, symmetry="s"), False),
    "axisymmetric":         ("halo", dict(lmax=6, symmetry="a"), False),
    "triaxial":             ("halo", dict(lmax=8, symmetry="t"), False),
    "bisymmetric":          ("halo", dict(lmax=4, symmetry="b"), False),
    "reflection":           ("halo", dict(lmax=3, symmetry="r"), False),
    "none":                 ("halo", dict(lmax=4, symmetry="n"), False),
    "name_spelled_out":     ("halo", dict(lmax=2, symmetry="Triaxial"), False),
    "code_1_xrefl":         ("halo", dict(lmax=3, symmetry=1), False),
    "code_16_zrot":         ("halo", dict(lmax=3, symmetry=16), False),
    "code_3_as_string":     ("halo", dict(lmax=3, symmetry="3"), False),
    # orders
    "defaults":             ("halo", dict(symmetry="n"), False),
    "mmax_2_of_5":          ("halo", dict(lmax=5, mmax=2, symmetry="n"), False),
    "mmax_0":               ("halo", dict(lmax=4, mmax=0, symmetry="n"), False),
    "lmax_10":              ("halo", dict(lmax=10, symmetry="b"), False),
    # grids
    "explicit_grid":        ("halo", dict(lmax=2, symmetry="t", rmin=0.05, rmax=70.0), False),
    "only_rmin":            ("halo", dict(lmax=0, symmetry="s", rmin=0.2), False),
    "only_rmax":            ("halo", dict(lmax=0, symmetry="s", rmax=30.0), False),
    "grid_4":               ("halo", dict(lmax=2, symmetry="t", gridSizeR=4), False),
    "grid_15":              ("halo", dict(lmax=2, symmetry="t", gridSizeR=15), False),
    "grid_40":              ("halo", dict(lmax=2, symmetry="a", gridSizeR=40), False),
    # smoothing of the l > 0 terms
    "smoothing_0":          ("halo", dict(lmax=4, symmetry="t", smoothing=0.0), False),
    "smoothing_10":         ("halo", dict(lmax=4, symmetry="t", smoothing=10.0), False),
    # masses
    "unequal_masses":       ("unequal", dict(lmax=4, symmetry="n"), False),
    "massless_particles":   ("massless", dict(lmax=4, symmetry="n"), False),
    # grid nodes that no particle reaches (the isSingular branch)
    "empty_shell":          ("two_shells", dict(lmax=2, symmetry="n", rmin=0.15, rmax=800.0), True),
    "empty_shell_auto":     ("two_shells", dict(lmax=0, symmetry="s"), True),
    "grid_beyond_particles": ("one_shell", dict(lmax=4, symmetry="t", rmin=0.01, rmax=1e4), True),
    # units of mass
    "star_cluster":         ("cluster", dict(lmax=4, symmetry="n"), False),
    "huge_masses":          ("heavy", dict(lmax=4, symmetry="n"), False),
    "tiny_masses":          ("light", dict(lmax=4, symmetry="n"), False),
    "no_units":             ("nbody", dict(lmax=4, symmetry="n"), False),
}

#: cases fitted with G = 1, against an Agama that was not given any units
NO_UNITS = {"no_units"}


def _fit(name, **extra):
    kind, kw, _ = CASES[name]
    if name in NO_UNITS:
        extra["G"] = 1.0
    return fit_multipole_gpu(*_sample(kind), **kw, **extra)


# ---------------------------------------------------------------------------
# Agama, run in a subprocess so that LOGLEVEL=3 shows its smoothing parameter
# ---------------------------------------------------------------------------

_CHILD = """
import json, sys
import numpy as np
import agama
if sys.argv[4] == "units":
    agama.setUnits(mass=1, length=1, velocity=1)
d = np.load(sys.argv[1])
agama.Potential(type="Multipole", particles=(d["xyz"], d["m"]),
                **json.loads(sys.argv[2])).export(sys.argv[3])
"""


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("fit_multipole")


_REFERENCE = {}


def _reference(name, workdir):
    """Agama's fit of a case: its coefficients, and the evaluations of its
    search for the smoothing parameter as (lambda, converged, CV score)."""
    if name not in _REFERENCE:
        kind, kw, _ = CASES[name]
        xyz, m = _sample(kind)
        npz, out = workdir / f"{kind}.npz", workdir / f"{name}.coef_mul"
        if not npz.exists():
            np.savez(npz, xyz=xyz, m=m)
        res = subprocess.run(
            [sys.executable, "-c", _CHILD, str(npz), json.dumps(kw), str(out),
             "none" if name in NO_UNITS else "units"],
            env=dict(os.environ, LOGLEVEL="3"), capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stderr[-2000:]
        rows = [(float(lam), int(it) > 0, float(cv)) for lam, it, cv in re.findall(
            r"lambda=([0-9.eE+-]+), #iter=(-?\d+), logL=[0-9.eE+-]+, CV=([0-9.eE+-]+)",
            res.stdout + res.stderr)]
        _REFERENCE[name] = ah.read_coefs(str(out)), rows
    return _REFERENCE[name]


def _agama_lambdas(rows):
    """The smoothing parameter Agama settles on: the best score among the
    evaluations whose solver converged.  Agama prints twelve digits of the
    score, so there can be several candidates."""
    good = [r for r in rows if r[1]]
    if not good:
        return []
    best = max(r[2] for r in good)
    return [r[0] for r in good if r[2] >= best - 2e-12 * abs(best)]


def _errors(c, ca):
    """Largest difference of Phi and of r dPhi/dr, in units of |Phi_00|."""
    scale = np.abs(ca.phi[:, [0]])
    return (float((np.abs(c.phi - ca.phi) / scale).max()),
            float((np.abs(c.dphi_dr - ca.dphi_dr) * ca.R_grid[:, None] / scale).max()))


def _force_error(c, ca, seed=3, n=2000):
    """Largest difference of the forces of two coefficient sets, both through
    Agama's evaluator, in units of |Phi| / r, outside the four innermost grid
    segments."""
    rng = np.random.default_rng(seed)
    first = min(4, len(c.R_grid) - 2)
    r = np.exp(rng.uniform(np.log(c.R_grid[first]), np.log(c.R_grid[-1]), n))
    pts = r[:, None] * _directions(n, rng)
    p1 = ah.load_agama_potential(c.to_coef_string())
    p2 = ah.load_agama_potential(ca.to_coef_string())
    scale = np.abs(p2.potential(pts)) / r
    return float((np.linalg.norm(p1.force(pts) - p2.force(pts), axis=1) / scale).max())


def _report(name, **values):
    print(f"\n    {name:22s} " + "  ".join(
        f"{k}={v:.1e}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items()))


# ---------------------------------------------------------------------------
# 1. agreement with Agama
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CASES))
def test_same_layout_as_agama(name, workdir):
    """Grid, columns, the columns that vanish, exported lmax and symmetry."""
    ca, _ = _reference(name, workdir)
    c = _fit(name)
    c.validate()
    np.testing.assert_allclose(c.R_grid, ca.R_grid, rtol=2e-10)   # Agama writes 11 digits
    assert list(c.lm_labels) == list(ca.lm_labels)
    for key in ("lmax", "gridSizeR", "symmetry"):                 # read back as text
        assert str(c.metadata[key]) == str(ca.metadata[key]), key
    assert [bool(np.any(col)) for col in c.phi.T] == [bool(np.any(col)) for col in ca.phi.T]
    # and the text form survives a round trip, through this package and Agama
    path = workdir / f"{name}.gpu.coef_mul"
    path.write_text(c.to_coef_string())
    np.testing.assert_allclose(ah.read_coefs(str(path)).phi, c.phi, rtol=1e-12, atol=0)
    assert agama.Potential(str(path)).potential(c.R_grid[3], 0, 0) < 0


@pytest.mark.parametrize("name", sorted(CASES))
def test_agrees_with_agama_at_its_smoothing_parameter(name, workdir):
    ca, rows = _reference(name, workdir)
    candidates = _agama_lambdas(rows)
    if not candidates:
        pytest.skip("this Agama build does not print its smoothing parameter at LOGLEVEL=3")
    fits = [_fit(name, _lam=lam) for lam in candidates]
    errors = [max(_errors(c, ca)) for c in fits]
    c = fits[int(np.argmin(errors))]
    e_phi, e_dphi = _errors(c, ca)
    e_force = _force_error(c, ca)
    _report(name, Phi=e_phi, dPhi=e_dphi, force=e_force, candidates=len(candidates))
    assert e_phi < PINNED and e_dphi < PINNED
    assert e_force < 10 * PINNED


@pytest.mark.parametrize("name", sorted(CASES))
def test_agrees_with_agama(name, workdir):
    empty = CASES[name][2]
    ca, rows = _reference(name, workdir)
    info = {}
    c = _fit(name, _timing=info)
    assert info["singular"] is empty
    e_phi, e_dphi = _errors(c, ca)
    e_force = _force_error(c, ca)
    _report(name, Phi=e_phi, dPhi=e_dphi, force=e_force, lam=info["lam"],
            lam_agama=(_agama_lambdas(rows) or [float("nan")])[-1])
    tol = FREE_EMPTY if empty else FREE
    assert e_phi < tol and e_dphi < tol
    assert e_force < 10 * tol


def test_empty_shell_fit_is_as_good_as_agamas(workdir):
    """Where the two fits differ most, neither is closer to the truth: both
    reproduce the exact monopole potential of the particles equally well."""
    xyz, m = _sample("two_shells")
    ca, _ = _reference("empty_shell_auto", workdir)
    c = fit_multipole_gpu(xyz, m, lmax=0, symmetry="s")
    r = np.sort(np.linalg.norm(xyz, axis=1))
    inside = np.searchsorted(r, c.R_grid)
    cum_inv = np.concatenate([[0.0], np.cumsum(1.0 / r)])
    exact = -F.G_AGAMA * m[0] * (inside / c.R_grid + cum_inv[-1] - cum_inv[inside])
    mine = np.abs(c.phi[:, 0] / exact - 1)
    theirs = np.abs(ca.phi[:, 0] / exact - 1)
    _report("vs exact monopole", mine=float(mine.max()), agama=float(theirs.max()))
    assert mine.max() < 1.5 * theirs.max() + 1e-4
    assert np.median(mine) < 1e-3


# ---------------------------------------------------------------------------
# 2. the cross-validation score
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["spherical", "triaxial", "unequal_masses", "grid_4",
                                  "empty_shell", "grid_beyond_particles"])
def test_cross_validation_score_matches_agama(name, workdir):
    """The first evaluations of the two searches are at the same smoothing
    parameters (Agama's ``findMin`` is ported step by step); wherever both
    solvers converged, the scores agree to Agama's solver tolerance."""
    _, rows = _reference(name, workdir)
    if not rows:
        pytest.skip("this Agama build does not print its smoothing parameter at LOGLEVEL=3")
    info = {}
    _fit(name, _timing=info)
    compared, worst = 0, 0.0
    for (lam_a, ok_a, cv_a), (lam, cv, ok) in zip(rows, info["history"]):
        if abs(lam / lam_a - 1) > 2e-6:          # Agama prints seven digits
            break
        if ok_a and ok:
            compared += 1
            worst = max(worst, abs(cv - cv_a))
    _report(name, same_lambda_evaluations=compared, worst_CV_difference=worst)
    assert compared >= 4
    assert worst < 2e-8 * max(1.0, abs(rows[0][2]))


def test_fixed_lambda_is_used():
    xyz, m = _sample("halo")
    info = {}
    fit_multipole_gpu(xyz, m, lmax=0, _lam=1e-6, _timing=info)
    assert info["lam"] == 1e-6 and info["n_lambda"] == 1


# ---------------------------------------------------------------------------
# 3. the sums of the kernel against NumPy / SciPy
# ---------------------------------------------------------------------------

def _reference_basis(x, grid):
    """Agama's ``bsplineNaturalCubicValues`` by de Boor's recursion, dense."""
    size = grid.size
    ind = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, size - 2)
    x0 = np.clip(x, grid[0], grid[-1])
    B = [b + d * (x - x0) for b, d in zip(F._bspl_values(x0, ind, grid, 3),
                                          F._bspl_derivs(x0, ind, grid, 3, 1))]
    start, B = F._fold_natural(B, ind, grid)
    out = np.zeros((x.size, size + 3))
    for b in range(4):
        out[np.arange(x.size), start + b] += B[b]
    assert not np.any(out[:, size:])
    return out[:, :size]


def _reference_harmonics(xyz, terms):
    """The real harmonics of ``computeSphericalHarmonicsFromParticles``:
    2 sqrt(pi) Y_l^m, times sqrt(2) cos(m phi) or sqrt(2) sin(|m| phi)."""
    from math import factorial
    from scipy.special import lpmv
    r = np.linalg.norm(xyz, axis=1)
    ct, phi = xyz[:, 2] / r, np.arctan2(xyz[:, 1], xyz[:, 0])
    Y = np.empty((len(xyz), len(terms)))
    for k, (l, m) in enumerate(terms):
        am = abs(m)
        norm = np.sqrt((2 * l + 1) * factorial(l - am) / factorial(l + am))
        Y[:, k] = norm * lpmv(am, l, ct) * (
            1.0 if m == 0 else np.sqrt(2) * (np.cos(am * phi) if m > 0 else np.sin(am * phi)))
    return Y


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("lmax, mmax, sym, nodes", [
    (0, 0, F._ST_SPHERICAL, 12), (5, 5, 0, 12), (6, 3, 0, 3), (9, 9, F._ST_TRIAXIAL, 30),
    (4, 4, F._ST_REFL, 7),
])
def test_particle_sums_match_numpy(lmax, mmax, sym, nodes, single):
    rng = np.random.default_rng(4)
    n = 5000
    xyz = _shell(n, 0.01, 1000.0, 8) + 1e-3          # a tenth of them outside the grid
    xyz[:20, :2] = 0.0                               # on the z axis
    xyz[20:40, 2] = 0.0                              # in the plane
    m = 10 ** rng.uniform(0, 5, n)
    m[rng.random(n) < 0.2] = 0.0
    xyz[np.flatnonzero(m == 0)[:5]] = 0.0            # massless at the origin
    xyz[np.flatnonzero(m == 0)[5:8]] = np.nan        # massless and nowhere
    grid = np.log(np.geomspace(0.1, 100.0, nodes))
    terms = F._harmonic_terms(lmax, mmax, sym)

    S = F._particle_sums(cp.asarray(xyz), cp.asarray(m), F._basis_for(grid), terms, lmax, mmax,
                         single=single)

    keep = m > 0
    w, x = m[keep], np.log(np.linalg.norm(xyz[keep], axis=1))
    B = _reference_basis(x, grid)
    Y = _reference_harmonics(xyz[keep], terms)[:, 1:]

    def close(a, b, tol):
        assert np.abs(a - b).max() <= tol * np.abs(b).max()

    assert S["n_used"] == keep.sum()
    assert (S["n_bad_mass"], S["n_at_origin"], S["n_bad_pos"]) == (0, 0, 0)
    assert S["min_w"] == w.min()
    close(S["sum_w"], w.sum(), 1e-13)
    close(S["sum_wx"], (w * x).sum(), 1e-12)
    close(S["sum_wx2"], (w * x * x).sum(), 1e-12)
    close(S["V"], B.T @ w, 1e-12)
    close(S["W"], B.T @ w ** 2, 1e-12)
    close(S["BTB"], B.T @ (w[:, None] ** 2 * B), 1e-12)
    close(S["C"], B.T @ (w[:, None] * B), 1e-12)
    if len(terms) > 1:
        close(S["Z"], B.T @ (w[:, None] * Y), 2e-6 if single else 1e-11)
    # the basis functions add up to one everywhere, also beyond the grid
    close(S["V"].sum(), w.sum(), 1e-12)
    close(S["C"].sum(), w.sum(), 1e-12)


def test_bad_particles_are_counted():
    xyz, m = _halo(2000, seed=2), np.full(2000, 1.0)
    m[3], m[4], m[5] = -1.0, np.inf, np.nan
    xyz[10] = 0.0
    xyz[11, 1], xyz[12, 2] = np.nan, np.inf
    grid = np.log(np.geomspace(0.1, 50.0, 10))
    S = F._particle_sums(cp.asarray(xyz), cp.asarray(m), F._basis_for(grid),
                         F._harmonic_terms(0, 0, F._ST_SPHERICAL), 0, 0)
    assert (S["n_bad_mass"], S["n_at_origin"], S["n_bad_pos"]) == (3, 1, 2)
    assert S["n_used"] == 2000 - 6


# ---------------------------------------------------------------------------
# 4. massless particles, input types, determinism, units
# ---------------------------------------------------------------------------

def test_massless_particles_are_ignored():
    xyz, m = _sample("massless")
    xyz = xyz.copy()
    gone = np.flatnonzero(m == 0)
    xyz[gone[:10]] = 0.0                 # at the origin, where a massive one is an error
    xyz[gone[10:20]] = np.nan
    kw = dict(lmax=4, symmetry="n")
    info = {}
    c = fit_multipole_gpu(xyz, m, _timing=info, **kw)
    keep = m > 0
    d = fit_multipole_gpu(xyz[keep], m[keep], _lam=info["lam"], **kw)
    np.testing.assert_array_equal(c.R_grid, d.R_grid)
    e_phi, e_dphi = _errors(fit_multipole_gpu(xyz, m, _lam=info["lam"], **kw), d)
    assert e_phi < 1e-11 and e_dphi < 1e-10
    assert max(_errors(c, d)) < FREE


def test_input_types():
    xyz, m = _sample("halo")
    kw = dict(lmax=2, symmetry="t")
    ref = fit_multipole_gpu(xyz, m, **kw)
    for pos, mass in ((cp.asarray(xyz), cp.asarray(m)),            # already on the GPU
                      (xyz, 1e6),                                   # one mass for all
                      (np.asfortranarray(xyz), m.astype(np.float32)),
                      (xyz.tolist(), m.tolist())):
        c = fit_multipole_gpu(pos, mass, **kw)
        np.testing.assert_array_equal(c.phi, ref.phi)
        np.testing.assert_array_equal(c.dphi_dr, ref.dphi_dr)
    assert isinstance(ref, ah.MultipoleCoefs) and ref.times is None
    assert ref.phi.shape == ref.dphi_dr.shape == (25, 9)


def test_deterministic():
    xyz, m = _sample("unequal")
    a = fit_multipole_gpu(xyz, m, lmax=6, symmetry="n")
    b = fit_multipole_gpu(xyz, m, lmax=6, symmetry="n")
    np.testing.assert_array_equal(a.phi, b.phi)
    np.testing.assert_array_equal(a.dphi_dr, b.dphi_dr)


def test_gravitational_constant():
    assert F.G_AGAMA == agama.G
    xyz, m = _sample("halo")
    a = fit_multipole_gpu(xyz, m, lmax=0)
    b = fit_multipole_gpu(xyz, m, lmax=0, G=1.0)
    np.testing.assert_allclose(b.phi * F.G_AGAMA, a.phi, rtol=1e-15)
    # the fit is linear in the masses ...
    c = fit_multipole_gpu(xyz, 8.0 * m, lmax=0)
    np.testing.assert_allclose(c.phi, 8.0 * a.phi, rtol=1e-13)
    # ... except that the smoothing of the l > 0 terms is found by a search
    # that stops close to the root, at a place that depends on the unit of mass
    kw = dict(lmax=4, symmetry="n")
    a, b = fit_multipole_gpu(xyz, m, **kw), fit_multipole_gpu(xyz, m, G=1.0, **kw)
    b.phi *= F.G_AGAMA
    b.dphi_dr *= F.G_AGAMA
    assert 0 < max(_errors(b, a)) < 1e-7


def test_agama_mass_unit():
    """The masses Agama computes with: see CASES."""
    assert F._agama_mass_unit(1.0) == 1.0                    # no units: G = 1
    # a length of 2.7183 kpc and a time of 3.1416 Myr, with G = 1
    kpc_per_myr = 977.7922216807891                          # in km/s
    unit = 2.7183 * (2.7183 / 3.1416 * kpc_per_myr) ** 2 / F.G_AGAMA
    assert F._agama_mass_unit(F.G_AGAMA) == pytest.approx(1.0 / unit, rel=1e-9)
    assert F._agama_mass_unit(1e10 * F.G_AGAMA) == pytest.approx(1e10 / unit, rel=1e-9)


def test_monopole_reproduces_the_enclosed_mass():
    """An absolute check: -r^2 dPhi_00/dr / G is the mass inside r, to within
    the sampling noise (a few N**-0.5; the fitted density is smooth)."""
    xyz, m = _sample("halo")
    c = fit_multipole_gpu(xyz, m, lmax=0)
    r = np.linalg.norm(xyz, axis=1)
    enclosed = np.array([m[r < R].sum() for R in c.R_grid])
    fitted = c.dphi_dr[:, 0] * c.R_grid ** 2 / F.G_AGAMA
    mid = slice(5, -3)
    assert np.abs(fitted[mid] / enclosed[mid] - 1).max() < 5 * N ** -0.5


# ---------------------------------------------------------------------------
# 5. single-precision harmonics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind, kw", [
    ("halo", dict(lmax=8, symmetry="n")),
    ("unequal", dict(lmax=6, symmetry="t")),
    ("two_shells", dict(lmax=4, symmetry="n", rmin=0.15, rmax=800.0)),
])
def test_float32_harmonics(kind, kw):
    xyz, m = _sample(kind)
    c64 = fit_multipole_gpu(xyz, m, **kw)
    c32 = fit_multipole_gpu(xyz, m, precision="float32", **kw)
    np.testing.assert_array_equal(c32.phi[:, 0], c64.phi[:, 0])      # l = 0 is untouched
    np.testing.assert_array_equal(c32.dphi_dr[:, 0], c64.dphi_dr[:, 0])
    e_phi, e_dphi = _errors(c32, c64)
    _report(f"float32 {kind}", Phi=e_phi, dPhi=e_dphi)
    assert 0 < e_phi < 2e-7 and e_dphi < 2e-6
    # nothing in single precision depends on the unit of mass
    for unit in (1e45, 1e-45):
        e_phi, e_dphi = _errors(fit_multipole_gpu(xyz, m * unit, precision="float32", **kw),
                                fit_multipole_gpu(xyz, m * unit, **kw))
        assert e_phi < 2e-7 and e_dphi < 2e-6


def test_float32_is_double_when_there_are_no_harmonics():
    xyz, m = _sample("halo")
    a = fit_multipole_gpu(xyz, m, lmax=0)
    b = fit_multipole_gpu(xyz, m, lmax=0, precision="float32")
    np.testing.assert_array_equal(a.phi, b.phi)


# ---------------------------------------------------------------------------
# 6. errors
# ---------------------------------------------------------------------------

def _bad_inputs():
    xyz, m = _halo(3000, seed=5), np.full(3000, 1e6)
    at_origin = xyz.copy(); at_origin[7] = 0.0
    negative = m.copy(); negative[3] = -1.0
    nan_pos = xyz.copy(); nan_pos[9, 1] = np.nan
    return {
        # name: (pos, mass, keywords, message, Agama raises too)
        "massive_at_origin": (at_origin, m, dict(lmax=0, symmetry="s"), "r=0", True),
        "massive_at_origin_explicit_grid":
            (at_origin, m, dict(lmax=0, symmetry="s", rmin=0.1, rmax=50.0), "r=0", True),
        "negative_mass": (xyz, negative, dict(lmax=0, symmetry="s"), "non-negative", True),
        "all_massless": (xyz, 0 * m, dict(lmax=0, symmetry="s"), "no particles", True),
        "all_massless_explicit_grid":
            (xyz, 0 * m, dict(lmax=0, symmetry="s", rmin=0.1, rmax=50.0), "no particles", True),
        "no_particles": (np.empty((0, 3)), np.empty(0), dict(lmax=0), "no particles", True),
        "symmetry_missing": (xyz, m, dict(lmax=2), "symmetry is not specified", True),
        "mmax_above_lmax": (xyz, m, dict(lmax=2, mmax=3, symmetry="n"), "expansion order", True),
        "negative_lmax": (xyz, m, dict(lmax=-1, symmetry="n"), "expansion order", True),
        "rmax_below_rmin":
            (xyz, m, dict(lmax=0, symmetry="s", rmin=10.0, rmax=1.0), "grid parameters", True),
        "negative_rmin": (xyz, m, dict(lmax=0, symmetry="s", rmin=-1.0), "grid parameters", True),
        "grid_of_two": (xyz, m, dict(lmax=0, symmetry="s", gridSizeR=2), "gridSizeR", True),
        "symmetry_7": (xyz, m, dict(lmax=2, symmetry=7), "invalid symmetry", True),
        "symmetry_99": (xyz, m, dict(lmax=2, symmetry=99), "Invalid symmetry type", True),
        "too_little_smoothing":
            (xyz, m, dict(lmax=2, symmetry="t", smoothing=-0.5), "degrees of freedom", True),
        "non_finite_position": (nan_pos, m, dict(lmax=2, symmetry="n"), "finite", True),
        "bad_precision": (xyz, m, dict(lmax=0, precision="float16"), "precision", False),
        "positions_not_n_by_3": (xyz[:, :2], m, dict(lmax=0), "shape", False),
        "masses_of_wrong_length": (xyz, m[:-1], dict(lmax=0), "mass", False),
    }


@pytest.mark.parametrize("name", sorted(_bad_inputs()))
def test_errors(name):
    pos, mass, kw, message, agama_too = _bad_inputs()[name]
    with pytest.raises(ValueError, match=message):
        fit_multipole_gpu(pos, mass, **kw)
    if agama_too:
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            agama.Potential(type="Multipole", particles=(pos, mass), **kw)


def test_singular_normal_equations():
    """Too few particles for the l > 0 terms: a clear error, not garbage."""
    xyz, m = _halo(3, seed=6), np.ones(3)
    with pytest.raises((ValueError, RuntimeError)):
        fit_multipole_gpu(xyz, m, lmax=2, symmetry="n", rmin=0.1, rmax=50.0)


# ---------------------------------------------------------------------------
# 7. fit_potential(gpu=True) and PotentialGPU
# ---------------------------------------------------------------------------

def test_fit_potential_gpu(tmp_path):
    xyz, m = _halo(40_000, seed=11), np.full(40_000, 1e6)
    disk = _halo(8000, seed=12, a=3.0, q=(1.0, 1.0, 0.1), shift=(0, 0, 0))
    snap = ah.create_snapshot_dict(xyz, m, pos_star=disk, mass_star=np.full(8000, 1e5))
    kw = dict(nsnap=7, sym=["n", "t"], pole_l=[2, 4], rmax_sel=200.0, rmax_exp=100.0,
              halo="MW", verbose=False)
    cpu = ah.fit_potential(snap, save_dir=tmp_path / "cpu", kind="dark", **kw)
    gpu = ah.fit_potential(snap, save_dir=tmp_path / "gpu", kind="dark", gpu=True, **kw)
    assert [os.path.basename(p) for p in gpu["multipole"]] == \
           [os.path.basename(p) for p in cpu["multipole"]]
    assert len(gpu["multipole"]) == 4 and gpu["cylspline"] == []
    pts = _halo(500, seed=13)
    for a, b in zip(gpu["multipole"], cpu["multipole"]):
        ca, cb = ah.read_coefs(a), ah.read_coefs(b)
        assert max(_errors(ca, cb)) < FREE
        fa, fb = ah.load_agama_potential(a).force(pts), ah.load_agama_potential(b).force(pts)
        assert np.abs(fa / fb - 1).max() < 10 * FREE
    # with the disc: the Multipole on the GPU, the CylSpline by Agama
    both = ah.fit_potential(snap, save_dir=tmp_path / "both", gpu=True,
                            **dict(kw, sym="a", pole_l=2))
    assert len(both["multipole"]) == len(both["cylspline"]) == 1
    assert ah.load_agama_potential(both["cylspline"][0]).potential([1.0, 2.0, 0.5]) < 0


def test_potential_gpu_takes_the_result():
    """The coefficients go straight into the GPU evaluator.  Compared with
    Agama's evaluator on the same coefficients outside the innermost grid
    segments, where the two evaluators' inner extrapolations differ."""
    xyz, m = _sample("halo")
    c = fit_multipole_gpu(xyz, m, lmax=4, symmetry="n")
    rng = np.random.default_rng(8)
    r = np.exp(rng.uniform(np.log(c.R_grid[7]), np.log(c.R_grid[-1]), 3000))
    pts = r[:, None] * _directions(3000, rng)
    pot_gpu, pot_cpu = ah.PotentialGPU(c), c.materialize_potential()
    f_gpu, f_cpu = cp.asnumpy(pot_gpu.force(cp.asarray(pts))), pot_cpu.force(pts)
    assert (np.linalg.norm(f_gpu - f_cpu, axis=1) / np.linalg.norm(f_cpu, axis=1)).max() < 1e-4
    p_gpu, p_cpu = cp.asnumpy(pot_gpu.potential(cp.asarray(pts))), pot_cpu.potential(pts)
    assert np.abs(p_gpu / p_cpu - 1).max() < 1e-6
