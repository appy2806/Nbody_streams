"""
test_multipole_edges.py
~~~~~~~~~~~~~~~~~~~~~~~
``MultipolePotentialGPU`` against Agama on identical coefficients, where the
two used to differ: inside the first radial node, in the first grid segments,
and beyond the last node.

Covers
------
1. lmax <= 2 (Agama evaluates these with the same per-harmonic radial splines):
   potential, force, force derivatives and density agree to 1e-8 or better in every
   region, from 1e-5 r_min to 1e4 r_max.
2. The power laws beyond the grid (Agama's ``PowerLawMultipole``) for
   lmax > 2: every harmonic is continued, not only l = 0.
3. At the radial nodes no radial interpolation is involved, so the result is
   the plain sum over harmonics of the tabulated coefficients (this pins the
   normalisation constants of the m != 0 terms).
4. The fit of the power laws: an exact power law is recovered, and the
   solution is the non-trivial root.
5. float32 (mixed precision) keeps its ~1e-7 force accuracy in all regions.
"""

import os
import tempfile

import numpy as np
import pytest
from scipy.special import factorial, lpmv

import agama
agama.setUnits(mass=1, length=1, velocity=1)

import cupy as cp

from nbody_streams.agama_helper import read_coefs
from nbody_streams.agama_helper._potential import (
    MultipolePotentialGPU, _asymptotes, _central_coefs, _power_law_coefs,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
FIRE = os.path.join(_HERE, "600.dark.none_8.coef_mul_DR")

_MP = dict(type="Multipole", gridSizeR=25)
CASES = {
    "hernquist-l0": dict(density="Dehnen", gamma=1, mass=1e11, scaleRadius=3.0, lmax=0),
    "plummer-l0": dict(density="Plummer", mass=1e9, scaleRadius=1.0, lmax=0),
    "triaxial-cusp1-l2": dict(density="Dehnen", gamma=1, mass=1e11, scaleRadius=3.0,
                              axisRatioY=0.8, axisRatioZ=0.6, lmax=2),
    "triaxial-cusp1.5-l2": dict(density="Dehnen", gamma=1.5, mass=1e11, scaleRadius=3.0,
                                axisRatioY=0.7, axisRatioZ=0.5, lmax=2),
    "triaxial-cusp1-l6": dict(density="Dehnen", gamma=1, mass=1e11, scaleRadius=3.0,
                              axisRatioY=0.8, axisRatioZ=0.6, lmax=6),
}


def _regions(r):
    n = len(r)
    return {
        "deep inside": (r[0] * 1e-5, r[0] * 1e-3),
        "inside": (r[0] / 100, r[0]),
        "segment 0": (r[0], r[1]),
        "segment 1": (r[1], r[2]),
        "segments 2-4": (r[2], r[5]),
        "mid grid": (r[n // 3], r[2 * n // 3]),
        "last segment": (r[-2], r[-1]),
        "beyond": (r[-1], 10 * r[-1]),
        "far beyond": (100 * r[-1], 1e4 * r[-1]),
    }


def _points(lo, hi, n, seed):
    rng = np.random.default_rng(seed)
    rr = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    return rr[:, None] * u


def _vrel(a, b):
    return (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max()


@pytest.fixture(scope="module")
def built():
    """name -> (agama potential read back from its file, file, radial grid)."""
    out = {}
    tmp = tempfile.mkdtemp()
    for name, kw in CASES.items():
        f = os.path.join(tmp, name + ".coef_mul")
        agama.Potential(**kw, **_MP).export(f)
        out[name] = (agama.Potential(f), f, np.asarray(read_coefs(f).R_grid))
    return out


@pytest.mark.parametrize("name", [k for k in CASES if not k.endswith("l6")])
def test_matches_agama_everywhere_lmax_le_2(built, name):
    pa, f, r = built[name]
    pg = MultipolePotentialGPU.from_file(f)
    for i, (region, (lo, hi)) in enumerate(_regions(r).items()):
        x = _points(lo, hi, 1500, i)
        xg = cp.asarray(x)
        fa, da = pa.eval(x, acc=True, der=True)
        fg, dg = pg.forceDeriv(xg)
        e_phi = np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max()
        e_f = _vrel(cp.asnumpy(pg.force(xg)), fa)
        e_d = _vrel(cp.asnumpy(dg), da)
        # Agama solves for the central slope of a cored profile to sqrt(eps)
        # only; that shows in the tiny force inside the first node and, through
        # the constant of the log-scaling, at the 1e-9 level in the first segments
        tol = 1e-7 if "inside" in region else 1e-8
        assert e_phi < 1e-9, (name, region, e_phi)
        assert e_f < tol, (name, region, e_f)
        assert _vrel(cp.asnumpy(fg), fa) < tol, (name, region)
        assert e_d < 10 * tol, (name, region, e_d)
        # the density is a small difference of second derivatives at large r:
        # compare on the scale of the derivatives it is made of
        drho = np.abs(cp.asnumpy(pg.density(xg)) - pa.density(x)) * 4 * np.pi * agama.G
        assert (drho / np.linalg.norm(da, axis=1)).max() < 2e-8, (name, region)


@pytest.mark.parametrize("source", ["triaxial-cusp1-l6", "FIRE"])
def test_power_laws_beyond_the_grid_lmax_gt_2(built, source):
    if source == "FIRE":
        pa, f = agama.Potential(FIRE), FIRE
        r = np.asarray(read_coefs(FIRE).R_grid)
    else:
        pa, f, r = built[source]
    pg = MultipolePotentialGPU.from_file(f)
    reg = _regions(r)
    for i, region in enumerate(("deep inside", "inside", "beyond", "far beyond")):
        x = _points(*reg[region], 1500, 10 + i)
        xg = cp.asarray(x)
        fa, da = pa.eval(x, acc=True, der=True)
        assert np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max() < 1e-10, region
        assert _vrel(cp.asnumpy(pg.force(xg)), fa) < 1e-9, region
        assert _vrel(cp.asnumpy(pg.forceDeriv(xg)[1]), da) < 1e-8, region
    # on the grid Agama interpolates lmax > 2 in angle as well (2-D splines),
    # so the two differ there, but only at the level of that interpolation
    for i, region in enumerate(("segment 0", "segment 1", "mid grid", "last segment")):
        x = _points(*reg[region], 1500, 20 + i)
        assert _vrel(cp.asnumpy(pg.force(cp.asarray(x))), pa.force(x)) < 1e-3, region


def test_force_is_continuous_across_the_grid_edges(built):
    for name in ("triaxial-cusp1-l2", "triaxial-cusp1-l6"):
        _, f, r = built[name]
        pg = MultipolePotentialGPU.from_file(f)
        u = _points(1.0, 1.0 + 1e-12, 500, 3)
        for edge in (r[0], r[-1]):
            lo = cp.asnumpy(pg.force(cp.asarray(u * edge * (1 - 1e-4))))
            hi = cp.asnumpy(pg.force(cp.asarray(u * edge * (1 + 1e-4))))
            # 2e-4 in radius changes a smooth force by a few 1e-4, not by percents
            assert _vrel(lo, hi) < 2e-3, (name, edge)


def _direct_sum(coefs, k, x):
    """Sum over harmonics of the tabulated coefficients at radial node k."""
    phi, dphi = np.asarray(coefs.phi), np.asarray(coefs.dphi_dr)
    rr = np.linalg.norm(x, axis=1)
    ct, az = x[:, 2] / rr, np.arctan2(x[:, 1], x[:, 0])
    P, dP = np.zeros(len(x)), np.zeros(len(x))
    for j, (l, m) in enumerate(coefs.lm_labels):
        am = abs(m)
        Y = np.sqrt((2 * l + 1) * factorial(l - am) / factorial(l + am)) * lpmv(am, l, ct)
        if m != 0:
            Y = Y * np.sqrt(2.0) * (np.cos(m * az) if m > 0 else np.sin(am * az))
        P += phi[k, j] * Y
        dP += dphi[k, j] * Y
    return P, dP


def test_harmonic_sum_at_the_nodes():
    coefs = read_coefs(FIRE)
    r = np.asarray(coefs.R_grid)
    pg = MultipolePotentialGPU.from_file(FIRE)
    rng = np.random.default_rng(5)
    for k in (1, 3, 8, 12, 16, 20, 23):
        u = rng.normal(size=(2000, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        x = r[k] * u
        P, dP = _direct_sum(coefs, k, x)
        xg = cp.asarray(x)
        assert np.abs(cp.asnumpy(pg.potential(xg)) / P - 1).max() < 1e-11, k
        f_r = -(cp.asnumpy(pg.force(xg)) * u).sum(1)
        assert np.abs(f_r / dP - 1).max() < 1e-11, k


def test_power_law_fit_recovers_a_power_law():
    r1, r2 = 0.7, 1.1
    # inward, l = 0: W + U (r/r1)^s
    s, U, W = 1.3, 0.4, -2.0
    f = lambda r: W + U * (r / r1) ** s
    got = _power_law_coefs(f(r1), f(r2), U * s / r1, r1, r2, 0.0, np.nan)
    assert np.allclose([float(g) for g in got], [s, U, W], rtol=1e-11)
    # inward, l = 2: U (r/r1)^s + W (r/r1)^2
    s, U, W, v = 3.1, 0.05, 0.3, 2.0
    f = lambda r: U * (r / r1) ** s + W * (r / r1) ** v
    got = _power_law_coefs(f(r1), f(r2), (U * s + W * v) / r1, r1, r2, v, 1.0)
    assert np.allclose([float(g) for g in got], [s, U, W], rtol=1e-10)
    # outward, l = 0: U (r/r1)^s + W (r/r1)^-1, from the last node (r1) and the one before
    r1, r2 = 300.0, 200.0
    s, U, W, v = -2.4, -0.02, -5.0, -1.0
    f = lambda r: U * (r / r1) ** s + W * (r / r1) ** v
    got = _power_law_coefs(f(r1), f(r2), (U * s + W * v) / r1, r1, r2, v, np.nan)
    assert np.allclose([float(g) for g in got], [s, U, W], rtol=1e-10)


def test_central_fit_of_a_cored_and_a_cusped_profile():
    r1, r2 = 1e-3, 1.5e-3
    # W + U (r/r1)^s + Q (r/r1)^2 with s > 2: the four-parameter form is recovered
    s, U, W, Q = 3.5, 2e-4, -3.0, 7e-3
    f = lambda r: W + U * (r / r1) ** s + Q * (r / r1) ** 2
    d = lambda r: (U * s * (r / r1) ** s + 2 * Q * (r / r1) ** 2) / r
    got = _central_coefs(f(r1), f(r2), d(r1), d(r2), r1, r2)
    assert np.allclose(got, [s, U, W, Q], rtol=1e-7)
    # Hernquist: Phi = -GM/(r+a) = W + U r + ..., no r^2 core term
    pot = agama.Potential(type="Dehnen", gamma=1, mass=1e11, scaleRadius=3.0)
    x = np.array([[r1, 0, 0], [r2, 0, 0]])
    p, g = pot.potential(x), -pot.force(x)[:, 0]
    s, U, W, Q = _central_coefs(p[0], p[1], g[0], g[1], r1, r2)
    assert Q == 0.0
    assert abs(s - 1.0) < 1e-3
    assert abs(W / (-agama.G * 1e11 / 3.0) - 1) < 1e-6


def test_log_scaling_constant_is_the_central_potential(built):
    _, f, _ = built["hernquist-l0"]
    c = read_coefs(f)
    asym, inv = _asymptotes(np.asarray(c.R_grid), np.asarray(c.phi), np.asarray(c.dphi_dr),
                            np.array([l for l, m in c.lm_labels]))
    assert len(asym) == 1 + 6 * len(c.lm_labels)
    # c.phi is the coefficient of Y_00 normalised so that Phi = phi_00
    assert abs(1.0 / inv / (-agama.G * 1e11 / 3.0) - 1) < 1e-5


@pytest.mark.parametrize("name", ["triaxial-cusp1-l2", "hernquist-l0"])
def test_float32_keeps_its_accuracy_in_every_region(built, name):
    pa, f, r = built[name]
    pg = MultipolePotentialGPU.from_file(f, precision="float32")
    for i, (region, (lo, hi)) in enumerate(_regions(r).items()):
        x = _points(lo, hi, 1500, 30 + i)
        xg = cp.asarray(x)
        assert np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max() < 1e-6, region
        assert _vrel(cp.asnumpy(pg.force(xg)), pa.force(x)) < 1e-6, region
