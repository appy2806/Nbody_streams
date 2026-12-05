"""
test_multipole_nonuniform.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``MultipolePotentialGPU`` on a radial grid that is not log-uniform.

Agama exports a King model as an l = 0 Multipole whose nodes are a factor ~4
apart in radius at the centre and crowded at the truncation radius.  The GPU
kernels look the radial interval up in O(1), which needs equal steps in ln r,
so such a grid is tabulated on a fine log-uniform one.  What is tabulated has
to be Agama's own spline (the quintic in ln r of the log-scaled coefficients,
built on the grid as given): a cubic through the unscaled values, which an
earlier version used, was wrong by 1e-3 to 1e-2 in the force everywhere
inside the scale radius.

Covers
------
1. King models (the default progenitor of ``fast_sims``) for several W0 and
   ``trunc``: potential, force, force derivatives and density against Agama
   from 1e-3 of the scale radius to far beyond the truncation radius, through
   every construction route.
2. A triaxial lmax = 2 expansion with nodes removed irregularly: the l > 0
   terms on a non-uniform grid.
3. The tabulation itself: exact at fine nodes that are nodes of the original
   grid, and converging where a fine interval contains one.
4. A log-uniform grid is not resampled.
5. float32 (mixed precision) on a resampled grid.
"""

import os

import numpy as np
import pytest

agama = pytest.importorskip("agama")
cp = pytest.importorskip("cupy")
agama.setUnits(mass=1, length=1, velocity=1)

from nbody_streams.agama_helper import PotentialGPU, read_coefs
from nbody_streams.agama_helper._potential import (
    MultipolePotentialGPU, _build_multipole_data, _resample_quintic, _solve_quintic_d2,
)

RS = 0.01            # kpc: a globular cluster
MASS = 2e4
KING = [(1.0, 1.0), (3.0, 1.0), (5.0, 1.0), (7.0, 1.0), (9.0, 1.0), (5.0, 2.0), (3.0, 0.5)]


def _king(W0, trunc):
    return agama.Potential(type="King", mass=MASS, scaleRadius=RS, W0=W0, trunc=trunc)


def _points(lo, hi, n, seed):
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    return r[:, None] * u


def _vrel(a, b):
    return (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max()


def _grid(pot, tmp_path):
    f = str(tmp_path / "export.coef_mul")
    pot.export(f)
    return read_coefs(f), f


@pytest.mark.parametrize("W0, trunc", KING)
def test_king_matches_agama(W0, trunc, tmp_path):
    pa = _king(W0, trunc)
    mc, _ = _grid(pa, tmp_path)
    r = np.asarray(mc.R_grid)
    steps = np.diff(np.log(r))
    assert steps.max() / steps.min() > 10, "the King grid is expected to be non-uniform"

    pg = MultipolePotentialGPU.from_agama(pa)
    regions = {
        "inner grid": (max(1e-3 * RS, 1.01 * r[0]), 0.1 * RS),
        "core": (0.1 * RS, RS),
        "envelope": (RS, r[-1]),
        "beyond": (r[-1], 1e3 * r[-1]),
    }
    for i, (region, (lo, hi)) in enumerate(regions.items()):
        x = _points(lo, hi, 4000, i)
        xg = cp.asarray(x)
        fa, da = pa.eval(x, acc=True, der=True)
        fg, dg = pg.forceDeriv(xg)
        assert np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max() < 1e-10, region
        assert _vrel(cp.asnumpy(pg.force(xg)), fa) < 1e-8, region
        assert _vrel(cp.asnumpy(fg), fa) < 1e-8, region
        assert _vrel(cp.asnumpy(dg), da) < 1e-6, region
        # the density on the scale of the second derivatives it is made of
        drho = np.abs(cp.asnumpy(pg.density(xg)) - pa.density(x)) * 4 * np.pi * agama.G
        assert (drho / np.linalg.norm(da, axis=1)).max() < 1e-6, region


def test_king_inside_the_first_node(tmp_path):
    """Inside the first node both codes follow the same power law; the force
    there is ~1e-6 of its peak and carries the rounding of that fit."""
    pa = _king(5.0, 1.0)
    mc, _ = _grid(pa, tmp_path)
    pg = MultipolePotentialGPU.from_agama(pa)
    x = _points(1e-3 * mc.R_grid[0], mc.R_grid[0], 2000, 5)
    xg = cp.asarray(x)
    assert np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max() < 1e-12
    assert _vrel(cp.asnumpy(pg.force(xg)), pa.force(x)) < 1e-6


@pytest.mark.parametrize("route", ["factory", "from_agama", "coefs", "file"])
def test_king_routes_agree(route, tmp_path):
    pa = _king(3.0, 1.0)
    mc, f = _grid(pa, tmp_path)
    pg = {
        "factory": lambda: PotentialGPU(type="King", mass=MASS, scaleRadius=RS, W0=3.0, trunc=1.0),
        "from_agama": lambda: PotentialGPU(pa),
        "coefs": lambda: PotentialGPU(mc),
        "file": lambda: PotentialGPU(file=f),
    }[route]()
    x = _points(1e-2 * RS, 10 * RS, 5000, 11)
    assert _vrel(cp.asnumpy(pg.force(cp.asarray(x))), pa.force(x)) < 1e-8


def test_king_moving_progenitor_matches_agama():
    """The shape fast_sims builds: a King progenitor on a centre table."""
    t = np.linspace(0.0, 2.0, 41)
    cen = np.column_stack([t, 8 * np.cos(t), 8 * np.sin(t), 0.3 * t])
    kw = dict(type="King", mass=MASS, scaleRadius=RS, W0=5.0, trunc=1.0)
    pa = agama.Potential(center=cen, **kw)
    pg = PotentialGPU(center=cen, **kw)
    for tt in (0.0, 0.73, 1.9):
        c = np.array([8 * np.cos(tt), 8 * np.sin(tt), 0.3 * tt])
        x = c + _points(0.05 * RS, 20 * RS, 3000, 3)
        fa = pa.force(x, t=tt)
        fg = cp.asnumpy(pg.force(cp.asarray(x), t=tt))
        # the centre spline is evaluated to rounding of |c| ~ 8 kpc, i.e.
        # 1e-15 kpc on offsets of >= 5e-4 kpc
        assert _vrel(fg, fa) < 1e-8, tt


def test_irregular_grid_with_harmonics(tmp_path):
    """lmax = 2 (Agama sums the harmonics too) on a grid with nodes removed."""
    src = agama.Potential(type="Multipole", density="Dehnen", gamma=1, mass=1e11,
                          scaleRadius=3.0, axisRatioY=0.8, axisRatioZ=0.6, lmax=2,
                          gridSizeR=40, rmin=0.01, rmax=300.0)
    mc, _ = _grid(src, tmp_path)
    keep = np.array([0, 1, 2, 4, 5, 9, 10, 11, 15, 16, 20, 21, 22, 27, 28, 30, 33, 34, 38, 39])
    mc.R_grid = np.asarray(mc.R_grid)[keep]
    mc.phi = np.asarray(mc.phi)[keep]
    mc.dphi_dr = np.asarray(mc.dphi_dr)[keep]
    mc.metadata = dict(mc.metadata, gridSizeR=str(len(keep)))
    f = str(tmp_path / "irregular.coef_mul")
    with open(f, "w") as fh:
        fh.write(mc.to_coef_string())
    pa = agama.Potential(f)
    pg = MultipolePotentialGPU(mc)
    r = mc.R_grid
    assert pg._n_intervals + 1 >= 1000          # resampled
    for i, (lo, hi) in enumerate([(1.01 * r[0], r[3]), (r[3], r[-4]), (r[-4], r[-1]),
                                  (r[-1], 100 * r[-1]), (0.01 * r[0], r[0])]):
        x = _points(lo, hi, 4000, 20 + i)
        xg = cp.asarray(x)
        fa, da = pa.eval(x, acc=True, der=True)
        fg, dg = pg.forceDeriv(xg)
        assert np.abs(cp.asnumpy(pg.potential(xg)) / pa.potential(x) - 1).max() < 1e-9, i
        assert _vrel(cp.asnumpy(pg.force(xg)), fa) < 1e-7, i
        assert _vrel(cp.asnumpy(dg), da) < 1e-5, i


def test_resampling_reproduces_the_spline():
    rng = np.random.default_rng(7)
    x = np.cumsum(np.concatenate([[0.0], rng.uniform(0.02, 1.5, 24)]))
    f = np.column_stack([np.sin(x), np.exp(-0.3 * x)])
    df = np.column_stack([np.cos(x), -0.3 * np.exp(-0.3 * x)])
    d2 = _solve_quintic_d2(x, f, df)

    def spline(xx):
        i = np.clip(np.searchsorted(x, xx, side="right") - 1, 0, len(x) - 2)
        H = (x[i + 1] - x[i])[:, None]
        s = (xx - x[i])[:, None] / H
        f0, f1, m0, m1 = f[i], f[i + 1], df[i] * H, df[i + 1] * H
        q0, q1 = d2[i] * H * H, d2[i + 1] * H * H
        d = f1 - f0
        a3 = 10 * d - 6 * m0 - 4 * m1 - 1.5 * q0 + 0.5 * q1
        a4 = -15 * d + 8 * m0 + 7 * m1 + 1.5 * q0 - q1
        a5 = 6 * d - 3 * m0 - 3 * m1 + 0.5 * (q1 - q0)
        return f0 + s * (m0 + s * (0.5 * q0 + s * (a3 + s * (a4 + s * a5))))

    probe = rng.uniform(x[0], x[-1], 20000)
    errs = []
    for n_new in (500, 1000, 2000):
        xn, fn, dfn, d2n = _resample_quintic(x, f, df, d2, n_new)
        assert np.allclose(np.diff(xn), xn[1] - xn[0], rtol=1e-10, atol=0)
        assert np.array_equal(fn[[0, -1]], f[[0, -1]])
        assert np.array_equal(dfn[[0, -1]], df[[0, -1]])
        h = xn[1] - xn[0]
        j = np.clip(((probe - xn[0]) / h).astype(int), 0, n_new - 2)
        s = ((probe - xn[j]) / h)[:, None]
        f0, f1, m0, m1 = fn[j], fn[j + 1], dfn[j] * h, dfn[j + 1] * h
        q0, q1 = d2n[j] * h * h, d2n[j + 1] * h * h
        d = f1 - f0
        a3 = 10 * d - 6 * m0 - 4 * m1 - 1.5 * q0 + 0.5 * q1
        a4 = -15 * d + 8 * m0 + 7 * m1 + 1.5 * q0 - q1
        a5 = 6 * d - 3 * m0 - 3 * m1 + 0.5 * (q1 - q0)
        val = f0 + s * (m0 + s * (0.5 * q0 + s * (a3 + s * (a4 + s * a5))))
        ref = spline(probe)
        # fine intervals that hold no original node reproduce the spline
        clean = np.searchsorted(x, xn[j], side="right") == np.searchsorted(x, xn[j + 1], side="left")
        assert clean.sum() > 0.8 * len(probe)
        assert np.abs(val - ref)[clean].max() < 1e-13
        errs.append(np.abs(val - ref).max())
    assert errs[0] < 1e-8
    assert errs[2] < errs[0] / 30          # ~h^4 where a node is straddled


def test_log_uniform_grid_is_not_resampled(tmp_path):
    src = agama.Potential(type="Multipole", density="Plummer", mass=1e9, scaleRadius=1.0,
                          lmax=0, gridSizeR=25)
    mc, _ = _grid(src, tmp_path)
    data = _build_multipole_data(mc)
    assert data["n_intervals"] == 24
    assert np.array_equal(data["r_grid"], np.asarray(mc.R_grid))


def test_float32_on_a_resampled_grid(tmp_path):
    pa = _king(5.0, 1.0)
    mc, _ = _grid(pa, tmp_path)
    p64 = MultipolePotentialGPU(mc)
    p32 = MultipolePotentialGPU(mc, precision="float32")
    x = cp.asarray(_points(1e-2 * RS, 1e2 * RS, 5000, 2))
    # l = 0 stays in double in the mixed-precision kernel
    assert _vrel(cp.asnumpy(p32.force(x)), cp.asnumpy(p64.force(x))) < 1e-12
    assert float(cp.abs(p32.potential(x) / p64.potential(x) - 1).max()) < 1e-12
