"""
test_orbit.py
~~~~~~~~~~~~~
GPU orbit integration (``nbody_streams.orbit``) against ``agama.orbit``.

Three layers:

1. The potential tree the kernel walks reproduces ``PotentialGPU.potential()``
   and ``.force()`` for every node type (``_probe``).  This is what makes the
   orbit tests below tests of the integrator and not of the potential.
2. The steppers are ports of Agama's.  Over the first few steps the two codes
   take the same number of steps and end far closer together than the
   tolerance (not to rounding: Agama integrates in its internal units, so the
   step sizes differ in their last digits).  Over long orbits they drift
   apart at the level of the tolerance, so there the test is that the GPU
   orbit is as close to a converged reference as Agama's own orbit at the
   same ``accuracy``.
3. The interface: output grid, rotating frame, per-orbit times, failures.

float32 potentials are integrated at loose accuracy here: at tight accuracy
their rounding noise sets the error of the orbit (``orbit`` warns about this).
"""

import os
import warnings

import numpy as np
import pytest

agama = pytest.importorskip("agama")
cp = pytest.importorskip("cupy")
agama.setUnits(mass=1, length=1, velocity=1)

import nbody_streams as nbs                                           # noqa: E402
from nbody_streams import agama_helper as ah                          # noqa: E402
from nbody_streams.agama_helper import PotentialGPU, _orbit as O      # noqa: E402
from nbody_streams.agama_helper._potential import (                   # noqa: E402
    CompositePotentialGPU, EvolvingPotentialGPU)
from nbody_streams.agama_helper._spheroid import SpheroidPotentialGPU  # noqa: E402

_HERE = os.path.dirname(__file__)
_COEF_MULT = os.path.join(_HERE, "600.dark.none_8.coef_mul_DR")
_COEF_CYLSP = os.path.join(_HERE, "600.bar.none_8.coef_cylsp_DR")
skip_no_coefs = pytest.mark.skipif(
    not (os.path.exists(_COEF_MULT) and os.path.exists(_COEF_CYLSP)),
    reason="expansion coefficient files missing")

_NFW = dict(type="NFW", mass=1e12, scaleRadius=20.0)
_MN = dict(type="MiyamotoNagai", mass=5e10, scaleRadius=3.0, scaleHeight=0.3)
_T = np.linspace(-3.0, 0.5, 40)
_TRACK = np.column_stack([_T, 40 * np.cos(0.9 * _T), 40 * np.sin(0.9 * _T), -10 * _T])
_TRACK7 = np.column_stack([_TRACK, -36 * np.sin(0.9 * _T), 36 * np.cos(0.9 * _T),
                           np.full_like(_T, -10.0)])
_SCALE2 = np.column_stack([_T, 1 - 0.1 * _T])
_SCALE3 = np.column_stack([_T, 1 + 0.2 * _T / 3, 1 - 0.1 * _T])
_ACC = np.column_stack([_T, 3 * np.sin(_T), 2 * np.cos(2 * _T), 0.5 * _T])
_ROT = np.column_stack([_T, 0.7 * _T + 0.1 * _T**2])


def _ics(n, r=12.0, v=110.0, seed=1):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(size=(n, 3)) * r, rng.normal(size=(n, 3)) * v])


def _dx(a, b):
    return np.linalg.norm(np.asarray(a)[..., :3] - np.asarray(b)[..., :3], axis=-1)


def _agama(pot, ic, time, **kw):
    kw.setdefault("trajsize", 1)
    return agama.orbit(potential=pot, ic=ic, time=time, dtype=float,
                       separateTime=True, verbose=False, **kw)


def _host_pair():
    return PotentialGPU(**_NFW) + PotentialGPU(**_MN), agama.Potential(_NFW, _MN)


# ---------------------------------------------------------------------------
# 1. The kernel's potential tree == PotentialGPU
# ---------------------------------------------------------------------------

def _tree_cases():
    plum = dict(type="Plummer", mass=1e11, scaleRadius=4.0)
    c = {}
    for prec in ("float64", "float32"):
        for kw in (_NFW, _MN, plum,
                   dict(type="Hernquist", mass=1e11, scaleRadius=3.0),
                   dict(type="Isochrone", mass=1e11, scaleRadius=3.0),
                   dict(type="Dehnen", mass=1e10, scaleRadius=2.0, gamma=1.5),
                   dict(type="Dehnen", mass=1e10, scaleRadius=2.0, gamma=1),
                   dict(type="Logarithmic", v0=200.0, scaleRadius=1.0,
                        axisRatioY=0.8, axisRatioZ=0.6),
                   dict(type="DiskAnsatz", surfaceDensity=5e8, scaleRadius=3.0,
                        scaleHeight=0.4)):
            c[f"{kw['type']}{kw.get('gamma', '')}-{prec}"] = lambda kw=kw, p=prec: \
                PotentialGPU(precision=p, **kw)
        c[f"Spheroid-{prec}"] = lambda p=prec: SpheroidPotentialGPU(
            mass=1e12, scaleRadius=15.0, gamma=1, beta=3.5, axisRatioY=0.8,
            axisRatioZ=0.6, outerCutoffRadius=200.0, precision=p)
        c[f"Spheroid-evolving-shape-{prec}"] = lambda p=prec: SpheroidPotentialGPU(
            mass=np.column_stack([_T, 1e12 * (1 + 0.1 * _T)]), scaleRadius=15.0,
            alpha=1.3, beta=3.5, gamma=0.7,
            axisRatioY=np.column_stack([_T, 0.8 + 0.03 * _T]),
            axisRatioZ=np.column_stack([_T, 0.6 - 0.02 * _T]), precision=p)
    c["UniformAcceleration"] = lambda: PotentialGPU(type="UniformAcceleration",
                                                     ax=1.0, ay=-2.0, az=0.5)
    c["UniformAcceleration-table"] = lambda: PotentialGPU(type="UniformAcceleration", file=_ACC)
    c["center"] = lambda: PotentialGPU(center=[3.0, -2.0, 1.0], **plum)
    c["center-track"] = lambda: PotentialGPU(center=_TRACK, **plum)
    c["center-track-velocities"] = lambda: PotentialGPU(center=_TRACK7, **plum)
    c["scale"] = lambda: PotentialGPU(scale=1.7, ampl=0.6, **plum)
    c["scale-table"] = lambda: PotentialGPU(scale=_SCALE2, **plum)
    c["ampl-scale-table"] = lambda: PotentialGPU(scale=_SCALE3, **plum)
    c["orientation"] = lambda: PotentialGPU(orientation=[0.3, 1.1, -0.7], **_MN)
    c["rotation"] = lambda: PotentialGPU(rotation=0.8, **_MN)
    c["rotation-table"] = lambda: PotentialGPU(rotation=_ROT, **_MN)
    c["all-modifiers"] = lambda: PotentialGPU(
        center=_TRACK, scale=_SCALE3, orientation=[0.3, 1.1, -0.7], rotation=_ROT, **_MN)
    c["nested"] = lambda: PotentialGPU(
        PotentialGPU(**_NFW) + PotentialGPU(
            PotentialGPU(**_MN) + PotentialGPU(center=[1.0, 0.0, 0.0], **plum),
            orientation=[0.3, 1.1, -0.7], scale=_SCALE3),
        center=_TRACK) + PotentialGPU(type="UniformAcceleration", file=_ACC)
    c["shared-time-tables"] = lambda: _shared_tables(plum)
    return c


# Unevenly spaced table times; _TV covers less than _TU, so some of the test
# times are inside one table and beyond the end of the other.
_TU = np.sort(np.concatenate([[-3.0, 0.5], np.random.default_rng(5).uniform(-3.0, 0.5, 30)]))
_TV = 0.6 * _TU[::2]


def _track(t, k):
    return np.column_stack([t, 30 * np.cos(0.9 * t + k), 30 * np.sin(0.9 * t + k), -8 * t + k])


def _shared_tables(plum):
    """Components whose tables are on the same times (the kernel searches
    those once per evaluation) mixed with ones on other times."""
    return (PotentialGPU(center=_track(_TU, 0),
                         scale=np.column_stack([_TU, 1 + 0.1 * _TU, 1 - 0.1 * _TU]), **plum)
            + PotentialGPU(center=_track(_TV, 1), scale=np.column_stack([_TV, 1 - 0.1 * _TV]), **plum)
            + PotentialGPU(center=_track(_TU, 2), **_NFW)
            + PotentialGPU(center=_track(_TV, 3), scale=np.column_stack([_TU, 1 + 0.05 * _TU]), **plum))


_TREE = _tree_cases()


@pytest.mark.parametrize("name", list(_TREE))
def test_tree_matches_potential(name):
    pot = _TREE[name]()
    rng = np.random.default_rng(3)
    x = cp.asarray(rng.normal(size=(600, 3)) * 20.0)
    # the two paths run the same expressions; in float32 they are compiled
    # with different division/sqrt rounding
    tol = 1e-5 if name.endswith("float32") else 1e-12
    for t in (-2.31, 0.0, 0.2, 1.7, -4.0):          # inside and outside the tables
        phi, f = O._probe(pot, x, t)
        phi0, f0 = pot.potential(x, t=t), pot.force(x, t=t)
        assert float(cp.abs(f - f0).max() / cp.abs(f0).max()) < tol, t
        assert float(cp.abs(phi - phi0).max() / cp.abs(phi0).max()) < tol, t
        _, f1 = O._probe(pot, x, t, want_phi=False)
        assert float(cp.abs(f1 - f).max()) == 0.0


def test_tables_on_the_same_times_share_their_knots():
    tab = O._Tables(_TREE["shared-time-tables"]())
    assert len(tab.S) == 7                  # 4 centres, 3 scales
    assert len(tab.knots) == 2              # on 2 sets of times
    assert len({s[0] for s in tab.S}) == 2 and len({s[3] for s in tab.S}) == 7


@skip_no_coefs
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_tree_expansions(prec):
    pot = PotentialGPU(file=_COEF_MULT, precision=prec) \
        + PotentialGPU(file=_COEF_CYLSP, precision=prec)
    rng = np.random.default_rng(4)
    x = cp.asarray(rng.normal(size=(2000, 3)) * 15.0)
    phi, f = O._probe(pot, x, 0.0)
    assert float(cp.abs(f - pot.force(x)).max() / cp.abs(pot.force(x)).max()) < 1e-12
    assert float(cp.abs(phi - pot.potential(x)).max() / cp.abs(pot.potential(x)).max()) < 1e-12
    # inside the first and beyond the last radial node of the Multipole, where
    # every harmonic is a power law
    mult = PotentialGPU(file=_COEF_MULT, precision=prec)
    r = np.asarray(ah.read_coefs(_COEF_MULT).R_grid)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    for lo, hi in ((1e-3 * r[0], r[0]), (r[-1], 30 * r[-1])):
        x = cp.asarray(u * np.exp(rng.uniform(np.log(lo), np.log(hi), 500))[:, None])
        phi, f = O._probe(mult, x, 0.0)
        f0, phi0 = mult.force(x), mult.potential(x)
        assert float((cp.linalg.norm(f - f0, axis=1) / cp.linalg.norm(f0, axis=1)).max()) < 1e-12
        assert float(cp.abs(phi / phi0 - 1).max()) < 1e-12


def _evolving(interp):
    """Four different analytic 'snapshots' (so the test needs no files)."""
    times = np.array([0.0, 0.4, 0.9, 1.5])
    pots = [PotentialGPU(type="NFW", mass=1e12 * (1 + 0.2 * k), scaleRadius=20.0 - k)
            + PotentialGPU(type="MiyamotoNagai", mass=5e10, scaleRadius=3.0 + 0.3 * k,
                           scaleHeight=0.3)
            for k in range(len(times))]
    return EvolvingPotentialGPU(pots, times, interpolate=interp), times


@pytest.mark.parametrize("interp", [True, False])
def test_tree_evolving(interp):
    pot, times = _evolving(interp)
    pot = pot + PotentialGPU(center=_TRACK, type="Plummer", mass=1e11, scaleRadius=4.0)
    rng = np.random.default_rng(5)
    x = cp.asarray(rng.normal(size=(300, 3)) * 20.0)
    ts = [-1.0, 0.0, 0.1, 0.4, 0.65, 0.9, 1.2, 1.5, 3.0,
          np.nextafter(0.4, 0.0), np.nextafter(0.4, 1.0)]
    for t in ts:
        phi, f = O._probe(pot, x, t)
        f0 = pot.force(x, t=t)
        assert float(cp.abs(f - f0).max() / cp.abs(f0).max()) < 1e-12, t
        phi0 = pot.potential(x, t=t)
        assert float(cp.abs(phi - phi0).max() / cp.abs(phi0).max()) < 1e-12, t
    # per-point times in one launch
    tt = rng.uniform(-0.5, 2.0, 300)
    _, f = O._probe(pot, x, tt)
    f0 = cp.stack([pot.force(x[i], t=float(tt[i])) for i in range(0, 300, 13)])
    assert float(cp.abs(f[::13] - f0).max() / cp.abs(f0).max()) < 1e-12
    tab = O._Tables(pot)
    expect = times if interp else 0.5 * (times[1:] + times[:-1])
    assert np.allclose(cp.asnumpy(tab.d_breaks)[:tab.n_breaks], expect)


def test_unsupported_potential():
    class Other(ah._potential._GPUPotBase):
        pass
    with pytest.raises(TypeError, match="cannot be evaluated"):
        nbs.orbit(PotentialGPU(**_NFW) + Other(), _ics(2), 1.0)
    with pytest.raises(TypeError, match="PotentialGPU"):
        nbs.orbit(agama.Potential(**_NFW), _ics(2), 1.0)
    deep = PotentialGPU(**_NFW)
    for _ in range(O._MAXDEPTH + 1):
        deep = CompositePotentialGPU([deep])
    with pytest.raises(ValueError, match="levels deep"):
        nbs.orbit(deep, _ics(2), 1.0)


# ---------------------------------------------------------------------------
# 2. The steppers against Agama's
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
def test_first_steps_match_agama(method):
    """Same tableau, error norm, controller and initial step: over the first
    steps the two codes take the same number of steps and end within 1e-12 kpc
    of each other (at accuracy = 1e-8)."""
    pg, pa = _host_pair()
    ic = _ics(200)
    _, xg, info = O._orbit_impl(pg, ic, 0.02, method=method)
    ta, xa = _agama(pa, ic, 0.02, method=method, trajsize=0)
    nsteps = np.array([len(t) - 1 for t in ta])
    xa = np.array([x[-1] for x in xa])
    assert np.mean(info["nsteps"] == nsteps) > 0.95
    assert np.median(_dx(xg[:, 0], xa)) < 1e-12
    assert _dx(xg[:, 0], xa).max() < 1e-7


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
@pytest.mark.parametrize("time", [3.0, -3.0])
def test_long_orbits_as_accurate_as_agama(method, time):
    pg, pa = _host_pair()
    ic = _ics(300)
    ref = _agama(pa, ic, time, accuracy=1e-13)[1][:, 0]
    xa = _agama(pa, ic, time, method=method)[1][:, 0]
    tg, xg = nbs.orbit(pg, ic, time, method=method)
    assert np.all(tg[:, 0] == time)
    eg, ea = _dx(xg[:, 0], ref), _dx(xa, ref)
    assert np.median(eg) < 2 * np.median(ea) + 1e-10
    assert np.percentile(eg, 95) < 3 * np.percentile(ea, 95) + 1e-10
    # and a tighter accuracy converges on the same orbit
    xt = nbs.orbit(pg, ic, time, method=method, accuracy=1e-12)[1][:, 0]
    assert np.median(_dx(xt, ref)) < 1e-8


def test_dprkn8_is_default_and_cheaper():
    pg, _ = _host_pair()
    ic = _ics(200)
    _, xd, i_def = O._orbit_impl(pg, ic, 2.0)
    _, xr, i_rkn = O._orbit_impl(pg, ic, 2.0, method="DPRKN8")
    _, _, i_dop = O._orbit_impl(pg, ic, 2.0, method="dop853")
    assert np.array_equal(xd, xr) and np.array_equal(i_def["nevals"], i_rkn["nevals"])
    assert i_rkn["nevals"].sum() < i_dop["nevals"].sum()


def test_per_orbit_times_and_moving_potential():
    """Each orbit with its own start and duration, in a potential with a
    moving, growing satellite and a time-dependent uniform acceleration."""
    plum = dict(type="Plummer", mass=1e11, scaleRadius=4.0)
    acc = dict(type="UniformAcceleration", file=_ACC)
    pg = PotentialGPU(**_NFW) + PotentialGPU(center=_TRACK, scale=_SCALE3, **plum) \
        + PotentialGPU(**acc)
    pa = agama.Potential(agama.Potential(**_NFW),
                         agama.Potential(center=_TRACK, scale=_SCALE3, **plum),
                         agama.Potential(**acc))
    n = 300
    ic = _ics(n, 25.0)
    rng = np.random.default_rng(7)
    t0 = rng.uniform(-2.9, -1.0, n)
    time = np.where(rng.random(n) < 0.3, -1.0, 1.0) * rng.uniform(0.2, 1.5, n)
    ref = _agama(pa, ic, time, timestart=t0, accuracy=1e-13)[1][:, 0]
    xa = _agama(pa, ic, time, timestart=t0, method="dprkn8")[1][:, 0]
    tg, xg = nbs.orbit(pg, ic, time, timestart=t0)
    assert np.allclose(tg[:, 0], t0 + time, rtol=0, atol=1e-14)
    assert np.median(_dx(xg[:, 0], ref)) < 2 * np.median(_dx(xa, ref)) + 1e-10
    xt = nbs.orbit(pg, ic, time, timestart=t0, accuracy=1e-12)[1][:, 0]
    assert np.median(_dx(xt, ref)) < 1e-8


@skip_no_coefs
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_expansion_orbits(prec):
    """Multipole + CylSpline.  The GPU and Agama evaluators differ by ~1e-6 in
    the force, so each code is compared with its own converged orbit."""
    pg = PotentialGPU(file=_COEF_MULT, precision=prec) \
        + PotentialGPU(file=_COEF_CYLSP, precision=prec)
    p64 = PotentialGPU(file=_COEF_MULT) + PotentialGPU(file=_COEF_CYLSP)
    pa = agama.Potential(agama.Potential(file=_COEF_MULT), agama.Potential(file=_COEF_CYLSP))
    ic = _ics(200)
    refa = _agama(pa, ic, 1.0, accuracy=1e-12)[1][:, 0]
    refg = nbs.orbit(p64, ic, 1.0, accuracy=1e-12)[1][:, 0]
    xa = _agama(pa, ic, 1.0, method="dprkn8")[1][:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")              # 1e-8 is fine in float32 here
        xg = nbs.orbit(pg, ic, 1.0)[1][:, 0]
    assert np.median(_dx(xg, refg)) < 2 * np.median(_dx(xa, refa)) + 1e-9
    assert np.median(_dx(refg, refa)) < 1e-3        # the force-model difference


def _evolving_files(tmp_path):
    times = np.array([0.0, 0.4, 0.9, 1.5, 2.0])
    paths = []
    for k in range(len(times)):
        d = agama.Density(type="Spheroid", mass=1e12 * (1 + 0.15 * k), scaleRadius=20,
                          gamma=1, beta=3.2, axisRatioY=0.9 - 0.03 * k,
                          axisRatioZ=0.7 + 0.04 * k, outerCutoffRadius=400)
        p = str(tmp_path / f"s{k}.coef_mul")
        agama.Potential(type="Multipole", density=d, lmax=4, gridSizeR=30).export(p)
        paths.append(p)
    return paths, times


@pytest.mark.parametrize("time,t0", [(2.4, -0.2), (-2.4, 2.2)])
def test_evolving_orbits_and_snapshot_stepping(tmp_path, time, t0):
    """Linear interpolation between snapshots.  Ending steps on the snapshot
    times does not change the orbit beyond the integration error, and makes
    it both cheaper and closer to the converged orbit."""
    paths, times = _evolving_files(tmp_path)
    pg = ah.load_agama_evolving_potential(paths, times=times, gpu=True)
    pa = ah.load_agama_evolving_potential(paths, times=times)
    ic = _ics(300)
    refg = nbs.orbit(pg, ic, time, t0, accuracy=1e-12)[1][:, 0]
    refa = _agama(pa, ic, time, timestart=t0, accuracy=1e-12)[1][:, 0]
    xa = _agama(pa, ic, time, timestart=t0, method="dprkn8")[1][:, 0]
    _, xg, with_brk = O._orbit_impl(pg, ic, time, t0)
    _, xn, without = O._orbit_impl(pg, ic, time, t0, _breaks=False)
    assert with_brk["n_breaks"] == len(times)
    e_with, e_without = np.median(_dx(xg[:, 0], refg)), np.median(_dx(xn[:, 0], refg))
    e_agama = np.median(_dx(xa, refa))
    assert e_without < 3 * e_agama          # same algorithm as Agama: same error
    assert e_with < 0.2 * e_without         # steps that respect the kinks: far smaller
    assert with_brk["nevals"].sum() < without["nevals"].sum()
    assert np.median(_dx(xg[:, 0], xn[:, 0])) < 3 * e_without
    assert np.median(_dx(refg, refa)) < 1e-3


def test_evolving_nearest_snapshot(tmp_path):
    paths, times = _evolving_files(tmp_path)
    pg = ah.load_agama_evolving_potential(paths, times=times, gpu=True, interp_linear=False)
    pa = ah.load_agama_evolving_potential(paths, times=times, interp_linear=False)
    ic = _ics(200)
    refa = _agama(pa, ic, 2.4, timestart=-0.2, accuracy=1e-12)[1][:, 0]
    xa = _agama(pa, ic, 2.4, timestart=-0.2, method="dprkn8")[1][:, 0]
    refg = nbs.orbit(pg, ic, 2.4, -0.2, accuracy=1e-12)[1][:, 0]
    xg = nbs.orbit(pg, ic, 2.4, -0.2)[1][:, 0]
    assert np.median(_dx(xg, refg)) < 3 * np.median(_dx(xa, refa))
    assert np.median(_dx(refg, refa)) < 1e-3


def _analytic_snapshots(n=5):
    return [PotentialGPU(type="NFW", mass=1e12 * (1 + 0.15 * k), scaleRadius=20.0 - k)
            + PotentialGPU(type="MiyamotoNagai", mass=5e10 * (1 + 0.1 * k),
                           scaleRadius=3.0 + 0.3 * k, scaleHeight=0.3) for k in range(n)]


def _piecewise(snaps, mids, ic, t0, T):
    """The orbit in a potential that jumps from one static snapshot to the
    next at the times mids: static stretches integrated one after another."""
    edges = np.concatenate([[-np.inf], mids, [np.inf]])
    y, t, tend = ic.copy(), t0, t0 + T
    while t != tend:
        if T > 0:
            k = np.searchsorted(mids, t, side="right")
            nxt = min(tend, edges[k + 1])
        else:
            k = np.searchsorted(mids, t, side="left")
            nxt = max(tend, edges[k])
        y = nbs.orbit(snaps[k], y, nxt - t, t, accuracy=1e-12)[1][:, 0]
        t = nxt
    return y


_TIMES5 = np.array([0.0, 0.4, 0.9, 1.5, 2.0])
_MIDS5 = 0.5 * (_TIMES5[1:] + _TIMES5[:-1])


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
@pytest.mark.parametrize("t0,T", [(-0.2, 2.4), (2.2, -2.4),          # across all jumps
                                  (_MIDS5[1], 1.3), (_MIDS5[2], -1.1),  # starting on a jump
                                  (0.1, _MIDS5[2] - 0.1)])             # ending on one
def test_nearest_snapshot_orbit_converges(method, t0, T):
    """interp_linear=False: the force jumps half-way between snapshots.  The
    orbit is the piecewise one, to the accuracy asked for, in both directions
    of time and when it starts or ends on a jump."""
    snaps = _analytic_snapshots()
    pn = EvolvingPotentialGPU(snaps, _TIMES5, interpolate=False)
    assert O._Tables(pn).jumps
    ic = _ics(200, seed=2)
    ref = _piecewise(snaps, _MIDS5, ic, t0, T)
    loose = 30 if method == "dop853" else 1
    for acc, tol in ((1e-8, 1e-5), (1e-10, 5e-8), (1e-12, 2e-10)):
        _, x, info = O._orbit_impl(pn, ic, T, t0, accuracy=acc, method=method)
        assert np.all(info["status"] == 0)
        assert np.median(_dx(x[:, 0], ref)) < tol * loose, acc
    # stepping across the jumps instead costs more and is no closer (dprkn8,
    # which accepts a step after 12 trials whatever its error, is far off)
    _, xn, across = O._orbit_impl(pn, ic, T, t0, accuracy=1e-12, method=method, _breaks=False)
    assert info["nevals"].sum() < across["nevals"].sum()
    e, e_across = np.median(_dx(x[:, 0], ref)), np.median(_dx(xn[:, 0], ref))
    assert e < (0.1 if method == "dprkn8" else 1.0) * e_across


@pytest.mark.parametrize("interp", [True, False])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_orbit_starting_on_a_break(interp, sign):
    snaps = _analytic_snapshots()
    pot = EvolvingPotentialGPU(snaps, _TIMES5, interpolate=interp)
    start = _TIMES5[2] if interp else _MIDS5[2]
    ic = _ics(100, seed=4)
    _, ref, _ = O._orbit_impl(pot, ic, sign * 0.7, start, accuracy=1e-13)
    _, x, info = O._orbit_impl(pot, ic, sign * 0.7, start)
    assert np.all(info["status"] == 0) and np.all(info["nsteps"] > 0)
    assert np.median(_dx(x[:, 0], ref[:, 0])) < 1e-6
    # ... and one that ends exactly on a break
    _, x, info = O._orbit_impl(pot, ic, sign * 0.3, start - sign * 0.3)
    assert np.all(info["status"] == 0)


def test_several_evolving_nodes_with_different_times():
    """A linearly interpolated node and a nearest-snapshot node on other
    times: the breaks are the union of the kinks and the jumps."""
    snaps = _analytic_snapshots()
    ta = _TIMES5
    tb = np.array([-0.5, 0.25, 0.8, 1.7])
    sat = [PotentialGPU(type="Plummer", mass=3e10 * (1 + 0.5 * k), scaleRadius=2.0 + 0.2 * k,
                        center=[30.0, 5.0, -8.0]) for k in range(len(tb))]
    pot = EvolvingPotentialGPU(snaps, ta, interpolate=True) \
        + EvolvingPotentialGPU(sat, tb, interpolate=False)
    tab = O._Tables(pot)
    expect = np.union1d(ta, 0.5 * (tb[1:] + tb[:-1]))
    assert tab.jumps and tab.n_breaks == len(expect)
    assert np.allclose(cp.asnumpy(tab.d_breaks)[:tab.n_breaks], expect)
    ic = _ics(200, seed=6)
    for t0, T in ((-0.7, 3.0), (2.3, -3.0)):
        _, ref, _ = O._orbit_impl(pot, ic, T, t0, accuracy=1e-13)
        errs = []
        for acc in (1e-8, 1e-10):
            _, x, info = O._orbit_impl(pot, ic, T, t0, accuracy=acc)
            assert np.all(info["status"] == 0)
            errs.append(np.median(_dx(x[:, 0], ref[:, 0])))
        assert errs[0] < 1e-5 and errs[1] < 5e-8 and errs[1] < 0.1 * errs[0]


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
def test_rotating_frame_with_breaks(tmp_path, method):
    """Omega together with an Evolving potential, against Agama."""
    paths, times = _evolving_files(tmp_path)
    pg = ah.load_agama_evolving_potential(paths, times=times, gpu=True)
    pa = ah.load_agama_evolving_potential(paths, times=times)
    ic = _ics(150)
    Om = 31.0
    ref = _agama(pa, ic, 2.4, timestart=-0.2, Omega=Om, accuracy=1e-12)[1][:, 0]
    xa = _agama(pa, ic, 2.4, timestart=-0.2, Omega=Om, method=method)[1][:, 0]
    _, xg, info = O._orbit_impl(pg, ic, 2.4, -0.2, Omega=Om, method=method)
    refg = nbs.orbit(pg, ic, 2.4, -0.2, Omega=Om, accuracy=1e-12)[1][:, 0]
    assert info["n_breaks"] == len(times) and np.all(info["status"] == 0)
    assert np.median(_dx(refg, ref)) < 1e-3                 # the two force models
    assert np.median(_dx(xg[:, 0], refg)) < np.median(_dx(xa, ref))


# ---------------------------------------------------------------------------
# 3. Interface
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
@pytest.mark.parametrize("time", [2.0, -2.0])
def test_trajsize_grid_and_dense_output(method, time):
    pg, pa = _host_pair()
    ic = _ics(100)
    S = 37
    tg, xg = nbs.orbit(pg, ic, time, timestart=0.3, trajsize=S, accuracy=1e-11, method=method)
    ta, xa = _agama(pa, ic, time, timestart=0.3, trajsize=S, accuracy=1e-11, method=method)
    assert tg.shape == (100, S) and xg.shape == (100, S, 6) and xg.dtype == np.float64
    assert np.abs(tg - ta).max() < 1e-13
    assert np.array_equal(xg[:, 0], ic)                    # first point: the IC
    assert np.all(np.isfinite(xg))
    assert np.median(_dx(xg, xa)) < 1e-8 and _dx(xg, xa).max() < 1e-4
    assert np.abs(xg[..., 3:] - xa[..., 3:]).max() < 1e-2
    # the last point is the end of the orbit
    end = nbs.orbit(pg, ic, time, timestart=0.3, accuracy=1e-11, method=method)[1][:, 0]
    assert _dx(xg[:, -1], end).max() < 1e-9


def test_dense_output_at_default_accuracy():
    """Interpolated points are as good as the step ends."""
    pg, _ = _host_pair()
    ic = _ics(100)
    ref = nbs.orbit(pg, ic, 2.0, trajsize=50, accuracy=1e-12)[1]
    x = nbs.orbit(pg, ic, 2.0, trajsize=50)[1]
    e = _dx(x, ref)
    assert np.median(e[:, 1:-1]) < 5 * np.median(e[:, -1]) + 1e-9


# -- output at common absolute times ----------------------------------------

def _agama_sampled(pot, ic, time, timestart, ts, **kw):
    """agama.orbit's interpolators evaluated at the common times *ts*."""
    res = agama.orbit(potential=pot, ic=ic, time=time, timestart=timestart, dtype=object,
                      verbose=False, **kw)
    return np.stack([o(ts) for o in res])


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
@pytest.mark.parametrize("sign", [+1, -1])
def test_output_times_match_agama_interpolators(method, sign):
    """Orbits that start at different times, sampled at common times: filled
    inside each orbit's own span, NaN outside, as Agama's interpolators."""
    pg, pa = _host_pair()
    rng = np.random.default_rng(3)
    n = 300
    ic = _ics(n)
    t_release = rng.uniform(0.0, 1.9, n)
    if sign > 0:
        t0, T = t_release, 2.0 - t_release          # released at t_release, all end at 2
    else:
        t0, T = np.full(n, 2.0), t_release - 2.0    # all start at 2, back to t_release
    # no sample exactly on an end of a span: there the two codes may differ
    # by rounding in which side they put it
    ts = np.linspace(0.013, 1.987, 29)
    tg, xg = nbs.orbit(pg, ic, T, t0, accuracy=1e-11, method=method, output_times=ts)
    xa = _agama_sampled(pa, ic, T, t0, ts, accuracy=1e-11)
    assert tg.shape == (29,) and np.array_equal(tg, ts)
    assert xg.shape == (n, 29, 6) and xg.dtype == np.float64
    inside = ts[None, :] >= t_release[:, None]
    assert np.array_equal(np.isfinite(xg).all(axis=2), inside)
    assert np.array_equal(np.isfinite(xa).all(axis=2), inside)
    # Agama's interpolators are less accurate than its step ends; the tight
    # check of the samples is test_output_times_equal_the_trajsize_grid
    d = _dx(xg, xa)[inside]
    assert np.median(d) < 1e-6 and d.max() < 1e-4


@pytest.mark.parametrize("interp", [True, False])
def test_output_times_equal_the_trajsize_grid(interp):
    """On the grid that trajsize would use, the samples are the same numbers,
    also when steps end on the snapshot times of an Evolving potential."""
    pot, _ = _evolving(interp)
    ic = _ics(60)
    for time, t0 in ((1.7, -0.1), (-1.7, 1.6)):
        tr, xr = nbs.orbit(pot, ic, time, t0, trajsize=41)
        grid = tr[0] if time > 0 else tr[0][::-1]
        ts, xs = nbs.orbit(pot, ic, time, t0, output_times=grid)
        if time < 0:
            xs = xs[:, ::-1]
        # the regular grid is t0 + k * interval and the shared one is given:
        # the sample times agree to rounding, hence the samples do too
        assert np.abs(xs - xr).max() < 1e-9
        assert np.array_equal(xs[:, 0], ic)


def test_output_times_shapes_and_edges():
    pg, _ = _host_pair()
    ic = _ics(6)
    ts = np.array([0.5, 1.0, 1.5, 4.0])
    # one orbit: (S,) and (S, 6); the times after its end are NaN
    t, x = nbs.orbit(pg, ic[0], 2.0, output_times=ts)
    assert t.shape == (4,) and x.shape == (4, 6)
    assert np.all(np.isfinite(x[:3])) and np.all(np.isnan(x[3]))
    # samples on both ends of the span are filled: start = the IC, end = the
    # final state that trajsize=1 returns
    t, x = nbs.orbit(pg, ic, 1.0, 0.5, output_times=ts)
    end = nbs.orbit(pg, ic, 1.0, 0.5)[1][:, 0]
    assert np.array_equal(x[:, 0], ic) and np.abs(x[:, 2] - end).max() < 1e-9
    assert np.all(np.isnan(x[:, 3]))
    # CuPy in, CuPy out; float32 output
    t, x = nbs.orbit(pg, cp.asarray(ic), 2.0, output_times=cp.asarray(ts), dtype=np.float32)
    assert isinstance(t, cp.ndarray) and isinstance(x, cp.ndarray)
    assert x.dtype == np.float32 and x.shape == (6, 4, 6)
    # one output time
    t, x = nbs.orbit(pg, ic, 2.0, output_times=[1.0])
    assert t.shape == (1,) and x.shape == (6, 1, 6) and np.all(np.isfinite(x))
    # zero duration: only a sample at the start time exists
    t, x = nbs.orbit(pg, ic, np.array([0.0, 1.0] * 3), 1.0, output_times=ts)
    assert np.array_equal(x[0, 1], ic[0]) and np.all(np.isnan(x[0, [0, 2, 3]]))
    assert np.all(np.isnan(x[1, 0])) and np.all(np.isfinite(x[1, 1:3]))
    # no orbits
    t, x = nbs.orbit(pg, np.empty((0, 6)), 1.0, output_times=ts)
    assert t.shape == (4,) and x.shape == (0, 4, 6)
    # the order of the orbits does not matter (they are queued longest first)
    rng = np.random.default_rng(2)
    big = _ics(3000)
    t0 = rng.uniform(0.0, 1.0, 3000)
    a = O._orbit_impl(pg, big, 1.5 - t0, t0, output_times=ts, _threads=256)[1]
    b = O._orbit_impl(pg, big, 1.5 - t0, t0, output_times=ts, _threads=256, _sort=False)[1]
    assert np.array_equal(a, b, equal_nan=True)


def test_output_times_in_a_rotating_frame():
    kw = dict(type="Logarithmic", v0=200.0, scaleRadius=1.0, axisRatioY=0.8, axisRatioZ=0.6)
    pg, pa = PotentialGPU(**kw), agama.Potential(**kw)
    ic = _ics(40, r=5.0)
    t0 = np.linspace(0.0, 0.8, 40)
    ts = np.linspace(0.011, 0.989, 12)
    xg = nbs.orbit(pg, ic, 1.0 - t0, t0, accuracy=1e-11, Omega=35.0, output_times=ts)[1]
    xa = _agama_sampled(pa, ic, 1.0 - t0, t0, ts, accuracy=1e-11, Omega=35.0)
    inside = ts[None, :] >= t0[:, None]
    assert np.array_equal(np.isfinite(xg).all(axis=2), inside)
    assert _dx(xg, xa)[inside].max() < 1e-5


def test_output_times_bad_arguments():
    pg, _ = _host_pair()
    ic = _ics(4)
    with pytest.raises(ValueError, match="not both"):
        nbs.orbit(pg, ic, 1.0, trajsize=5, output_times=[0.5, 1.0])
    for bad in ([], [[0.1, 0.2]], [0.2, 0.1], [0.1, 0.1], [0.1, np.nan], [0.1, np.inf]):
        with pytest.raises(ValueError, match="output_times"):
            nbs.orbit(pg, ic, 1.0, output_times=bad)
    with pytest.raises(TypeError, match="real"):
        nbs.orbit(pg, ic, 1.0, output_times=np.array([0.1, 0.2], dtype=complex))


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
def test_rotating_frame(method):
    kw = dict(type="Logarithmic", v0=200.0, scaleRadius=1.0, axisRatioY=0.8, axisRatioZ=0.6)
    pg, pa = PotentialGPU(**kw), agama.Potential(**kw)
    ic, Om, t0, T = _ics(150), 25.0, 0.3, 2.0
    tg, xg = nbs.orbit(pg, ic, T, t0, trajsize=20, Omega=Om, accuracy=1e-11, method=method)
    ta, xa = _agama(pa, ic, T, timestart=t0, trajsize=20, Omega=Om, accuracy=1e-11, method=method)
    assert np.abs(tg - ta).max() < 1e-13
    assert np.median(_dx(xg, xa)) < 1e-8 and _dx(xg, xa).max() < 1e-3
    assert np.median(np.abs(xg[..., 3:] - xa[..., 3:])) < 1e-6

    # the same orbits in the inertial frame, with the potential doing the rotating
    def turn(y, ang):
        c, s = np.cos(ang), np.sin(ang)
        z = y.copy()
        z[:, 0], z[:, 1] = y[:, 0] * c - y[:, 1] * s, y[:, 1] * c + y[:, 0] * s
        z[:, 3], z[:, 4] = y[:, 3] * c - y[:, 4] * s, y[:, 4] * c + y[:, 3] * s
        return z
    rot = np.array([[-1.0, -Om, Om], [4.0, 4.0 * Om, Om]])
    xi = nbs.orbit(PotentialGPU(rotation=rot, **kw), turn(ic, Om * t0), T, t0,
                   accuracy=1e-11, method=method)[1][:, 0]
    assert np.median(_dx(turn(xi, -Om * (t0 + T)), xg[:, -1])) < 1e-8


def test_shapes_types_and_devices():
    pg, _ = _host_pair()
    ic = _ics(5)
    t, x = nbs.orbit(pg, ic[0], 1.0)
    assert t.shape == (1,) and x.shape == (1, 6) and isinstance(x, np.ndarray)
    t, x = nbs.orbit(pg, ic[0], 1.0, trajsize=7)
    assert t.shape == (7,) and x.shape == (7, 6)
    t, x = nbs.orbit(pg, cp.asarray(ic), 1.0, trajsize=3, dtype=np.float32)
    assert isinstance(t, cp.ndarray) and isinstance(x, cp.ndarray)
    assert x.dtype == np.float32 and t.dtype == np.float64 and x.shape == (5, 3, 6)
    x64 = nbs.orbit(pg, ic, 1.0, trajsize=3)[1]
    assert np.allclose(cp.asnumpy(x), x64, rtol=3e-7, atol=1e-5)
    t, x = nbs.orbit(pg, np.empty((0, 6)), 1.0, trajsize=4)
    assert t.shape == (0, 4) and x.shape == (0, 4, 6)
    # zero duration: the orbit is its initial condition
    t, x = nbs.orbit(pg, ic, np.array([0.0, 1.0, 0.0, 1.0, 0.0]), 0.5, trajsize=3)
    assert np.array_equal(x[0], np.repeat(ic[:1], 3, axis=0)) and np.all(t[0] == 0.5)
    assert ah.orbit is nbs.orbit


def test_order_of_orbits_does_not_matter():
    """Orbits are queued longest first and picked up by whichever thread is
    free; the result must not depend on either."""
    pg, _ = _host_pair()
    rng = np.random.default_rng(11)
    n = 3000
    ic = _ics(n)
    time = rng.uniform(0.05, 1.0, n)
    a = O._orbit_impl(pg, ic, time, trajsize=3, _threads=256)
    b = O._orbit_impl(pg, ic, time, trajsize=3, _threads=256, _sort=False)
    c = O._orbit_impl(pg, ic, time, trajsize=3)
    for other in (b, c):
        assert np.array_equal(a[0], other[0]) and np.array_equal(a[1], other[1])
        assert np.array_equal(a[2]["nevals"], other[2]["nevals"])
    perm = rng.permutation(n)
    d = O._orbit_impl(pg, ic[perm], time[perm], trajsize=3, _threads=256)
    assert np.array_equal(a[1][perm], d[1])


def test_unfinished_orbits_are_reported():
    pg, _ = _host_pair()
    ic = _ics(50)
    with pytest.warns(RuntimeWarning, match="did not reach their end time"):
        t, x, info = O._orbit_impl(pg, ic, 5.0, maxNumSteps=10)
    assert np.all(info["status"] == 1) and np.all(info["nsteps"] == 10)
    assert np.all((t[:, 0] > 0) & (t[:, 0] < 5.0)) and np.all(np.isfinite(x))
    with pytest.warns(RuntimeWarning, match="NaN"):
        t, x = nbs.orbit(pg, ic, 5.0, trajsize=40, maxNumSteps=10)
    assert np.all(np.isfinite(x[:, 0])) and np.all(np.isnan(x[:, -1]))
    assert np.array_equal(np.isnan(t), np.isnan(x[..., 0]))
    # an orbit that cannot be integrated does not hang, or spoil the others
    bad = ic.copy()
    bad[3] = np.nan
    with pytest.warns(RuntimeWarning, match="1 of 50"):
        t, x, info = O._orbit_impl(pg, bad, 1.0)
    assert info["status"][3] == 2 and np.all(np.delete(info["status"], 3) == 0)
    assert np.array_equal(np.delete(x, 3, axis=0),
                          nbs.orbit(pg, np.delete(ic, 3, axis=0), 1.0)[1])
    # sampled output of an orbit that fails on its first step: the first
    # sample is still the initial condition
    bad = ic.copy()
    bad[3, 4] = np.inf
    with pytest.warns(RuntimeWarning, match="1 of 50"):
        t, x, info = O._orbit_impl(pg, bad, 1.0, trajsize=5)
    assert info["status"][3] == 2
    assert np.array_equal(x[3, 0], bad[3]) and t[3, 0] == 0.0
    assert np.all(np.isnan(x[3, 1:])) and np.all(np.isnan(t[3, 1:]))


def test_failures_are_reported_for_the_right_orbits_when_sorted():
    """With more orbits than threads the batch is integrated longest first;
    the diagnostics come back in the order of the input."""
    pg, _ = _host_pair()
    ic = _ics(64, seed=8)
    T = np.full(64, 0.3)
    T[[5, 41]] = 40.0                       # the only ones that need > 400 steps
    ic[23] = np.nan
    with pytest.warns(RuntimeWarning, match="3 of 64"):
        t, x, info = O._orbit_impl(pg, ic, T, maxNumSteps=400, _threads=4)
    expect = np.zeros(64, dtype=int)
    expect[[5, 41]] = 1
    expect[23] = 2
    assert np.array_equal(info["status"], expect)
    assert np.all(info["nsteps"][[5, 41]] == 400) and info["nsteps"][23] == 0
    ok = expect == 0
    assert np.all(t[ok, 0] == 0.3) and np.all((t[[5, 41], 0] > 0) & (t[[5, 41], 0] < 40.0))
    # the same orbits, unsorted
    with pytest.warns(RuntimeWarning):
        t2, x2, info2 = O._orbit_impl(pg, ic, T, maxNumSteps=400, _sort=False)
    assert np.array_equal(info2["status"], expect)
    assert np.array_equal(x[ok], x2[ok])


def test_float32_accuracy_warning():
    p32 = PotentialGPU(precision="float32", **_NFW)
    ic = _ics(4)
    with pytest.warns(RuntimeWarning, match="rounding noise"):
        nbs.orbit(p32, ic, 0.01, accuracy=1e-9, maxNumSteps=50)
    with pytest.warns(RuntimeWarning, match="rounding noise"):
        nbs.orbit(p32, ic, 0.01, method="dop853", maxNumSteps=50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nbs.orbit(p32, ic, 0.01)                             # dprkn8 at 1e-8: fine
        nbs.orbit(p32, ic, 0.01, method="dop853", accuracy=1e-6)
        nbs.orbit(PotentialGPU(**_NFW), ic, 0.01, accuracy=1e-12)


@skip_no_coefs
def test_float32_accuracy_warning_expansions():
    p32 = PotentialGPU(file=_COEF_MULT, precision="float32")
    ic = _ics(4, 20.0)
    for method in ("dprkn8", "dop853"):
        with pytest.warns(RuntimeWarning, match="rounding noise"):
            nbs.orbit(p32, ic, 0.01, accuracy=1e-9, method=method, maxNumSteps=50)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nbs.orbit(p32, ic, 0.01, accuracy=1e-8, method=method)


@pytest.mark.parametrize("method", ["dprkn8", "dop853"])
def test_float32_where_the_tolerance_vanishes(tmp_path, method):
    """The tolerance of the steppers is relative, component by component, and
    scaled by the accuracy factor |E| / max(|Phi|, K): it goes to zero with a
    component, and where the energy passes through zero, which it does in a
    potential that changes in time.  Here both happen at about the same time
    on every orbit.  A float64 force takes a few shorter steps there.  With
    the rounding noise of a float32 force the steps would follow the
    tolerance to zero (hundreds of times the force evaluations, at any
    accuracy) if the error norm did not allow for that noise."""
    paths, times = _evolving_files(tmp_path)
    p64 = ah.load_agama_evolving_potential(paths, times=times, gpu=True)
    p32 = ah.load_agama_evolving_potential(paths, times=times, gpu=True, precision="float32")
    rng = np.random.default_rng(7)
    n, t0 = 64, 0.5
    x = rng.normal(size=(n, 3))
    x *= (rng.uniform(20, 80, n) / np.linalg.norm(x, axis=1))[:, None]
    phi, F = (cp.asnumpy(a) for a in O._probe(p64, x, t0))
    dphi = (cp.asnumpy(O._probe(p64, x, t0 + 1e-4)[0]) - phi) / 1e-4    # < 0: the halo grows
    tau = rng.uniform(0.002, 0.02, n)           # E = 0 and v_y = 0 at about t0 + tau
    v = np.sqrt(2 * (-dphi * tau - phi))
    vy = -F[:, 1] * tau * rng.uniform(0.8, 1.2, n)
    d = x[:, [0, 2]] / np.linalg.norm(x[:, [0, 2]], axis=1)[:, None]
    vxz = np.sqrt(v**2 - vy**2)[:, None] * d
    ic = np.column_stack([x, vxz[:, 0], vy, vxz[:, 1]])
    ref = nbs.orbit(p64, ic, 0.1, t0, accuracy=1e-12)[1][:, 0]
    _, x64, i64 = O._orbit_impl(p64, ic, 0.1, t0, method=method)
    _, x32, i32 = O._orbit_impl(p32, ic, 0.1, t0, method=method, maxNumSteps=20000)
    assert (i32["status"] == 0).all()
    assert i32["nevals"].sum() < 5 * i64["nevals"].sum()
    assert np.median(_dx(x32[:, 0], ref)) < 1e-6        # the noise, not the steps


def test_bad_arguments():
    pg, _ = _host_pair()
    ic = _ics(4)
    with pytest.raises(NotImplementedError, match="trajsize=0"):
        nbs.orbit(pg, ic, 1.0, trajsize=0)
    with pytest.raises(TypeError, match="trajsize"):
        nbs.orbit(pg, ic, 1.0, trajsize=[2, 3, 4, 5])
    with pytest.raises(ValueError, match="hermite"):
        nbs.orbit(pg, ic, 1.0, method="hermite")
    with pytest.raises(ValueError, match="Unknown method"):
        nbs.orbit(pg, ic, 1.0, method="rk4")
    with pytest.raises(ValueError, match="ic must be"):
        nbs.orbit(pg, ic[:, :5], 1.0)
    with pytest.raises(ValueError, match="one value per orbit"):
        nbs.orbit(pg, ic, np.ones(3))
    with pytest.raises(ValueError, match="accuracy"):
        nbs.orbit(pg, ic, 1.0, accuracy=0.0)
    for acc in (1.0, 3.0, np.inf, np.nan, -1e-8):
        with pytest.raises(ValueError, match="accuracy"):
            nbs.orbit(pg, ic, 1.0, accuracy=acc)
    with pytest.raises(TypeError, match="numbers"):
        nbs.orbit(pg, ic, 1.0, Omega=None)
    with pytest.raises(ValueError, match="Omega"):
        nbs.orbit(pg, ic, 1.0, Omega=np.nan)
    for bad in (2.5, np.inf, np.nan, 0, -3, True):
        with pytest.raises(ValueError, match="maxNumSteps"):
            nbs.orbit(pg, ic, 1.0, maxNumSteps=bad)
    assert nbs.orbit(pg, ic, 0.01, maxNumSteps=1e8)[1].shape == (4, 1, 6)
    with pytest.raises(TypeError, match="real"):
        nbs.orbit(pg, ic.astype(complex), 1.0)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            nbs.orbit(pg, ic, bad)
        with pytest.raises(ValueError, match="finite"):
            nbs.orbit(pg, ic, 1.0, timestart=np.array([0.0, bad, 0.0, 0.0]))
    with pytest.raises(ValueError, match="dtype"):
        nbs.orbit(pg, ic, 1.0, dtype=np.int32)
    # a potential orbit() cannot use is an error for any number of orbits
    class Other(ah._potential._GPUPotBase):
        pass
    with pytest.raises(TypeError, match="cannot be evaluated"):
        nbs.orbit(pg + Other(), np.empty((0, 6)), 1.0)
    t, x = nbs.orbit(pg, np.empty((0, 6)), 1.0, trajsize=3)
    assert t.shape == (0, 3) and x.shape == (0, 3, 6)
