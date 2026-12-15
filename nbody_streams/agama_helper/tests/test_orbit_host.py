"""
test_orbit_host.py
~~~~~~~~~~~~~~~~~~
The CPU build of the orbit kernel (``_orbit_host``) against the GPU build.

Both are compiled from one source, so what is tested is the port: that every
kind of node of the potential tree gives the same force from host memory as
from the device, that orbits integrated on a CPU thread are the orbits of
the GPU, and the machinery around the library (host copies of the device
arrays, the cache, what happens without a compiler).

The two builds round differently (fused multiply-adds, single-precision
division and square root), so forces agree to rounding and not bit for bit.
Orbits then agree as far as their step sequences do: in smooth potentials
the steps are the same and the orbits agree to ~1e-9 kpc; where a rounding
difference changes a step (time tables, snapshots, single-precision forces)
the two are different solutions of the same accuracy, and differ by the
integration error at that accuracy.
"""

import subprocess
import warnings

import numpy as np
import pytest

agama = pytest.importorskip("agama")
cp = pytest.importorskip("cupy")

from nbody_streams.agama_helper import PotentialGPU, _orbit as O      # noqa: E402
from nbody_streams.agama_helper import _orbit_host as H               # noqa: E402
from nbody_streams.agama_helper._potential import CompositePotentialGPU  # noqa: E402
from test_orbit import (                                              # noqa: E402
    _COEF_CYLSP, _COEF_MULT, _MN, _NFW, _TRACK, _TREE, _dx, _evolving, _ics, skip_no_coefs)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _HAVE_LIB = H.library() is not None
needs_lib = pytest.mark.skipif(
    not _HAVE_LIB, reason="the orbit kernel cannot be built for the CPU here (C++ compiler)")


def _both(pot, x, t, **kw):
    """(phi, force) from the host build and from the GPU, as NumPy arrays."""
    host = O._probe(pot, x, t, _host=True, **kw)
    gpu = O._probe(pot, cp.asarray(x), t, **kw)
    return host, tuple(cp.asnumpy(a) for a in gpu)


def _check_fields(pot, x, times, tol):
    for t in times:
        (phi, f), (phi0, f0) = _both(pot, x, t)
        assert isinstance(f, np.ndarray) and f.shape == (len(x), 3)
        assert np.abs(f - f0).max() / np.abs(f0).max() < tol, t
        assert np.abs(phi - phi0).max() / np.abs(phi0).max() < tol, t
        (_, f1), _ = _both(pot, x, t, want_phi=False)
        assert np.array_equal(f1, f)


def _check_orbits(pot, ic, time, timestart, f32=False, acc=None, tol=None):
    """Orbits on a CPU thread == orbits on the GPU, for both steppers: the
    typical orbit within *tol* kpc at accuracy *acc*.  By default 1e-5 kpc at
    the default accuracy, and 1e-2 kpc at the loose accuracy that
    single-precision forces are integrated with.  (The median over orbits: a
    single orbit through the centre of an expansion can be far more
    sensitive.)"""
    if acc is None:
        acc, tol = (1e-6, 1e-2) if f32 else (1e-8, 1e-5)
    for method in ("dprkn8", "dop853"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")         # the float32 accuracy floor
            tg, xg, ig = O._orbit_impl(pot, ic, time, timestart, 7, acc, method=method)
            th, xh, ih = H.orbit(pot, ic, time, timestart, 7, acc, method=method)
        assert isinstance(xh, np.ndarray) and xh.shape == xg.shape and xh.dtype == xg.dtype
        assert np.array_equal(th, tg)
        assert np.all(ih["status"] == 0) and ih["n_breaks"] == ig["n_breaks"]
        assert np.median(_dx(xh, xg).max(axis=1)) < tol, method
        assert np.abs(ih["nsteps"] - ig["nsteps"]).max() <= 2 + 0.1 * ig["nsteps"].max()


# ---------------------------------------------------------------------------
# 1. Every node type: forces and orbits
# ---------------------------------------------------------------------------

@needs_lib
@pytest.mark.parametrize("name", list(_TREE))
def test_host_matches_gpu(name):
    pot = _TREE[name]()
    f32 = name.endswith("float32")
    x = np.random.default_rng(3).normal(size=(600, 3)) * 20.0
    _check_fields(pot, x, (-2.31, 0.0, 0.2, 1.7, -4.0), 2e-6 if f32 else 1e-13)
    _check_orbits(pot, _ics(12), 1.5, -0.5, f32)


@needs_lib
@skip_no_coefs
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_host_expansions(prec):
    mult = PotentialGPU(file=_COEF_MULT, precision=prec)
    cyl = PotentialGPU(file=_COEF_CYLSP, precision=prec)
    rng = np.random.default_rng(4)
    # float32: the l > 0 / m > 0 terms only, which carry a part of the force
    tol = 1e-6 if prec == "float32" else 1e-13
    for pot in (mult, cyl, mult + cyl):
        _check_fields(pot, rng.normal(size=(2000, 3)) * 15.0, (0.0,), tol)
    # inside the first and beyond the last radial node of the Multipole, and
    # beyond the CylSpline grid (its asymptotic expansion)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    for pot, lo, hi in ((mult, 1e-6, 1e-2), (mult, 1e3, 1e5), (cyl, 1e3, 1e5)):
        _check_fields(pot, u * np.exp(rng.uniform(np.log(lo), np.log(hi), 500))[:, None],
                      (0.0,), tol)
    # Orbits in an expansion: the two builds take different steps, and are
    # as far from each other as each is from the converged orbit (1e-4 kpc
    # at the default accuracy).  They converge on each other with it.
    for acc, tol in {"float64": ((1e-8, 1e-3), (1e-12, 1e-5)),
                     "float32": ((1e-6, 3e-2), (1e-8, 2e-3))}[prec]:
        _check_orbits(mult + cyl, _ics(12), 1.0, 0.0, acc=acc, tol=tol)


@needs_lib
@pytest.mark.parametrize("interp", [True, False])
def test_host_evolving(interp):
    """Evolving: the same snapshot weights, break times and jumps."""
    pot, times = _evolving(interp)
    pot = pot + PotentialGPU(center=_TRACK, type="Plummer", mass=1e11, scaleRadius=4.0)
    x = np.random.default_rng(5).normal(size=(300, 3)) * 20.0
    ts = [-1.0, 0.0, 0.1, 0.4, 0.65, 0.9, 1.2, 1.5, 3.0,
          np.nextafter(0.4, 0.0), np.nextafter(0.4, 1.0)]
    _check_fields(pot, x, ts, 1e-13)
    tt = np.random.default_rng(6).uniform(-0.5, 2.0, 300)       # a time per point
    (_, f), (_, f0) = _both(pot, x, tt)
    assert np.abs(f - f0).max() / np.abs(f0).max() < 1e-13
    host, dev = O._Tables(pot, host=True), O._Tables(pot)
    assert host.jumps == dev.jumps == (not interp) and host.n_breaks == dev.n_breaks
    assert np.array_equal(host.d_breaks, cp.asnumpy(dev.d_breaks))
    for name in ("d_nodes", "d_D", "d_I", "d_S"):               # all but the pointers
        assert np.array_equal(getattr(host, name), cp.asnumpy(getattr(dev, name)))
    # across every break, forwards and backwards, and starting on one
    for time, t0 in ((2.4, -0.2), (-2.4, 2.2), (1.0, 0.4)):
        _check_orbits(pot, _ics(12, seed=2), time, t0)


@needs_lib
def test_host_composite_of_many():
    """A host with 100 subhalos on their own tracks (centres on shared times)."""
    rng = np.random.default_rng(8)
    t = np.linspace(-3.0, 0.5, 40)
    subs = []
    for k in range(100):
        a, w, ph = rng.uniform(10, 60), rng.uniform(0.3, 2.0), rng.uniform(0, 6.28)
        track = np.column_stack([t, a * np.cos(w * t + ph), a * np.sin(w * t + ph),
                                 rng.normal() * 5 * t])
        subs.append(PotentialGPU(type="Plummer" if k % 2 else "NFW", center=track,
                                 mass=10 ** rng.uniform(7, 9), scaleRadius=rng.uniform(0.2, 2)))
    pot = CompositePotentialGPU([PotentialGPU(**_NFW)] + subs)
    tab = O._Tables(pot, host=True)
    assert len(tab.nodes) == 1 + 1 + 2 * 100 and len(tab.knots) == 1
    _check_fields(pot, rng.normal(size=(400, 3)) * 30.0, (-2.31, 0.0), 1e-13)
    _check_orbits(pot, _ics(12, r=20.0, seed=9), 2.0, -2.5)


# ---------------------------------------------------------------------------
# 2. The interface of _orbit_impl
# ---------------------------------------------------------------------------

@needs_lib
def test_host_orbit_interface():
    pot = PotentialGPU(**_NFW) + PotentialGPU(**_MN) \
        + PotentialGPU(center=_TRACK, type="Plummer", mass=1e11, scaleRadius=4.0)
    ic = _ics(5, seed=4)
    # one orbit: (S, 6) and (S,), the first sample is the initial condition
    t, x, info = H.orbit(pot, ic[0], -2.0, 0.3, 50)
    tg, xg, _ = O._orbit_impl(pot, ic[0], -2.0, 0.3, 50)
    assert t.shape == (50,) and x.shape == (50, 6) and np.array_equal(x[0], ic[0])
    assert np.array_equal(t, tg) and _dx(x, xg).max() < 1e-5
    assert info["status"].shape == info["nsteps"].shape == info["nevals"].shape == (1,)
    # final state only; times and durations per orbit
    T, t0 = np.linspace(0.5, 2.5, 5), np.linspace(-2.0, -1.0, 5)
    t, x, info = H.orbit(pot, ic, T, t0)
    tg, xg, ig = O._orbit_impl(pot, ic, T, t0)
    assert x.shape == (5, 1, 6) and np.array_equal(t[:, 0], t0 + T)
    assert _dx(x, xg).max() < 1e-5
    # shared output times: NaN outside each orbit's span, as on the GPU
    ts = np.linspace(-2.2, 1.0, 9)
    t, x, _ = H.orbit(pot, ic, T, t0, output_times=ts)
    tg, xg, _ = O._orbit_impl(pot, ic, T, t0, output_times=ts)
    assert t.shape == (9,) and x.shape == (5, 9, 6)
    assert np.array_equal(np.isnan(x), np.isnan(xg)) and np.isnan(x).any()
    assert np.nanmax(np.abs(x - xg)[..., :3]) < 1e-5
    # rotating frame, float32 output
    _, x, _ = H.orbit(pot, ic, 1.0, 0.0, 5, Omega=30.0, dtype=np.float32)
    _, xg, _ = O._orbit_impl(pot, ic, 1.0, 0.0, 5, Omega=30.0, dtype=np.float32)
    assert x.dtype == np.float32 and _dx(x, xg).max() < 1e-3
    # CuPy in: NumPy out all the same (the integration is on the CPU)
    t, x, _ = H.orbit(pot, cp.asarray(ic), cp.asarray(T), cp.asarray(t0))
    assert isinstance(t, np.ndarray) and isinstance(x, np.ndarray)
    assert np.array_equal(x, H.orbit(pot, ic, T, t0)[1])
    # no orbits
    t, x, _ = H.orbit(pot, np.empty((0, 6)), 1.0, trajsize=3)
    assert t.shape == (0, 3) and x.shape == (0, 3, 6)
    # tables of the other device are refused, in both directions
    with pytest.raises(ValueError, match="other device"):
        H.orbit(pot, ic, 1.0, _tables=O._Tables(pot))
    with pytest.raises(ValueError, match="other device"):
        O._orbit_impl(pot, ic, 1.0, _tables=O._Tables(pot, host=True))


@needs_lib
def test_host_unfinished_orbits():
    pot = PotentialGPU(**_NFW)
    ic = _ics(4, seed=7)
    with pytest.warns(RuntimeWarning, match="2 of 4 orbits did not reach"):
        t, x, info = H.orbit(pot, ic, [3.0, 1e-3, 3.0, 1e-3], maxNumSteps=5)
    assert list(info["status"]) == [1, 0, 1, 0] and list(info["nsteps"][[0, 2]]) == [5, 5]
    assert np.all(t[[0, 2], 0] < 3.0) and np.all(t[[1, 3], 0] == 1e-3)
    with pytest.raises(TypeError, match="PotentialGPU"):
        H.orbit(agama.Potential(**_NFW), ic, 1.0)


# ---------------------------------------------------------------------------
# 3. Host copies of the device arrays
# ---------------------------------------------------------------------------

@skip_no_coefs
def test_host_copies_follow_their_arrays():
    import gc
    gc.collect()                                 # potentials of earlier tests
    n0 = len(H._HOST_COPIES)
    mult = PotentialGPU(file=_COEF_MULT, precision="float32")
    cyl = PotentialGPU(file=_COEF_CYLSP)
    tab = O._Tables(mult + cyl, host=True)
    n1 = len(H._HOST_COPIES)
    # Multipole: polynomials (double and float), l, m, asymptote;
    # CylSpline: R and z grids, nodes, m, outer expansion
    assert n1 - n0 == 5 + 5
    copy = H.host_array(mult._d_poly)
    assert copy is H.host_array(mult._d_poly) and copy.flags.c_contiguous
    assert np.array_equal(copy, cp.asnumpy(mult._d_poly))
    assert int(tab.d_P[0]) == copy.ctypes.data and copy.dtype == np.float64
    assert H.host_array(mult._d_polyF).dtype == np.float32
    # the same leaves under new composites (what fast_sims builds for every
    # stream): no new copies, the same pointers
    for _ in range(3):
        again = O._Tables(CompositePotentialGPU([mult, cyl, PotentialGPU(**_NFW)]), host=True)
        assert np.array_equal(again.d_P, tab.d_P)
    assert len(H._HOST_COPIES) == n1
    # NumPy arrays are passed through, not registered
    a = np.arange(4.0)
    assert H.host_array(a) is a and len(H._HOST_COPIES) == n1
    # a copy goes with its device array, but tables that point to it keep it
    del mult, cyl, again
    gc.collect()
    assert len(H._HOST_COPIES) == n1             # tab holds the potential
    held = tab.keep[1:]
    del tab
    gc.collect()
    assert len(H._HOST_COPIES) == n0
    assert all(isinstance(h, np.ndarray) for h in held) and np.array_equal(held[0], copy)
    # a new array is never served another array's copy, whatever its id()
    for k in range(50):
        d = cp.full(8, float(k))
        assert H.host_array(d)[0] == k
        del d
    assert len(H._HOST_COPIES) == n0


# ---------------------------------------------------------------------------
# 4. Building, caching, and doing without
# ---------------------------------------------------------------------------

@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """An empty cache and no loaded library; counts the compiler runs."""
    runs = []
    real = subprocess.run

    def run(cmd, *a, **k):
        if "-o" in cmd:
            runs.append(cmd)
        return real(cmd, *a, **k)

    monkeypatch.setenv("NBODY_STREAMS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(H, "_LIB", None)
    monkeypatch.setattr(H.subprocess, "run", run)
    return runs


@needs_lib
def test_library_is_built_once_and_cached(fresh, monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    assert H._cache_dir() == cache
    lib = H.library()
    built = sorted(cache.iterdir())
    assert lib is not None and len(fresh) == 1
    assert len(built) == 1 and built[0].name.startswith("orbit_host_") and built[0].suffix == ".so"
    assert H.library() is lib and len(fresh) == 1            # this process: no rebuild
    stamp = built[0].stat().st_mtime_ns
    monkeypatch.setattr(H, "_LIB", None)                     # a new process: a load
    assert H.library() is not None and len(fresh) == 1
    assert sorted(cache.iterdir()) == built and built[0].stat().st_mtime_ns == stamp
    # it is the kernel
    pot = PotentialGPU(**_NFW)
    assert _dx(H.orbit(pot, _ics(3), 1.0)[1], O._orbit_impl(pot, _ics(3), 1.0)[1]).max() < 1e-8
    # other source, other flags: other libraries
    monkeypatch.setattr(H, "_LIB", None)
    monkeypatch.setattr(H, "_TAIL", H._TAIL + "\n// changed\n")
    assert H.library() is not None and len(fresh) == 2 and len(list(cache.iterdir())) == 2
    flags = H._flags()
    monkeypatch.setattr(H, "_LIB", None)
    monkeypatch.setattr(H, "_flags", lambda: flags + ["-fno-math-errno"])
    assert H.library() is not None and len(fresh) == 3 and len(list(cache.iterdir())) == 3
    # the cache directory: XDG_CACHE_HOME, then ~/.cache
    monkeypatch.delenv("NBODY_STREAMS_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert H._cache_dir() == tmp_path / "xdg" / "nbody_streams"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert H._cache_dir() == H.Path.home() / ".cache" / "nbody_streams"


@needs_lib
def test_library_without_a_compiler_uses_the_cache(fresh, monkeypatch):
    """What a node with a compiler built serves a node without one."""
    assert H.library() is not None and len(fresh) == 1
    monkeypatch.setattr(H, "_LIB", None)
    monkeypatch.setenv("CXX", "no-such-compiler-xyz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert H.library() is not None and len(fresh) == 1


@pytest.mark.parametrize("cxx, why", [("no-such-compiler-xyz", "not found"),
                                      ("false", "failed")])
def test_no_library_warns_once(fresh, monkeypatch, cxx, why):
    """No compiler, or a compiler that fails: a warning, once, and None."""
    monkeypatch.setenv("CXX", cxx)
    with pytest.warns(RuntimeWarning, match=f"not available.*{why}"):
        assert H.library() is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert H.library() is None
    assert not [p for p in H._cache_dir().glob("*.so")]
    pot = PotentialGPU(**_NFW)
    with pytest.raises(RuntimeError, match="not available"):
        H.orbit(pot, _ics(2), 1.0)
    assert np.all(np.isfinite(O._orbit_impl(pot, _ics(2), 1.0)[1]))     # the GPU still works
