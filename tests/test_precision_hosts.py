"""
``run_simulation(precision=...)`` and the precision of the host potential.

Two independent settings decide the arithmetic of a GPU run:

* ``run_simulation(precision=...)``: the self-gravity of the GPU direct sum
  (``'float32'``, ``'float32_kahan'``, ``'float64'``).  The GPU tree is always
  float32 and ignores it.
* ``PotentialGPU(..., precision=...)``: the host potential, set on the object.

Covers
------
1. GPU direct: every combination of the two settings runs and agrees with
   the all-float64 run to float32 rounding.
2. GPU tree: ``precision`` changes nothing (bit for bit), and a float32 host
   agrees with a float64 one.
3. A float32 host built from an expansion (the mixed-precision Multipole)
   in both backends.
"""

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import nbody_streams as nbs
from nbody_streams import Species, run_simulation
from nbody_streams.agama_helper import PotentialGPU

_TREE = getattr(nbs, "_TREE_GPU_AVAILABLE", False)
_COEF = os.path.join(os.path.dirname(os.path.abspath(nbs.__file__)), "agama_helper", "tests",
                     "600.dark.none_8.coef_mul_DR")


def _cluster(N, seed=1):
    """A 1e5 Msun cluster of 10 pc at 40 kpc, moving at 180 km/s."""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.01, size=(N, 3)) + [40.0, 3.0, -2.0]
    v = rng.normal(scale=2.0, size=(N, 3)) + [0.0, 180.0, 0.0]
    return np.c_[x, v]


def _host(kind, precision):
    if kind == "analytic":
        return PotentialGPU(type="NFW", mass=1e12, scaleRadius=15, precision=precision) \
            + PotentialGPU(type="MiyamotoNagai", mass=6e10, scaleRadius=3, scaleHeight=0.3,
                           precision=precision)
    if not os.path.exists(_COEF):
        pytest.skip("Multipole test coefficients ship only with a source checkout")
    return PotentialGPU(file=_COEF, precision=precision)


def _run(tmp_path, tag, xv, method, host, **kw):
    N = len(xv)
    dm = Species.dark(N=N, mass=1e5 / N, softening=1e-3)
    out = run_simulation(xv, [dm], time_start=0.0, time_end=2e-4, dt=2e-5,
                         architecture="gpu", method=method, external_potential=host,
                         output_dir=str(tmp_path / tag), save_snapshots=False, verbose=False,
                         **kw)
    return np.asarray(out["dark"])


def _internal(xv):
    """Largest velocity relative to the mean: the scale of the internal motion."""
    return np.abs(xv[:, 3:] - xv[:, 3:].mean(axis=0)).max()


@pytest.mark.parametrize("kind", ["analytic", "multipole"])
def test_direct_precision_and_host_precision(tmp_path, kind):
    xv = _cluster(1500)
    ref = _run(tmp_path, "ref", xv, "direct", _host(kind, "float64"), precision="float64")
    assert np.all(np.isfinite(ref))
    for precision in ("float32", "float32_kahan", "float64"):
        for host_precision in ("float32", "float64"):
            got = _run(tmp_path, f"{precision}-{host_precision}", xv, "direct",
                       _host(kind, host_precision), precision=precision)
            assert got.dtype == np.float64
            # float32 rounding of the forces, over 10 steps
            assert np.abs(got[:, 3:] - ref[:, 3:]).max() < 1e-4 * _internal(ref), (
                precision, host_precision)
            assert np.abs(got[:, :3] - ref[:, :3]).max() < 1e-8, (precision, host_precision)


@pytest.mark.skipif(not _TREE, reason="GPU tree library not built")
@pytest.mark.parametrize("kind", ["analytic", "multipole"])
def test_tree_ignores_precision_and_takes_a_float32_host(tmp_path, kind):
    xv = _cluster(20000, seed=2)
    runs = {}
    for precision in ("float32", "float64"):
        runs[precision] = _run(tmp_path, f"t-{precision}", xv, "tree", _host(kind, "float64"),
                               precision=precision)
    np.testing.assert_array_equal(runs["float32"], runs["float64"])

    host32 = _run(tmp_path, "t-host32", xv, "tree", _host(kind, "float32"))
    ref = runs["float64"]
    assert np.all(np.isfinite(host32))
    assert np.abs(host32[:, 3:] - ref[:, 3:]).max() < 1e-4 * _internal(ref)
    assert np.abs(host32[:, :3] - ref[:, :3]).max() < 1e-8
