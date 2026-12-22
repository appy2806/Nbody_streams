"""External potentials: what the integrators pass to force() and accept back."""
import numpy as np
import pytest

from nbody_streams import run as run_mod
from nbody_streams import ExternalPotential
from nbody_streams._external import _HostForce

try:
    import cupy as cp
    cp.zeros(1) + 1          # needs a device and the CUDA headers
    HAS_GPU = True
except Exception:
    HAS_GPU = False

needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="CuPy with a working GPU required")
BACKENDS = [
    "cpu-direct",
    pytest.param("cpu-tree", marks=pytest.mark.skipif(not run_mod.HAS_FALCON, reason="pyfalcon required")),
    pytest.param("gpu-direct", marks=needs_gpu),
    pytest.param("gpu-tree", marks=needs_gpu),
]
N = 256


def _run(backend, pot):
    xv = np.random.default_rng(0).normal(size=(N, 6))
    args = (xv, np.full(N, 1e-3), 0.0, 0.03, 0.01, 0.1)
    kw = dict(external_potential=pot, save_snapshots=False, restart_interval=0, verbose=False)
    if backend.startswith("cpu"):
        return run_mod.run_nbody_cpu(*args, method=backend[4:], **kw)
    if backend == "gpu-direct":
        return run_mod.run_nbody_gpu(*args, **kw)
    from nbody_streams.tree_gpu import run_nbody_gpu_tree
    return run_nbody_gpu_tree(*args, **kw)


class Host:
    def __init__(self, f):
        self._f = f

    def force(self, xyz, t=0.0):
        return self._f(xyz)


class Static:
    static = True

    def force(self, xyz):
        return -xyz


def _in_place(xyz):
    xyz *= -1.0
    return xyz


@pytest.mark.parametrize("backend", BACKENDS)
def test_equivalent_hosts_agree(backend):
    ref = np.asarray(_run(backend, Host(lambda x: -x)))
    assert np.isfinite(ref).all()
    for pot in (Static(), Host(_in_place)):
        np.testing.assert_allclose(np.asarray(_run(backend, pot)), ref, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", [
    lambda x: np.ones(3), lambda x: np.ones((3, N)), lambda x: np.ones((N, 1)), lambda x: 0.0,
], ids=["(3,)", "(3,N)", "(N,1)", "scalar"])
def test_wrong_shape_raises(backend, bad):
    with pytest.raises(ValueError, match="must return shape"):
        _run(backend, Host(bad))


@needs_gpu
@pytest.mark.parametrize("backend", BACKENDS)
def test_cupy_results(backend):
    ref = np.asarray(_run(backend, Host(lambda x: -x)))
    out = np.asarray(_run(backend, Host(lambda x: -cp.asarray(x))))
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-9)


@needs_gpu
def test_potential_gpu_on_cpu_run():
    from nbody_streams.agama_helper import PotentialGPU
    pot = PotentialGPU(type="Plummer", mass=1e6, scaleRadius=1.0)
    ref = _run("cpu-direct", Host(lambda x: cp.asnumpy(pot.force(x))))
    np.testing.assert_allclose(_run("cpu-direct", pot), ref, rtol=1e-12)


@needs_gpu
@pytest.mark.parametrize("backend", BACKENDS)
def test_gpu_host_gets_cupy_on_every_backend(backend):
    class GpuHost(ExternalPotential):
        architecture = "gpu"
        seen = set()

        def force(self, xyz, t):
            self.seen.add(type(xyz))
            xyz *= -1.0             # must not reach the integrator
            return xyz

    ref = np.asarray(_run(backend, Host(lambda x: -x)))
    out = np.asarray(_run(backend, GpuHost()))
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-9)
    assert GpuHost.seen == {cp.ndarray}


def test_external_potential_wraps_a_function():
    pos = np.ones((4, 3))
    host = ExternalPotential(lambda xyz: -xyz, static=True)
    np.testing.assert_array_equal(_HostForce(host).cpu(pos, 0.0), -pos)
    host = ExternalPotential(lambda xyz, t: t * xyz)
    np.testing.assert_array_equal(_HostForce(host).cpu(pos, 3.0), 3 * pos)


def test_undeclared_or_incomplete_hosts_are_refused():
    with pytest.raises(TypeError, match="static = True"):
        _HostForce(ExternalPotential(lambda xyz: -xyz))
    with pytest.raises(TypeError, match="must define force"):
        _HostForce(ExternalPotential())
    with pytest.raises(ValueError, match="architecture"):
        _HostForce(ExternalPotential(lambda xyz, t: xyz, architecture="cuda"))


def test_time_is_passed_or_refused():
    class Evolving:
        def force(self, xyz, t):
            return np.full(xyz.shape, t)

    class Misnamed:
        def force(self, xyz, time=0.0):
            return np.zeros(xyz.shape)

    assert (_HostForce(Evolving()).cpu(np.zeros((4, 3)), 2.5) == 2.5).all()
    with pytest.raises(TypeError, match="named 't'"):
        _HostForce(Misnamed())
    with pytest.raises(TypeError, match="force\\(\\) method"):
        _HostForce(object())
