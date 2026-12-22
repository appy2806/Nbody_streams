"""
nbody_streams._external

External (host) potentials: the ExternalPotential base class for users' own
hosts, and the one place where the integrators call a host's force: which array
it receives, whether it takes a time, and what it must return.
"""
from __future__ import annotations

import inspect

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


class ExternalPotential:
    """Your own host potential, for ``external_potential=`` of any N-body run.

    Subclass it and define ``force``, or wrap a function::

        class MyHost(ExternalPotential):
            architecture = "gpu"            # force() works on CuPy arrays
            def force(self, xyz, t):
                return ...

        host = ExternalPotential(my_force, static=True)

    ``force(xyz, t)`` gets float64 positions of shape (N, 3) [kpc] and the
    simulation time, and returns the (N, 3) accelerations [(km/s)^2/kpc].

    Subclassing is optional: any object with a ``force`` method works, and the
    two attributes below mean the same on it.

    Attributes
    ----------
    architecture : {'cpu', 'gpu'}
        Arrays ``force`` works on: NumPy (``'cpu'``, default) or CuPy
        (``'gpu'``).  Positions arrive as that type whichever backend runs the
        N-body; matching the run's architecture avoids a copy between host and
        device at every force evaluation.
    static : bool
        ``True`` declares that the host does not evolve, which allows
        ``force(xyz)`` without a time.  Default ``False``.
    """

    architecture = "cpu"
    static = False

    def __init__(self, force=None, *, architecture=None, static=None):
        if force is not None:
            self.force = force
        if architecture is not None:
            self.architecture = architecture
        if static is not None:
            self.static = static

    def force(self, xyz, t):
        raise NotImplementedError


def _is_gpu_potential(pot) -> bool:
    """True when *pot* is from the PotentialGPU family (takes CuPy positions)."""
    try:
        from .agama_helper._potential import _GPUPotBase
        return isinstance(pot, _GPUPotBase)
    except ImportError:
        return False


def _takes_time(pot) -> bool:
    """True if ``pot.force`` accepts ``t=``; False for a ``force(xyz)`` of a
    host declared static.

    Anything else raises: leaving out the time would silently freeze an
    evolving host.
    """
    force = pot.force
    try:
        params = inspect.signature(force).parameters
    except (TypeError, ValueError):     # C extensions
        return True
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return True
    if "t" in params and params["t"].kind is not inspect.Parameter.POSITIONAL_ONLY:
        return True
    if len(params) != 1:
        raise TypeError("external_potential.force must be force(xyz, t), with the time "
                        f"argument named 't'; got force({', '.join(params)})")
    if getattr(pot, "static", False) is not True:
        raise TypeError(
            "external_potential.force takes no time. If the host does not evolve, set "
            "static = True on it (or wrap it: ExternalPotential(pot.force, static=True)); "
            "if it does, write force(xyz, t) and use t.")
    return False


class _HostForce:
    """Accelerations of an external potential, for the integrators.

    A PotentialGPU, or a host with ``architecture = "gpu"``, gets CuPy
    positions; every other object gets NumPy positions.
    """

    def __init__(self, pot):
        if not callable(getattr(pot, "force", None)):
            raise TypeError("external_potential must provide a force() method "
                            f"(e.g. an agama.Potential or a PotentialGPU), got {type(pot).__name__}")
        if getattr(pot.force, "__func__", None) is ExternalPotential.force:
            raise TypeError(f"{type(pot).__name__} must define force(self, xyz, t)")
        arch = getattr(pot, "architecture", "cpu")
        if arch not in ("cpu", "gpu"):
            raise ValueError(f"external_potential.architecture must be 'cpu' or 'gpu', got {arch!r}")
        self._pot = pot
        self._builtin_gpu = _is_gpu_potential(pot)
        self._on_gpu = self._builtin_gpu or arch == "gpu"
        if self._on_gpu and cp is None:
            raise ImportError(f"{type(pot).__name__} works on CuPy arrays, but CuPy is not installed")
        self._time = _takes_time(pot)

    def _call(self, xyz, t):
        return self._pot.force(xyz, t=t) if self._time else self._pot.force(xyz)

    @staticmethod
    def _check(acc, shape):
        # Broadcasting or a raw kernel read would hide a wrong shape.
        if acc.shape != shape:
            raise ValueError(f"external_potential.force must return shape {shape} "
                             f"for positions of shape {shape}, got {acc.shape}")
        return acc

    def cpu(self, pos: np.ndarray, t: float) -> np.ndarray:
        """float64 NumPy accelerations at NumPy positions."""
        # Copies here and in gpu(): pos is the integrator state, which a force()
        # that shifts its input in place would otherwise corrupt.
        acc = self._call(cp.array(pos) if self._on_gpu else np.array(pos), t)
        if cp is not None and isinstance(acc, cp.ndarray):
            acc = cp.asnumpy(acc)
        return self._check(np.asarray(acc, dtype=np.float64), pos.shape)

    def gpu(self, pos, t: float):
        """float64 CuPy accelerations at CuPy positions."""
        if self._builtin_gpu:           # never writes to its input
            x = pos
        else:
            x = pos.copy() if self._on_gpu else cp.asnumpy(pos)
        acc = self._call(x, t)
        return self._check(cp.asarray(acc, dtype=cp.float64), pos.shape)
