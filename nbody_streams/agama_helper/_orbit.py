"""
_orbit.py
~~~~~~~~~
Orbit integration on the GPU in a :func:`PotentialGPU`: the counterpart of
``agama.orbit``.

Every orbit gets its own GPU thread, which runs a complete adaptive
integration (its own start time, duration and step sizes) inside one kernel
launch.  The potential is evaluated inside that kernel by the same device
code that backs ``PotentialGPU.force()``; no Python runs between steps.

How a potential reaches the kernel
----------------------------------
A ``PotentialGPU`` is a tree: ``Composite`` and ``Evolving`` nodes branch,
``Shifted``/``Scaled``/``Tilted``/``Rotating`` wrap one child, and the leaves
are Multipole, CylSpline, analytic models, Spheroid and UniformAcceleration.
:class:`_Tables` writes that tree into a few plain arrays (node records,
parameter pools, device pointers, time splines) and the kernel walks them.
The kernel source does not depend on the potential, so it is compiled once.
Time tables built on the same times (the centre and the mass/radius tables
of a set of subhalos, say) share one copy of their knots, and the kernel
does not search a set of knots again while successive tables use it.

On the CPU
----------
The kernel source also builds for the host (``_orbit_host.py``), and
``_orbit_impl(..., _host=True)`` then integrates on one CPU thread, from
host copies of the same tables.  One GPU thread is slow, so that is the
faster way for a single orbit: ``fast_sims`` integrates the progenitor and
the perturber of a stream this way.  :func:`orbit` itself always runs on the
GPU.

Steppers
--------
``'dprkn8'`` (default) and ``'dop853'`` are ports of Agama's
``OdeStepperDPRKN8`` and ``OdeStepperDOP853``: same coefficients, error norm,
step-size control and dense output, so ``accuracy`` means what it means in
``agama.orbit``.  The individual steps are not Agama's: Agama integrates in
its internal units and this code in the units of the potential, so the step
sizes the same rules produce differ in their last digits from the first step
on, and the two orbits agree to the accuracy asked for, not to rounding.

One deliberate difference: a step is never taken *across* a time where an
``Evolving`` potential is not smooth.  Linear interpolation between snapshots
makes the force continuous but kinked at the snapshot times, and a high-order
step that straddles a kink loses its order, gets rejected and is retried
shorter.  Ending the step exactly on the snapshot time instead (and starting
the next one there) keeps every step inside a smooth stretch.  A step that
was cut short this way says nothing about the step size the accuracy allows,
so the controller then keeps its earlier, longer prediction for the next
step.  The orbit is still one continuous solution of the same equations of
motion.

``interp_linear=False`` (nearest snapshot) makes the force *jump* half-way
between snapshot times.  Steps end on those times as well, every stage of a
step uses the snapshot of the stretch the step lies in, and the first stage
after a jump is evaluated again instead of being taken over from the step
before it.

The other difference concerns ``precision='float32'`` components only.  The
tolerance of the steppers' error norm is relative and has no lower limit,
and the rounding noise of a single-precision force in the error estimate
does not shrink with the step the way a truncation error does.  The kernel
therefore does not take the tolerance below that noise (see "Single-precision
forces and the error norm" in ``_orbit_kernel.cu``).  With float64 components
the norm is Agama's.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

try:
    from ._cupy import cp, require_cupy
except ImportError:                             # direct script execution
    from _cupy import cp, require_cupy          # noqa: E402

__all__ = ["orbit"]

_HERE = Path(__file__).parent
_THREADS = 64                                   # threads per block
# Orbits integrated at once, per GPU multiprocessor.  More threads than the
# GPU can keep busy only adds idle ones; the rest of the orbits wait in the
# kernel's queue.
_THREADS_PER_SM = 256
_NI = 8                                         # ints per node (ORB_NI)
_MAXDEPTH = 6                                   # ORB_MAXDEPTH

# node types (as in _orbit_kernel.cu)
_COMPOSITE, _EVOLVING, _SHIFT, _SCALE, _ROT = 0, 1, 2, 3, 4
_MULTIPOLE, _CYLSPLINE, _UNIFORM, _SPHEROID, _ANALYTIC = 10, 11, 12, 13, 20
_F32, _LINEAR = 1, 2

_METHODS = {"dprkn8": "orbit_dprkn8", "dop853": "orbit_dop853"}
# Tightest accuracy worth asking for with precision='float32' forces.  Below
# it the orbits get no more accurate: the rounding noise of the force sets
# their error.  (They do not take more steps either: the kernel keeps the
# tolerance of the step-size control above that noise.)
# Analytic models and Spheroid are evaluated wholly in single precision
# (noise ~1e-7 of the force).  Multipole and CylSpline keep the l=0 / m=0
# term in double, so their noise depends on how much of the force the other
# terms carry: the values below are for a strongly triaxial halo; a nearly
# spherical one tolerates about two decades more.
_F32_FLOOR = {"analytic": {"dprkn8": 1e-8, "dop853": 1e-6},
              "expansion": {"dprkn8": 1e-8, "dop853": 1e-8}}

_MODULE = None
_ANALYTIC_NAMES: list | None = None             # kernel name of analytic model k


# ---------------------------------------------------------------------------
# Kernel module
# ---------------------------------------------------------------------------

def _analytic_classes() -> dict:
    """Analytic GPU class -> name of its kernels in ``_KERNEL_SOURCES``."""
    from . import _analytic_potentials as ap
    return {
        ap.NFWPotentialGPU: "nfw",
        ap.PlummerPotentialGPU: "plummer",
        ap.HernquistPotentialGPU: "hernquist",
        ap.DehnenSphericalPotentialGPU: "dehnen",
        ap.IsochronePotentialGPU: "isochrone",
        ap.MiyamotoNagaiPotentialGPU: "mn",
        ap.LogHaloPotentialGPU: "log",
        ap.DiskAnsatzPotentialGPU: "disk_ansatz",
    }


def _analytic_source() -> str:
    """Device functions for the analytic models, generated from the source of
    their ElementwiseKernels so both paths run the same expressions."""
    global _ANALYTIC_NAMES
    from . import _analytic_potentials as ap
    from . import _spheroid as sp

    names = sorted(set(_analytic_classes().values()))
    _ANALYTIC_NAMES = names
    parts = [ap._PREAMBLE]
    for nm in names:
        parts.append(ap._KERNEL_SOURCES[nm]["preamble"])
    parts.append(sp._PROFILE_SRC)

    cases = []
    for k, nm in enumerate(names):
        src = ap._KERNEL_SOURCES[nm]
        npar = 1 + max(int(m) for m in re.findall(r"par\[(\d+)\]", src["params"]))
        for what in ("phi", "force"):
            parts.append(
                f"template <typename T> __device__ __forceinline__ void "
                f"an_{nm}_{what}(const double* pos, const T* par, double* out)\n"
                "{\n    const int i = 0;\n    " + ap._LOAD + src["params"] + src[what] + "\n}\n")
        parts.append(
            f"template <typename T> __device__ void an_{nm}(const double* pos, "
            "const double* D, bool want_phi, double* phi, double* F)\n{\n"
            f"    T par[{npar}];\n"
            f"    for (int k = 0; k < {npar}; ++k) par[k] = (T)D[k];\n"
            f"    an_{nm}_force<T>(pos, par, F);\n"
            f"    if (want_phi) an_{nm}_phi<T>(pos, par, phi);\n}}\n")
        cases.append(
            f"    case {k}: if (f32) an_{nm}<float>(x, D, want_phi, phi, F); "
            f"else an_{nm}<double>(x, D, want_phi, phi, F); break;\n")
    parts.append(
        "__device__ void orb_analytic(int kind, bool f32, const double* x, const double* D,\n"
        "                             bool want_phi, double* phi, double* F)\n{\n"
        "    switch (kind) {\n" + "".join(cases) +
        "    default: *phi = 0.0; F[0] = F[1] = F[2] = 0.0;\n    }\n}\n")
    return "\n".join(parts)


def _kernel_source() -> str:
    """The source of the integration kernel: the Multipole and CylSpline
    evaluators, the analytic models and the steppers.  Compiled by nvcc for
    the GPU and, unchanged, by the host compiler (``_orbit_host``)."""
    files = ("_multipole_potential_kernel.cu", "_cylspl_potential_kernel.cu",
             "_orbit_kernel.cu")
    for f in files:
        if not (_HERE / f).exists():
            raise FileNotFoundError(f"CUDA kernel file not found: {_HERE / f}")
    mult, cyl, orb = ((_HERE / f).read_text() for f in files)
    marker = "//@ANALYTIC@"
    if marker not in orb:
        raise RuntimeError("_orbit_kernel.cu: analytic insertion point missing.")
    return "\n".join(["#include <cmath>", mult, cyl,
                      orb.replace(marker, _analytic_source())])


def _get_module():
    global _MODULE
    if _MODULE is None:
        require_cupy("orbit()")
        code = _kernel_source()
        # same options as the potential kernels, so the leaves evaluate
        # identically; see _get_cylspl_module for the sm_90 ptxas workaround
        options = ("--use_fast_math", "-std=c++14")
        if int(cp.cuda.Device().compute_capability) >= 90:
            options += ("-Xptxas", "-O0")
        _MODULE = cp.RawModule(code=code, backend="nvcc", options=options)
    return _MODULE


# ---------------------------------------------------------------------------
# Flattening a PotentialGPU into kernel tables
# ---------------------------------------------------------------------------

class _Tables:
    """Description of one potential tree for the kernel: on the device, or
    with ``host=True`` in host memory for the CPU build of the kernel
    (``_orbit_host``), where the pointer table refers to host copies of the
    leaves' device arrays."""

    def __init__(self, pot, host=False):
        self.host = host
        self.nodes: list = []
        self.D: list = []               # chunks of the double pool
        self.nD = 0
        self.I: list = []
        self.P: list = []
        self.S: list = []
        self.knots: dict = {}           # knot times -> offset in D
        self.breaks: list = []
        self.jumps = False              # some breaks are jumps of the force
        self.keep: list = [pot]         # arrays the pointer table refers to
        self.depth = 0
        self.f32_leaves = {"analytic": set(), "expansion": set()}
        self.nodes.append(None)
        self._fill(0, pot, 0)
        if self.depth > _MAXDEPTH:
            raise ValueError(
                f"Potential nests Composite/Evolving {self.depth} levels deep; "
                f"orbit() supports {_MAXDEPTH}.")

        def dev(a, dtype):
            a = np.ascontiguousarray(a, dtype=dtype)
            a = a if a.size else np.zeros(1, dtype=dtype)
            return a if host else cp.asarray(a)

        self.d_nodes = dev(np.array(self.nodes, dtype=np.int32).ravel(), np.int32)
        self.d_D = dev(np.concatenate(self.D) if self.D else [], np.float64)
        self.d_I = dev(self.I, np.int32)
        self.d_P = dev(self.P, np.uint64)
        self.d_S = dev(np.array(self.S, dtype=np.int32).ravel(), np.int32)
        brk = np.unique(np.asarray(self.breaks, dtype=np.float64))
        self.n_breaks = int(brk.size)
        self.d_breaks = dev(brk, np.float64)

    def args(self):
        return (self.d_nodes, self.d_D, self.d_I, self.d_P, self.d_S, np.int32(0))

    # -- pools ---------------------------------------------------------------
    def _d(self, values) -> int:
        a = np.asarray(values, dtype=np.float64).ravel()
        off = self.nD
        self.D.append(a)
        self.nD += a.size
        return off

    def _i(self, values) -> int:
        off = len(self.I)
        self.I.extend(int(v) for v in values)
        return off

    def _p(self, arrays) -> int:
        off = len(self.P)
        for a in arrays:
            if self.host:
                from ._orbit_host import host_array
                a = host_array(a)
                ptr = a.ctypes.data
            else:
                a = cp.asarray(a)
                ptr = a.data.ptr
            self.keep.append(a)
            self.P.append(int(ptr))
        return off

    def _spline(self, spl) -> int:
        """Register an _AgamaTimeSpline; returns its id."""
        n, K = spl._f.shape
        t = np.ascontiguousarray(spl._t, dtype=np.float64)
        # Splines on the same times share one copy of the knots, so the
        # kernel searches them once per force evaluation (see OrbKnot).
        key = t.tobytes()
        off = self.knots.get(key)
        if off is None:
            # evenly spaced knots are looked up directly (see orb_knot)
            inv_h = 0.0
            if n > 2:
                h = (t[-1] - t[0]) / (n - 1)
                if np.all(np.abs(np.diff(t) - h) <= 1e-9 * h):
                    inv_h = 1.0 / h
            self._d([inv_h])
            off = self.knots[key] = self._d(t)
        val = self._d(spl._f)
        self._d(spl._d)
        self.S.append((off, n, K, val))
        return len(self.S) - 1

    def _children(self, pots, level) -> int:
        base = len(self.nodes)
        self.nodes.extend([None] * len(pots))
        for j, p in enumerate(pots):
            self._fill(base + j, p, level)
        return base

    # -- nodes ---------------------------------------------------------------
    def _fill(self, idx: int, pot, level: int) -> None:
        from . import _potential as P
        from ._analytic_potentials import UniformAccelerationGPU, _AnalyticBase, _G
        from ._spheroid import SpheroidPotentialGPU

        def node(type_, flags=0, first=0, n=0, d=0, p=0, i=0, s=-1):
            self.nodes[idx] = (type_, flags, first, n, d, p, i, s)

        f32 = _F32 if getattr(pot, "precision", "float64") == "float32" else 0

        if isinstance(pot, P.CompositePotentialGPU):
            self.depth = max(self.depth, level + 1)
            first = self._children(pot._components, level + 1)
            node(_COMPOSITE, first=first, n=len(pot._components))

        elif isinstance(pot, P.EvolvingPotentialGPU):
            self.depth = max(self.depth, level + 1)
            times = np.asarray(pot._times, dtype=np.float64)
            if times.size > 1 and not np.all(np.diff(times) > 0):
                raise ValueError("orbit(): Evolving snapshot times must be increasing.")
            linear = bool(pot._interpolate) and times.size > 1
            # where the force is not smooth in time: kinks at the snapshot
            # times (linear), jumps half-way between them (nearest)
            self.breaks.extend(times if linear else 0.5 * (times[1:] + times[:-1]))
            self.jumps |= (not linear) and times.size > 1
            d = self._d(times)
            first = self._children(pot._pots, level + 1)
            node(_EVOLVING, flags=_LINEAR if linear else 0, first=first,
                 n=len(pot._pots), d=d)

        elif isinstance(pot, P.ShiftedPotentialGPU):
            if pot._is_static:
                d, s = self._d(pot._center_static), -1
            else:
                d, s = self._d([0.0, 0.0, 0.0]), self._spline(pot._spline)
            node(_SHIFT, first=self._children([pot._inner], level), n=1, d=d, s=s)

        elif isinstance(pot, P.ScaledPotentialGPU):
            if pot._is_static:
                d, s = self._d([pot._scale_val, pot._ampl_val]), -1
            else:
                d, s = self._d([1.0, pot._ampl_val]), self._spline(pot._spline)
            node(_SCALE, first=self._children([pot._inner], level), n=1, d=d, s=s)

        elif isinstance(pot, P._RotatedBase):
            # nested rotations are stored on the outer object; unroll them
            inner = pot._inner_rot if pot._inner_rot is not None else pot._base
            if isinstance(pot, P.RotatingPotentialGPU) and not pot._is_static:
                d, s = self._d(np.eye(3)), self._spline(pot._spline)
            else:
                d, s = self._d(pot._own_matrix(0.0)), -1
            node(_ROT, first=self._children([inner], level), n=1, d=d, s=s)

        elif isinstance(pot, P.MultipolePotentialGPU):
            a = pot._common_args()
            d = self._d([a[1], a[2], a[3], a[10]])
            i = self._i([a[4], a[5], a[6], a[9]])
            polyF = pot._d_polyF if pot._d_polyF is not None else pot._d_poly
            p = self._p([pot._d_poly, polyF, a[7], a[8], a[11]])
            node(_MULTIPOLE, flags=_F32 if pot._d_polyF is not None else 0, d=d, p=p, i=i)
            if pot._d_polyF is not None:
                self.f32_leaves["expansion"].add("Multipole")

        elif isinstance(pot, P.CylSplinePotentialGPU):
            a = pot._common_args()
            d = self._d([a[0], a[11]])
            i = self._i([a[2], a[4], a[6], a[8], a[9], a[12], a[13]])
            nodeF = pot._d_node_arrF if pot._d_node_arrF is not None else a[5]
            p = self._p([a[1], a[3], a[5], nodeF, a[7], a[10]])
            node(_CYLSPLINE, flags=_F32 if pot._d_node_arrF is not None else 0, d=d, p=p, i=i)
            if pot._d_node_arrF is not None:
                self.f32_leaves["expansion"].add("CylSpline")

        elif isinstance(pot, UniformAccelerationGPU):
            # a(t) is three numbers; nothing to gain from single precision
            d = self._d([pot._ax, pot._ay, pot._az])
            s = self._spline(pot._spline) if pot._spline is not None else -1
            node(_UNIFORM, d=d, s=s)

        elif isinstance(pot, SpheroidPotentialGPU):
            ig, ibg = int(pot._prof[0]), int(pot._prof[1])
            d = self._d([1.0 / pot._a, pot._a, pot._alpha, pot._beta, pot._gamma,
                         pot._cut, pot._xi, pot._mass_int, pot._p0, pot._q0, pot._n0,
                         float(pot._lu0), float(pot._h), _G])
            sid = [self._spline(s) if s is not None else -1
                   for s in (pot._p_spl, pot._q_spl, pot._n_spl)]
            i = self._i([ig, ibg, int(pot._nq), int(pot._nt), int(pot._by_mass), *sid])
            p = self._p([np.asarray(pot._s2, dtype=np.float64),
                         np.asarray(pot._wn, dtype=np.float64), pot._tl, pot._ts])
            node(_SPHEROID, flags=f32, d=d, p=p, i=i)
            if f32:
                self.f32_leaves["analytic"].add("Spheroid")

        elif isinstance(pot, _AnalyticBase) and type(pot) in _analytic_classes():
            name = _analytic_classes()[type(pot)]
            if _ANALYTIC_NAMES is None:
                _analytic_source()
            # float -> double is exact, so the kernel recovers the same values
            par = cp.asnumpy(pot._par).astype(np.float64)
            if name == "dehnen" and par[2] == 1.0:
                # gamma = 1 is the Hernquist model: use its closed form
                # instead of the general one, which calls pow() twice
                name, par = "hernquist", par[[0, 1, 4]]
            d = self._d(par)
            node(_ANALYTIC + _ANALYTIC_NAMES.index(name), flags=f32, d=d)
            if f32:
                self.f32_leaves["analytic"].add(type(pot).__name__)

        else:
            raise TypeError(
                f"orbit(): {type(pot).__name__} cannot be evaluated inside the "
                "integration kernel. Supported: Multipole, CylSpline, the analytic "
                "models, Spheroid, UniformAcceleration, and Composite / Evolving / "
                "Shifted / Scaled / Tilted / Rotating combinations of them.")


def _launch(name, n, args, host=False):
    """Run kernel *name* for *n* orbits or points: on the GPU, or with
    ``host=True`` on one CPU thread (*args* are then NumPy arrays)."""
    if host:
        from ._orbit_host import launch
        launch(name, args)
    else:
        _get_module().get_function(name)(
            ((n + _THREADS - 1) // _THREADS,), (_THREADS,), args)


def _probe(potential, xyz, t, want_phi=True, _host=False):
    """Phi and force of the flattened tree at points *xyz* (N,3) and times *t*
    (scalar or (N,)): the in-kernel evaluation, for checking it against
    ``potential.potential()`` / ``potential.force()``.  ``want_phi=False``
    evaluates the force only, as most stages of a step do (Phi is then 0
    for the analytic models and Spheroid).  ``_host=True``: the CPU build
    of the kernel (NumPy in, NumPy out)."""
    xp = np if _host else cp
    tab = _Tables(potential, host=_host)
    xyz = xp.ascontiguousarray(xp.asarray(xyz, dtype=xp.float64).reshape(-1, 3))
    n = xyz.shape[0]
    tt = xp.ascontiguousarray(xp.broadcast_to(xp.asarray(t, dtype=xp.float64), (n,)))
    phi = xp.empty(n, dtype=xp.float64)
    force = xp.empty((n, 3), dtype=xp.float64)
    if n:
        _launch("orbit_probe", n, (xyz, tt) + tab.args() + (
            np.int32(bool(want_phi)), phi, force, np.int32(n)), _host)
    return phi, force


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def _n_threads(n: int) -> int:
    sm = int(cp.cuda.Device().attributes["MultiProcessorCount"])
    return max(1, min(n, sm * _THREADS_PER_SM))


def _orbit_impl(potential, ic, time, timestart=0.0, trajsize=1, accuracy=1e-8,
                Omega=0.0, method="dprkn8", maxNumSteps=100_000_000,
                dtype=np.float64, output_times=None, _sort=True, _threads=None,
                _breaks=True, _tables=None, _host=False):
    """:func:`orbit`, also returning per-orbit diagnostics as a dict
    (``status``, ``nsteps``, ``nevals`` per orbit; ``n_breaks``).
    ``_breaks=False`` lets steps run across snapshot times (for testing).
    ``_tables``: the :class:`_Tables` of *potential*, when the caller already
    has them (several calls in the same potential).
    ``_host=True``: integrate on one CPU thread, one orbit after the other,
    with the host build of the kernel (``_orbit_host``; *_tables* must then
    be host tables).  For a few orbits, where one GPU thread per orbit is the
    slow way.  Returns NumPy arrays."""
    require_cupy("orbit()")
    # where the integration runs; xp arrays go into the kernel
    xp = np if _host else cp
    if _host:
        ic, time, timestart, output_times = (
            cp.asnumpy(a) if isinstance(a, cp.ndarray) else a
            for a in (ic, time, timestart, output_times))
    from ._potential import _GPUPotBase

    if not isinstance(potential, _GPUPotBase):
        raise TypeError(
            "orbit(): potential must be a PotentialGPU object, got "
            f"{type(potential).__name__}. For an agama.Potential use agama.orbit.")
    key = str(method).lower()
    if key not in _METHODS:
        hint = (" Agama's 'hermite' needs the Hessian inside the kernel and only "
                "holds for static potentials; it is not implemented.") if key == "hermite" else ""
        raise ValueError(f"Unknown method {method!r}; use 'dprkn8' or 'dop853'.{hint}")
    try:
        accuracy, Omega = float(accuracy), float(Omega)
    except (TypeError, ValueError):
        raise TypeError("accuracy and Omega must be numbers.") from None
    if not 0.0 < accuracy < 1.0:
        raise ValueError("accuracy is a relative tolerance: it must be between 0 and 1.")
    if not np.isfinite(Omega):
        raise ValueError("Omega must be finite.")
    if isinstance(trajsize, bool) or not isinstance(trajsize, (int, np.integer)):
        raise TypeError("trajsize must be one integer (the same for all orbits).")
    if trajsize == 0:
        raise NotImplementedError(
            "trajsize=0 (output at every integrator step) is not implemented; "
            "ask for a fixed number of points.")
    if trajsize < 0:
        raise ValueError("trajsize must be positive.")
    if (isinstance(maxNumSteps, bool) or not np.isscalar(maxNumSteps)
            or not np.isfinite(maxNumSteps) or maxNumSteps != int(maxNumSteps)):
        raise ValueError("maxNumSteps must be a whole number.")
    if int(maxNumSteps) <= 0:
        raise ValueError("maxNumSteps must be positive.")
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError("dtype must be float64 or float32.")
    tout = None
    if output_times is not None:
        if trajsize != 1:
            raise ValueError("Give trajsize or output_times, not both.")
        if np.iscomplexobj(output_times):
            raise TypeError("output_times must be real.")
        tout = xp.ascontiguousarray(xp.asarray(output_times, dtype=xp.float64))
        if tout.ndim != 1 or tout.size == 0:
            raise ValueError("output_times must be a 1-D array of at least one time "
                             "(the same for all orbits).")
        if not bool(xp.isfinite(tout).all()) or not bool((tout[1:] > tout[:-1]).all()):
            raise ValueError("output_times must be finite and strictly increasing.")

    on_gpu = isinstance(ic, cp.ndarray)
    if np.iscomplexobj(ic):
        raise TypeError("ic must be real.")
    ic_d = xp.asarray(ic, dtype=xp.float64)
    single = ic_d.ndim == 1
    if not ((ic_d.ndim == 1 and ic_d.shape[0] == 6) or (ic_d.ndim == 2 and ic_d.shape[1] == 6)):
        raise ValueError("ic must be an array of 6 numbers or of shape (N, 6).")
    ic_d = ic_d.reshape(-1, 6)
    n = ic_d.shape[0]

    def per_orbit(v, name):
        a = xp.asarray(v, dtype=xp.float64)
        if a.ndim == 0:
            return xp.full(n, float(a), dtype=xp.float64)
        if a.shape != (n,):
            raise ValueError(f"{name} must be a scalar or have one value per orbit ({n}).")
        return a

    T = per_orbit(time, "time")
    t0 = per_orbit(timestart, "timestart")
    if not bool((xp.isfinite(T) & xp.isfinite(t0)).all()):
        raise ValueError("time and timestart must be finite.")
    S = int(trajsize) if tout is None else int(tout.size)

    info = dict(status=np.zeros(n, np.int32), nsteps=np.zeros(n, np.int32),
                nevals=np.zeros(n, np.int32), n_breaks=0)
    # before anything is returned: a potential orbit() cannot integrate in is
    # an error whatever the number of orbits
    tab = _Tables(potential, host=_host) if _tables is None else _tables
    if tab.host != _host:
        raise ValueError("_tables were built for the other device.")
    info["n_breaks"] = tab.n_breaks
    if n == 0:
        out_xp = cp if on_gpu else np
        times = out_xp.empty((0, S), dtype=np.float64)
        traj = out_xp.empty((0, S, 6), dtype=out_dtype)
        if tout is not None:
            times = tout if on_gpu else cp.asnumpy(tout)
        return times, traj, info

    for kind, names in tab.f32_leaves.items():
        floor = _F32_FLOOR[kind][key]
        if names and accuracy < floor:
            warnings.warn(
                f"orbit(): accuracy={accuracy:g} is tighter than the rounding noise of "
                f"the precision='float32' components ({', '.join(sorted(names))}) allows "
                f"with method='{key}'. Below accuracy~{floor:g} the orbits get no more "
                "accurate: that noise sets their error. For a tighter accuracy build "
                "those components with precision='float64'.",
                RuntimeWarning, stacklevel=3)

    # The kernel's threads take orbits from a queue.  When there are more
    # orbits than threads, queue the longest first (length ~ number of
    # radians), so that what is left at the end, when threads start to run
    # out of work, is short.  (The one host thread takes them as they come.)
    if _host:
        nthr = n
    else:
        nthr = _n_threads(n) if _threads is None else max(1, min(n, int(_threads)))
    order = None
    if _sort and n > nthr:
        r2 = (ic_d[:, :3] ** 2).sum(axis=1)
        v2 = (ic_d[:, 3:] ** 2).sum(axis=1)
        work = cp.abs(T) * cp.sqrt(v2 / cp.maximum(r2, 1e-300))
        order = cp.argsort(-cp.nan_to_num(work, nan=0.0, posinf=1e300))
        ic_d, T, t0 = ic_d[order], T[order], t0[order]
    ic_d = xp.ascontiguousarray(ic_d)
    T, t0 = xp.ascontiguousarray(T), xp.ascontiguousarray(t0)

    out = xp.full((n, S, 6), xp.nan, dtype=out_dtype)
    tfinal = xp.empty(n, dtype=xp.float64)
    status = xp.empty(n, dtype=xp.int32)
    nstep = xp.empty(n, dtype=xp.int32)
    neval = xp.empty(n, dtype=xp.int32)
    queue = xp.zeros(1, dtype=xp.int32)
    _launch(_METHODS[key], nthr, (ic_d, t0, T) + tab.args() + (
        np.float64(Omega), tab.d_breaks, np.int32(tab.n_breaks if _breaks else 0),
        np.int32(bool(tab.jumps and _breaks)), np.float64(accuracy), np.int32(min(int(maxNumSteps), 2**31 - 1)),
        np.int32(S), tout if tout is not None else tfinal,
        np.int32(0 if tout is None else S),
        np.int32(out_dtype == np.dtype(np.float32)), out,
        tfinal, status, nstep, neval, queue, np.int32(n)), _host)

    if tout is not None:
        times = None                        # the shared times, set below
    elif S > 1:
        # the first sample is the initial condition, also for an orbit that
        # fails on its first step
        out[:, 0] = xp.where(xp.isnan(out[:, 0]), ic_d.astype(out_dtype), out[:, 0])
        # the output grid of agama.orbit: t0 +- k |T| / (S-1)
        k = xp.arange(S, dtype=xp.float64)
        times = t0[:, None] + (T / (S - 1))[:, None] * k[None, :]
        # samples an unfinished orbit never reached are NaN, as is their time
        times = xp.where(xp.isnan(out[:, :, 0].astype(xp.float64)), xp.nan, times)
    else:
        times = tfinal[:, None]             # where the orbit actually stopped

    if order is not None:
        inv = cp.empty_like(order)
        inv[order] = cp.arange(n)
        out = out[inv]
        if times is not None:
            times = times[inv]
        status, nstep, neval = status[inv], nstep[inv], neval[inv]
    if tout is not None:
        times = tout

    info.update(status=cp.asnumpy(status), nsteps=cp.asnumpy(nstep),
                nevals=cp.asnumpy(neval))
    nbad = int((info["status"] != 0).sum())
    if nbad:
        nmax = int((info["status"] == 1).sum())
        warnings.warn(
            f"orbit(): {nbad} of {n} orbits did not reach their end time "
            f"({nmax} hit maxNumSteps, {nbad - nmax} had the step size collapse or "
            "become non-finite). "
            + ("Their times give where they stopped." if S == 1 and tout is None
               else "The samples they did not reach are NaN."),
            RuntimeWarning, stacklevel=3)

    if not on_gpu:
        times, out = cp.asnumpy(times), cp.asnumpy(out)
    if single:
        out = out[0]
        if tout is None:
            times = times[0]
    return times, out, info


def orbit(potential, ic, time, timestart=0.0, trajsize=1, accuracy=1e-8,
          Omega=0.0, method="dprkn8", maxNumSteps=100_000_000, dtype=np.float64,
          output_times=None):
    """
    Integrate orbits on the GPU in a :func:`PotentialGPU`.

    The GPU counterpart of ``agama.orbit`` for the arguments below: one GPU
    thread per orbit, each with its own start time, duration and adaptive
    steps, and the potential evaluated inside the kernel.

    Parameters
    ----------
    potential : PotentialGPU object
        Any combination of Multipole, CylSpline, analytic models, Spheroid and
        UniformAcceleration under Composite (``+``), Evolving, and the
        ``center=`` / ``scale=`` / ``orientation=`` / ``rotation=`` modifiers.
        Each component keeps the ``precision`` it was built with.
    ic : array, shape (6,) or (N, 6)
        Initial positions and velocities ``[x, y, z, vx, vy, vz]``.
    time : float or (N,) array
        Integration time of each orbit; negative integrates backwards.
    timestart : float or (N,) array, default 0
        Start time of each orbit.  The orbit ends at ``timestart + time``.
    trajsize : int, default 1
        Number of output points per orbit, at regular intervals
        ``|time| / (trajsize - 1)``: the first is the initial condition and
        the last is the end of the orbit.  ``1`` returns the final state only.
        (``agama.orbit`` returns no trajectory unless ``trajsize`` is given;
        here the final state is the default.)
    accuracy : float, default 1e-8
        Relative accuracy of the integrator, as in ``agama.orbit``.
    Omega : float, default 0
        Pattern speed of a frame rotating about z in which the potential is
        stationary.  ``ic`` and the output are in that frame (positions and
        inertial velocities along the rotating axes, as in Agama).
    method : {'dprkn8', 'dop853'}, default 'dprkn8'
        ``'dprkn8'``: 8th-order Runge-Kutta-Nystrom, 8 force evaluations per
        step.  ``'dop853'``: 8th-order Runge-Kutta, 12 per step.  Both are
        ports of Agama's steppers.  Note Agama's own default is ``'dop853'``.
    maxNumSteps : int, default 1e8
        Limit on the number of steps of each orbit.
    dtype : float64 or float32, default float64
        Type of the returned trajectories.  The integration is always in
        double precision.  (``agama.orbit`` defaults to float32.)
    output_times : (S,) array, optional
        Absolute times at which every orbit is sampled, strictly increasing
        and the same for all orbits, instead of the ``trajsize`` regular grid
        of each orbit's own time span.  An orbit is sampled at the times
        within ``[timestart, timestart + time]`` (ends included) and is NaN at
        the others: this is what evaluating the ``dtype=object``
        interpolators of ``agama.orbit`` at common times gives.  Use it for
        snapshots of orbits that start at different times (a stream whose
        particles are released one after another).

    Returns
    -------
    times : array, shape (N, trajsize); (trajsize,) for a single orbit.
        With ``output_times``: that array, shape (S,).
    trajectories : array, shape (N, trajsize, 6); (trajsize, 6) for a single orbit
        NumPy arrays, or CuPy arrays when ``ic`` is a CuPy array.  With
        ``output_times`` the shape is (N, S, 6), or (S, 6).

    Notes
    -----
    Orbits that do not reach their end time (``maxNumSteps``, or a step size
    that collapses) raise a ``RuntimeWarning``.  With ``trajsize=1`` their
    time is where they stopped; otherwise the samples they did not reach, and
    the times of those samples, are NaN (with ``output_times`` the samples
    only: the times are the ones given).

    All orbits are integrated in one kernel launch, which cannot be
    interrupted (Ctrl-C takes effect when it returns).  ``maxNumSteps`` is the
    only limit on its duration: lower it when trying out a potential or
    initial conditions that may send orbits somewhere the steps become tiny.

    Not available here: ``trajsize=0`` (output at every step), per-orbit
    ``trajsize``, ``dtype=object`` interpolators (``output_times`` covers
    sampling at common times), ``der``, ``lyapunov``, ``targets`` and the
    ``'hermite'`` method.

    Examples
    --------
    >>> pot = PotentialGPU(type='NFW', mass=1e12, scaleRadius=20) \\
    ...     + PotentialGPU(type='MiyamotoNagai', mass=5e10, scaleRadius=3, scaleHeight=0.3)
    >>> times, traj = orbit(pot, ic, time=3.0, trajsize=200)      # (N, 200), (N, 200, 6)
    >>> _, xv = orbit(pot, ic, time=-t_release, timestart=0.0)    # per-orbit times; xv is (N, 1, 6)
    """
    times, traj, _ = _orbit_impl(potential, ic, time, timestart, trajsize, accuracy,
                                 Omega, method, maxNumSteps, dtype, output_times)
    return times, traj
