"""
_orbit_host.py
~~~~~~~~~~~~~~
The orbit kernel of ``_orbit.py`` compiled for the CPU.

``orbit()`` gives every orbit a GPU thread, and one GPU thread is slow: an
orbit that takes it a second or more takes one CPU core a few milliseconds.
With thousands of orbits per call that does not matter.  With one it is the
whole cost, and a stream needs such orbits (its progenitor, a perturber)
before its particles can start.

So the same source (``_orbit._kernel_source``) is also compiled by the host
C++ compiler, behind a few lines that define CUDA's keywords away, and loaded
with ctypes.  The potential is the same ``PotentialGPU``: ``_Tables(pot,
host=True)`` describes it with host copies of the leaves' device arrays
(:func:`host_array`), which are made once per array and live as long as it.
``_orbit_impl(..., _host=True)`` then runs the orbits one after the other on
the calling thread.

The two builds are not identical to the last bit (the compilers fuse and
round differently): forces agree to rounding in double precision and to
~1e-7 for ``precision='float32'`` components, orbits to well within the
accuracy asked for.

The library is built on first use (about 2 s) and kept in
``$NBODY_STREAMS_CACHE``, else ``$XDG_CACHE_HOME/nbody_streams``, else
``~/.cache/nbody_streams``, under a name made of the source, the compiler
flags and the compiler version.  The compiler is ``$CXX``, else ``g++``.

Private: not part of the public API.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import warnings
import weakref
from pathlib import Path

import numpy as np

from ._cupy import cp
from ._orbit import _kernel_source, _orbit_impl

# CUDA's keywords and built-ins, for a host compiler.
_SHIM = r"""
#include <cmath>
#include <cstddef>
#define __device__
#define __global__
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)
#define __constant__ static const
template <typename T> static inline T __ldg(const T* p) { return *p; }
// a product rounded on its own, never fused into the sum it is part of
static inline double __dmul_rn(double a, double b) { volatile double r = a * b; return r; }
// the queue of orbits has one taker
static inline int atomicAdd(int* q, int v) { const int o = *q; *q += v; return o; }
// "thread" 0 of "block" blockIdx.x: the launch wrappers see one point at a time
struct HostIdx { unsigned x, y, z; };
static thread_local HostIdx blockIdx = {0, 0, 0};
static const HostIdx blockDim = {1, 1, 1}, threadIdx = {0, 0, 0};
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline double min(double a, double b) { return fmin(a, b); }
static inline double max(double a, double b) { return fmax(a, b); }
static inline float min(float a, float b) { return fminf(a, b); }
static inline float max(float a, float b) { return fmaxf(a, b); }
"""

# orbit_probe evaluates the point its thread index names: call it per point.
_TAIL = r"""
extern "C" void host_probe(
    const double* xyz, const double* tt,
    const int* nodes, const double* dpool, const int* ipool,
    const orb_u64* ppool, const int* splines, int root, int want_phi,
    double* phi, double* force, int N)
{
    for (int i = 0; i < N; ++i) {
        blockIdx.x = (unsigned)i;
        orbit_probe(xyz, tt, nodes, dpool, ipool, ppool, splines, root, want_phi,
                    phi, force, N);
    }
    blockIdx.x = 0;
}
"""
_ENTRY = {"orbit_probe": "host_probe"}          # kernel name -> host entry point

_LIB = None         # the loaded library, or the exception that kept it from loading


# ---------------------------------------------------------------------------
# Build and load
# ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    d = os.environ.get("NBODY_STREAMS_CACHE")
    if d:
        return Path(d)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nbody_streams"


def _flags() -> list:
    flags = ["-O2", "-std=c++14", "-shared", "-fPIC"]
    # The kernel calls fma(): without the instruction that is a library call
    # and the orbits take twice as long.  Not -march=native: the cache may be
    # in a home directory shared by machines with different CPUs, and a
    # library built for another one dies of an illegal instruction.  The
    # flags are part of the library's name instead.
    if platform.machine() in ("x86_64", "AMD64"):
        try:
            cpu = Path("/proc/cpuinfo").read_text()
        except OSError:
            cpu = ""
        if re.search(r"^flags\s*:.*\bfma\b", cpu, re.M):
            flags.append("-mfma")
    return flags


def _sha(text: str, n: int) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def _build() -> ctypes.CDLL:
    """Compile the kernel for the host, or load the library a previous call
    (of this or another process) left in the cache."""
    source = _SHIM + _kernel_source() + _TAIL
    flags = _flags()
    stem = "orbit_host_" + _sha("\0".join([source, platform.machine(), *flags]), 16)
    cache = _cache_dir()
    cmd = shlex.split(os.environ.get("CXX", "")) or ["g++"]
    if shutil.which(cmd[0]) is None:
        # a node without a compiler can use what a node with one has built
        built = sorted(cache.glob(stem + "_*.so"))
        if built:
            return ctypes.CDLL(str(built[0]))
        raise RuntimeError(f"C++ compiler {cmd[0]!r} not found (set CXX to choose one)")
    version = subprocess.run(cmd + ["--version"], capture_output=True, text=True).stdout
    lib = cache / f"{stem}_{_sha(version, 8)}.so"
    if not lib.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            src, out = Path(tmp) / "orbit_host.cpp", Path(tmp) / lib.name
            src.write_text(source)
            run = subprocess.run(cmd + flags + [str(src), "-o", str(out)],
                                 capture_output=True, text=True)
            if run.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd + flags)} failed:\n{run.stderr.strip()[:1000]}")
            # in one step: another process sees a whole library or none
            os.replace(out, lib)
    return ctypes.CDLL(str(lib))


def library():
    """The host library, or ``None`` when it cannot be built here (no
    compiler, a failed build): a warning says why, once, and callers use the
    GPU for these orbits as well."""
    global _LIB
    if _LIB is None:
        try:
            _LIB = _build()
        except Exception as exc:                # whatever keeps it from loading
            _LIB = exc
            warnings.warn(
                "The CPU build of the orbit kernel is not available, so single orbits "
                "(a stream's progenitor, a perturber) run on a GPU thread, which is "
                f"slower: {exc}", RuntimeWarning, stacklevel=2)
    return None if isinstance(_LIB, Exception) else _LIB


def launch(name: str, args) -> None:
    """Call kernel *name* with the arguments of its GPU launch: NumPy arrays
    go in as pointers, NumPy scalars as ``int`` / ``double``."""
    lib = library()
    if lib is None:
        raise RuntimeError(f"The CPU build of the orbit kernel is not available: {_LIB}")
    fn = getattr(lib, _ENTRY.get(name, name))
    fn.restype = None
    fn(*[a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
         else ctypes.c_double(a) if isinstance(a, np.floating) else ctypes.c_int(a)
         for a in args])


# ---------------------------------------------------------------------------
# Host copies of device arrays
# ---------------------------------------------------------------------------

# id(device array) -> (weak reference to it, its host copy).  One copy per
# array, not per potential: composites are rebuilt around the same leaves all
# the time (every stream wraps its host in a new one).  An entry goes when its
# device array does, so a copy can neither outlive its array nor be handed to
# another array that got the same id().  The arrays of a potential are not
# written to after it is built, so the copies stay true.
_HOST_COPIES: dict = {}


def host_array(a) -> np.ndarray:
    """Host copy of device array *a*, made on first use and kept while *a*
    lives.  A NumPy array is returned as it is."""
    if not isinstance(a, cp.ndarray):
        return np.ascontiguousarray(a)
    key = id(a)
    hit = _HOST_COPIES.get(key)
    if hit is None or hit[0]() is not a:
        hit = _HOST_COPIES[key] = (
            weakref.ref(a, lambda _, key=key, copies=_HOST_COPIES: copies.pop(key, None)),
            np.ascontiguousarray(cp.asnumpy(a)))
    return hit[1]


# ---------------------------------------------------------------------------
# Orbits
# ---------------------------------------------------------------------------

def orbit(potential, ic, time, timestart=0.0, trajsize=1, accuracy=1e-8, **kwargs):
    """``_orbit_impl`` on one CPU thread: same arguments, same
    ``(times, trajectories, info)``, NumPy arrays."""
    return _orbit_impl(potential, ic, time, timestart, trajsize, accuracy,
                       _host=True, **kwargs)
