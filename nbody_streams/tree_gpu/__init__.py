"""
nbody_streams.tree_gpu
======================
GPU Barnes-Hut tree code for N-body gravity (O(N log N) force evaluation).

`pip install` builds the shared library when nvcc is available; rebuild it
with::

    nbody-build-tree

Public API
----------
tree_gravity_gpu
    One-shot force + potential computation.  Allocates/frees a tree per call.
    Use for single evaluations or when N changes between calls.

TreeGPU
    Pre-allocated tree handle for time-stepping loops.  Saves ~27 ms of
    GPU malloc/free overhead per step.  Must be closed explicitly or used
    as a context manager.

cuda_alive
    Lightweight CUDA context health check (reads thread-local error flag via
    cudaGetLastError; no synchronisation).

run_nbody_gpu_tree
    KDK leapfrog integrator using the GPU tree code.  Matches the signature
    of ``run_nbody_gpu`` (direct-sum), with ``theta`` / tree-specific params
    replacing ``precision`` / ``kernel``.  Includes a watchdog thread that
    raises KeyboardInterrupt if a CUDA kernel deadlocks.

Notes
-----
All force evaluations inside the tree code operate in **float32**.
``run_nbody_gpu_tree`` integrates positions and velocities in float64 and
hands the tree positions relative to the current density peak, so float32
precision is not limited by the distance from the origin.  Energy
diagnostics are computed in float64.

The softening convention matches nbody_streams direct-sum:
    direct:  ``eps2_ij = max(eps_i^2, eps_j^2)``
    approx:  ``eps2_ij = max(eps_i^2, eps_cell^2)``
``eps_cell`` is the mass-weighted mean of eps^2 over the cell's particles,
``eps_cell^2 = <eps^2>`` (``cell_softening="mean"``, default), or their
largest softening (``cell_softening="max"``).  The two are identical for
uniform softening and differ only for cells that mix softenings.
"""

try:
    from ._force import (tree_gravity_gpu, TreeGPU, cuda_alive, G_DEFAULT,
                         set_memory_fraction, get_memory_fraction)
    from .run_gpu_tree import run_nbody_gpu_tree
    __all__ = ["tree_gravity_gpu", "TreeGPU", "cuda_alive", "G_DEFAULT",
               "run_nbody_gpu_tree", "set_memory_fraction", "get_memory_fraction"]
except OSError as _e:
    raise ImportError(
        "nbody_streams.tree_gpu: could not load libtreeGPU.so. "
        "Build it with:\n\n"
        "    nbody-build-tree\n\n"
        "(needs nvcc from CUDA 12+ in PATH; or run make in the tree_gpu/ directory).\n\n"
        f"Original error: {_e}"
    ) from _e
