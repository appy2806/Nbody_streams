#!/usr/bin/env python3
"""
nbody_streams.run

GPU-accelerated N-body simulation with leapfrog (KDK) integration.

Provides high-performance N-body integration using CUDA-accelerated direct summation
for self-gravity, with optional external time-evolving potentials via Agama.

Requirements
------------
- nbody_forces_gpu module (for GPU self-gravity)
- CuPy (for GPU integration)
- Agama (optional, for external potentials)
- NumPy

Author: Arpit Arora
Date: Sept 2025
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import Literal
import warnings
import time as pytime
import h5py # For HDF5 snapshot output (if needed)

try:
    from .fields import (
        compute_nbody_forces_gpu, compute_nbody_forces_cpu,
        compute_nbody_potential_gpu, compute_nbody_potential_cpu,
        _direct_forces_gpu_soa, KERNEL_MAP,
    )
    from .nbody_io import _save_snapshot, _save_restart, _load_restart, _update_snapshot_times, _IOClock
    from .species import Species
except ImportError as e:
    print(e)
    from fields import (
        compute_nbody_forces_gpu, compute_nbody_forces_cpu,
        compute_nbody_potential_gpu, compute_nbody_potential_cpu,
        _direct_forces_gpu_soa, KERNEL_MAP,
    )
    from nbody_io import _save_snapshot, _save_restart, _load_restart, _update_snapshot_times, _IOClock
    from species import Species

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

# Fused leapfrog updates for run_nbody_gpu.  Each replaces two or three CuPy
# passes and their temporaries; positions, velocities and the total
# acceleration stay float64 and are updated in place.
if CUPY_AVAILABLE:
    # first half kick + drift
    _gpu_kick_drift = cp.ElementwiseKernel(
        "float64 a, float64 h, float64 dt", "float64 v, float64 x",
        "v += h * a; x += dt * v;", "direct_kick_drift")
    # total acceleration = self-gravity (ax, ay, az in the force precision)
    # + external (float64, (N,3)); then, if kick, the second half kick
    _gpu_close_ext = cp.ElementwiseKernel(
        "T ax, T ay, T az, raw float64 ext, float64 h, int32 kick",
        "raw float64 acc, raw float64 vel",
        """
        const double a0 = (double)ax + ext[3*i];
        const double a1 = (double)ay + ext[3*i + 1];
        const double a2 = (double)az + ext[3*i + 2];
        acc[3*i] = a0; acc[3*i + 1] = a1; acc[3*i + 2] = a2;
        if (kick) { vel[3*i] += h * a0; vel[3*i + 1] += h * a1; vel[3*i + 2] += h * a2; }
        """, "direct_close_ext")
    _gpu_close_self = cp.ElementwiseKernel(
        "T ax, T ay, T az, float64 h, int32 kick",
        "raw float64 acc, raw float64 vel",
        """
        const double a0 = (double)ax, a1 = (double)ay, a2 = (double)az;
        acc[3*i] = a0; acc[3*i + 1] = a1; acc[3*i + 2] = a2;
        if (kick) { vel[3*i] += h * a0; vel[3*i + 1] += h * a1; vel[3*i + 2] += h * a2; }
        """, "direct_close_self")
    warnings.warn("CuPy not available. GPU acceleration disabled.", ImportWarning)

try:
    import agama
    AGAMA_AVAILABLE = True
    # Default units set to Msol, kpc, km/s. Time is in kpc/(kms/s)
    agama.setUnits(mass=1, length=1, velocity=1) 
except ImportError:
    AGAMA_AVAILABLE = False

try:
    import pyfalcon
    HAS_FALCON = True
except ImportError:
    HAS_FALCON = False
    warnings.warn("pyfalcon not available. Tree code is disabled. Please use a limited number of particles.", ImportWarning)

try:
    # Plain tqdm (not tqdm.auto): the auto backend picks a notebook widget that
    # often renders nothing on JupyterHub-over-browser sessions. The terminal
    # bar works reliably everywhere.
    from tqdm import trange as _trange, tqdm as _tqdm_cls
    _TQDM_OK = True
except ImportError:
    _TQDM_OK = False

# ============================================================================
# CONSTANTS AND TYPE DEFINITIONS
# ============================================================================

# Default gravitational constant (kpc, km/s, Msun units)
G_DEFAULT = 4.300917270069976e-06 # double precision value for accuracy, but we will use float32 in GPU kernel for performance
# Kernel type mapping
KERNEL_TYPES = Literal['newtonian', 'plummer', 'dehnen_k1', 'dehnen_k2', 'spline']
 
# Define this once at the top of your function or module
if CUPY_AVAILABLE:
    _PRECISION_MAP = {
        'float64': (cp.float64, np.float64),
        'float32': (cp.float32, np.float32),
        'float32_kahan': (cp.float32, np.float32),  # Same storage as float32!
    }
else:
    _PRECISION_MAP = {
        'float64': (None, np.float64),
        'float32': (None, np.float32),
        'float32_kahan': (None, np.float32),
    }
NBODY_UNITS = {
    'kpc': 1.0, # length unit
    'Msun': 1.0, # mass unit
    'kpc / (km/s)': 1.0, # time unit (derived from length and velocity) 
    'km/s': 1, # velocity unit
    'G': G_DEFAULT, # gravitational constant in these units
}

# ============================================================================
# INTERNAL I/O FUNCTIONS
# ============================================================================

# ==========================================================================
# ACCELERATION COMPUTATION FUNCTIONS
# ==========================================================================


def _check_finite(xv, step, time):
    """Stop a run whose particles went NaN/inf instead of writing NaN snapshots.
    Checked where a snapshot is already on the host, so it adds no GPU sync."""
    bad = ~np.isfinite(xv).all(axis=1)
    if bad.any():
        raise FloatingPointError(
            f"non-finite positions/velocities for {int(bad.sum())} particles at "
            f"step {step}, t={time:.6e}; check the initial conditions, dt and "
            "the external potential")

def _is_gpu_potential(pot) -> bool:
    """Return True when *pot* is a PotentialGPU family object (stays on GPU)."""
    try:
        from .agama_helper._potential import _GPUPotBase
        return isinstance(pot, _GPUPotBase)
    except ImportError:
        return False


def _compute_accelerations_tree(
    pos_cpu: np.ndarray,
    mass: np.ndarray,
    softening: float | np.ndarray,
    theta: float,
    kernel: int,
    G: float,
    external_potential: agama.Potential | None,
    time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute accelerations using tree algorithm (pyfalcon).

    Parameters
    ----------
    pos_cpu : np.ndarray
        Particle positions, shape (N, 3).
    mass : np.ndarray
        Particle masses, shape (N,).
    softening : float | np.ndarray
        Softening length(s).
    theta : float
        Opening angle for tree algorithm.
    kernel : int
        Kernel type for pyfalcon.
    G : float
        Gravitational constant.
    external_potential : agama.Potential | None
        External time-dependent potential.
    time : float
        Current simulation time.

    Returns
    -------
    acc : np.ndarray, shape (N, 3)
        Total accelerations.
    phi : np.ndarray, shape (N,)
        Gravitational potential per particle (self-gravity only).
        Available for free from falcON -- useful for energy diagnostics.
    """
    # Self-gravity from pyfalcon tree — phi returned at no extra cost
    acc, phi = pyfalcon.gravity(
        pos_cpu,
        G * mass,
        eps=softening,
        theta=theta,
        kernel=kernel,
    )

    # Add external potential if provided
    if external_potential is not None:
        acc += external_potential.force(pos_cpu, t=time)

    return acc, phi

def _compute_accelerations_cpu(
    pos_cpu: np.ndarray,
    mass: np.ndarray,
    softening: float | np.ndarray,
    G: float,
    kernel_type: str,
    nthreads: int | None,
    external_potential: agama.Potential | None,
    time: float,
) -> np.ndarray:
    """
    Compute accelerations using direct O(N^2) pairwise summation.
    
    Parameters
    ----------
    positions : np.ndarray
        Particle positions, shape (N, 3).
    masses : np.ndarray
        Particle masses, shape (N,).
    softening : float | np.ndarray
        Softening length(s).
    G : float
        Gravitational constant.
    kernel_type : str
        Kernel type ('newtonian', 'plummer', 'spline', 'dehnen_k1', 'dehnen_k2').
    nthreads : int | None
        Number of threads for parallelization.
    external_potential : agama.Potential | None
        External time-dependent potential.
    time : float
        Current simulation time.
    
    Returns
    -------
    np.ndarray
        Total accelerations, shape (N, 3).
    """
    # Self-gravity from direct summation
    acc = compute_nbody_forces_cpu(
        pos=pos_cpu,
        mass=mass,
        softening=softening,
        G=G,
        kernel=kernel_type,
        nthreads=nthreads,
    )
    
    # Add external potential if provided
    if external_potential is not None:
        acc += external_potential.force(pos_cpu, t=time)
    return acc

# ===========================================================================
# PUBLIC API FUNCTIONS
# ===========================================================================

def run_nbody_gpu(
    phase_space: np.ndarray,
    masses: np.ndarray,
    time_start: float,
    time_end: float,
    dt: float,
    softening: float | np.ndarray,
    G: float = G_DEFAULT,
    precision: Literal['float32', 'float64', 'float32_kahan'] = 'float32_kahan',
    kernel: Literal['newtonian', 'plummer', 'dehnen_k1', 'dehnen_k2', 'spline'] = 'spline',
    external_potential: 'agama.Potential | None' = None,
    external_update_interval: int = 1,
    force_extra: 'Callable | None' = None,
    output_dir: str = "./output",
    save_snapshots: bool = True,
    snapshots: int = 10,
    num_files_to_write: int = 1,
    restart_interval: int | None = 1000,
    continue_run: bool = False,
    overwrite: bool = False,
    verbose: bool = True,
    debug_energy: bool = False,
    species: list[Species] | None = None,
) -> np.ndarray:
    """
    Run GPU-accelerated N-body simulation with leapfrog (KDK) integration.
    
    Uses CUDA for self-gravity computation and CuPy for integration on GPU.
    Positions and velocities maintained in double precision (float64), while
    force calculations use single precision (float32) for speed.
    
    Parameters
    ----------
    phase_space : np.ndarray, shape (N, 6)
        Initial conditions [x, y, z, vx, vy, vz] in double precision.
    masses : np.ndarray, shape (N,)
        Particle masses (will be converted to float32 for force calculation).
    time_start : float
        Start time.
    time_end : float
        End time.
    dt : float
        Timestep.
    softening : float | np.ndarray
        Gravitational softening length. Scalar or per-particle array.
    G : float, optional
        Gravitational constant. Default: 4.30092e-6 (kpc, km/s, Msun units).
    precision : {'float32', 'float64', 'float32_kahan'}, optional
        Floating point precision for acceleration computation. Default is 'float32_kahan'.
        'float32_kahan' uses Kahan summation for improved accuracy in float32 mode.
    kernel : str, optional
        Force softening kernel. Options: 'newtonian', 'plummer', 'dehnen_k1',
        'dehnen_k2', 'spline'. Default: 'spline'.
    external_potential : agama.Potential | None, optional
        External time-dependent potential. Default: None.

        .. note:: **Dynamical friction is not included.**
            The external potential is treated as a smooth, fixed background
            field evaluated at each particle position.  There is no back-reaction
            on the host and no granularity-driven scattering, so host-satellite
            dynamical friction is implicitly zero.  This is a safe approximation
            for satellite total masses M_sat < ~1e9 Msun at galactocentric
            distances > 10 kpc (t_df >> t_Hubble).  For M_sat ~ 1e10 Msun
            (LMC-class), consider adding a Chandrasekhar friction term via
            ``force_extra`` (not yet implemented; tracked in the roadmap).

    external_update_interval : int, optional
        Update external forces every N steps (reduces Agama overhead).
        Default: 1 (update every step). Try 5-10 for slowly-varying potentials.
    force_extra : callable or None, optional
        Extra acceleration term added after gravity + external_potential at
        every step.  Signature::

            force_extra(pos, vel, masses, time) -> array_like, shape (N, 3)

        On the GPU path ``pos`` and ``vel`` are **CuPy** arrays (float64,
        device memory); the return value is converted to CuPy via
        ``cp.asarray``, so returning a NumPy array is also accepted (triggers
        a host→device copy).  The user is responsible for choosing the right
        compute path; no automatic CPU/GPU transfer is performed.  Default:
        None.
    output_dir : str, optional
        Output directory. Default: './output'.
    save_snapshots : bool, optional
            If True, saves the phase space (positions and velocities) to disk 
            at intervals defined by the `snapshots` parameter. 
            If False, snapshot I/O is skipped to improve performance, but 
            the final state is still returned and restart files are still 
            generated. Default is True.
    snapshots : int, optional
        Number of snapshots to save (evenly spaced). Default: 10.
    num_files_to_write : int, optional
        Number of snapshot files to write (for load balancing). Default: 1.
    restart_interval : int or None, optional
        Save restart file every N steps and at the end. Default: 1000.
        ``None`` or 0: no restart files.
    continue_run : bool, optional
        Resume from restart file if exists. Default: False.
    verbose : bool, optional
        Print progress information. Default: True.
    
    Returns
    -------
    np.ndarray, shape (N, 6)
        Final phase space coordinates.
    
    Raises
    ------
    ImportError
        If required packages (CuPy, nbody_forces_gpu) not available.
    ValueError
        If input arrays have invalid shapes.
    
    Notes
    -----
    **Integration Scheme:**
    Uses symplectic kick-drift-kick (KDK) leapfrog integrator, which is
    second-order accurate and conserves energy well for Hamiltonian systems.
    
    **GPU Memory Management:**
    - Positions/velocities kept on GPU throughout integration
    - Only transferred to CPU for snapshots and restart files
    - External forces computed on CPU (Agama) and transferred to GPU
    
    **Performance:**
    - Self-gravity: ~3-50ms depending on N (10K-80K particles)
    - External forces: ~10-20ms on 16 CPU cores (if Agama used)
    - KDK operations: ~0.01ms (negligible)
    
    Use `external_update_interval > 1` to reduce overhead if external
    potential changes slowly compared to self-gravity.
    
    **Unit Consistency:**
    Ensure G matches your unit system. Common values:
    - kpc, km/s, Msun: G = 4.30092e-6
    - kpc, Msun, Gyr: G = 4.302e-6
    - N-body units: G = 1.0
    
    Examples
    --------
    Simple self-gravity simulation:
    
    >>> import numpy as np
    >>> N = 10000
    >>> phase_space = np.random.randn(N, 6)
    >>> masses = np.ones(N)
    >>> final = run_nbody_gpu(phase_space, masses, 0.0, 0.1, 1e-4, 
    ...                       softening=0.01, snapshots=10)
    
    With external potential (Agama):
    
    >>> import agama
    >>> agama.setUnits(mass=1, length=1, velocity=1)
    >>> pot = agama.Potential(type='NFW', mass=1e12, scaleRadius=20.0)
    >>> final = run_nbody_gpu(phase_space, masses, 0.0, 0.1, 1e-4,
    ...                       softening=0.01, external_potential=pot,
    ...                       external_update_interval=5)
    
    Resume from crash:
    
    >>> final = run_nbody_gpu(phase_space, masses, 0.0, 0.1, 1e-4,
    ...                       softening=0.01, continue_run=True)
    
    See Also
    --------
    nbody_forces_gpu.compute_nbody_forces_gpu : GPU force computation
    """
    # Validate dependencies
    if not CUPY_AVAILABLE:
        raise ImportError("CuPy required for GPU integration. Install: pip install cupy-cuda13x")
        
    # Validate inputs
    phase_space = np.asarray(phase_space, dtype=np.float64)
    if phase_space.ndim != 2 or phase_space.shape[1] != 6:
        raise ValueError(f"phase_space must be (N, 6), got {phase_space.shape}")
    
    masses = np.asarray(masses, dtype=np.float32)
    N = phase_space.shape[0]
    
    if masses.shape[0] != N:
        raise ValueError(f"masses must have length N={N}, got {masses.shape[0]}")
    
    # A PotentialGPU host needs no Agama; an agama.Potential cannot exist without it.
    if external_potential is not None and not callable(getattr(external_potential, "force", None)):
        raise TypeError("external_potential must provide a force() method "
                        "(an agama.Potential or a PotentialGPU)")

    output_path = Path(output_dir)

    if save_snapshots and not continue_run:
        existing = sorted(output_path.glob("snapshot*.h5"))
        if existing:
            if overwrite:
                for f in existing:
                    f.unlink()
                if verbose:
                    print(f"Removed {len(existing)} existing snapshot file(s) in '{output_dir}'.")
            else:
                raise FileExistsError(
                    f"Output directory '{output_dir}' already contains snapshot files: "
                    f"{[f.name for f in existing]}. "
                    "Pass overwrite=True to delete them, or continue_run=True to resume."
                )

    start_step = 0
    time = time_start
    snapshot_counter = None

    # Load restart if requested
    if continue_run:
        restart_data = _load_restart(output_path)
        if restart_data is not None:
            xv, time, start_step, saved_snap_counter = restart_data[:4]
            snapshot_counter = int(saved_snap_counter)
            if verbose:
                print(f"✓ Resuming from step {start_step}, time {time:.6e}")
    else:
        xv = phase_space.copy()

    # Build per-snapshot and per-restart kwarg dicts once (avoids repeated if/else)
    _snap_kwargs: dict = dict(
        num_files_to_write=num_files_to_write,
        total_expected_snapshots=snapshots,
    )
    _restart_kwargs: dict = {}
    if species is not None:
        _snap_kwargs["species"] = species
        _snap_kwargs["time_step"] = dt
        _soft_arr = (
            np.full(N, float(softening), dtype=np.float64)
            if np.isscalar(softening)
            else np.asarray(softening, dtype=np.float64)
        )
        _restart_kwargs = dict(
            mass_arr=masses.astype(np.float64),
            softening_arr=_soft_arr,
            species_names=[s.name for s in species],
            species_N=[s.N for s in species],
        )
    else:
        _snap_kwargs["mass_dark"] = float(masses[0])

    # Compute steps reliably (use round to avoid off-by-one)
    total_steps = int(round((time_end - time_start) / dt))
    remaining_steps = total_steps - start_step

    # Compute snapshot steps (evenly spaced from 0 to total_steps)
    if snapshots > 1:
        snapshot_steps = np.round(np.linspace(0, total_steps, snapshots)).astype(int)
    else:
        snapshot_steps = np.array([total_steps], dtype=int)

    # If not resuming from restart, initialize snapshot_counter from start_step
    if snapshot_counter is None:
        snapshot_counter = int(np.searchsorted(snapshot_steps, start_step, side="left"))

    if verbose:
        print("="*80)
        print("GPU N-body Integration")
        print("="*80)
        print(f"Particles: {N:,}")
        if species is not None:
            for s in species:
                print(f"  [{s.name}] N={s.N:,}")
        print(f"Time: {time_start:.3e} -> {time_end:.3e} (dt={dt:.3e})")
        print(f"Steps: {total_steps:,} ({remaining_steps:,} remaining)")
        print(f"Kernel: {kernel}, Softening: {softening if np.isscalar(softening) else 'variable'}")
        print(f"External potential: {'Yes' if external_potential is not None else 'No'}")
        if external_potential is not None:
            print(f"  Update interval: every {external_update_interval} steps")
        print(f"Snapshots: {snapshots} (every ~{total_steps//snapshots:,} steps)")
        print(f"Restart files: every {restart_interval} steps" if restart_interval else "Restart files: off")
        print("="*80)

    # Transfer to GPU
    if verbose:
        print("\nTransferring data to GPU...")
        
    # Own C-contiguous copies: the loop updates them in place.
    pos_gpu = cp.array(xv[:, :3], dtype=cp.float64, order="C")
    vel_gpu = cp.array(xv[:, 3:6], dtype=cp.float64, order="C")
    mass_gpu = cp.asarray(masses, dtype=cp.float64)

    # Self-gravity inputs in the force precision, prepared once (not per step)
    prec_key = precision.lower()
    if prec_key not in _PRECISION_MAP:
        raise ValueError(f"Precision must be one of {list(_PRECISION_MAP.keys())}")
    force_dtype = _PRECISION_MAP[prec_key][0]
    mass_force = cp.asarray(masses, dtype=force_dtype)
    soft_force = (cp.full(N, float(softening), dtype=force_dtype) if np.isscalar(softening)
                  else cp.asarray(np.asarray(softening), dtype=force_dtype))
    kernel_id = KERNEL_MAP[kernel.lower()]

    def _accelerations(pos_, t_, step_, cached_):
        """Self-gravity (ax, ay, az) in the force precision, and the external
        acceleration (float64 (N,3) or None), recomputed every
        ``external_update_interval`` steps.  Both backends of
        ``external_potential`` are supported: a PotentialGPU stays on the GPU,
        an agama.Potential gets a CPU round-trip."""
        a_self = _direct_forces_gpu_soa(pos_, mass_force, soft_force, G, prec_key, kernel_id)
        if external_potential is None:
            return a_self, None, None
        if step_ % external_update_interval == 0 or cached_ is None:
            if _is_gpu_potential(external_potential):
                cached_ = cp.asarray(external_potential.force(pos_, t=t_), dtype=cp.float64)
            else:
                cached_ = cp.asarray(external_potential.force(pos_.get(), t=t_), dtype=cp.float64)
        return a_self, cached_, cached_

    def _close(a_self, a_ext, h, kick):
        """acc_gpu = a_self (+ a_ext); with *kick*, vel_gpu += h * acc_gpu."""
        if a_ext is None:
            _gpu_close_self(*a_self, np.float64(h), np.int32(kick), acc_gpu, vel_gpu)
        else:
            _gpu_close_ext(*a_self, cp.ascontiguousarray(a_ext), np.float64(h),
                           np.int32(kick), acc_gpu, vel_gpu)

    # Initial acceleration (with warmup)
    if verbose:
        print("Computing initial forces (compiling CUDA kernel)...")

    acc_gpu = cp.empty((N, 3), dtype=cp.float64)
    a_self, a_ext, cached_external_acc = _accelerations(pos_gpu, time, start_step, None)
    _close(a_self, a_ext, 0.0, False)

    # Energy diagnostics setup
    _mass_f64 = mass_gpu.astype(cp.float64)

    def _energy_gpu(vel_: cp.ndarray, phi_: cp.ndarray) -> tuple[float, float]:
        v2 = cp.sum(vel_ ** 2, axis=1)
        KE = 0.5 * float(cp.sum(_mass_f64 * v2))
        PE = 0.5 * float(cp.sum(_mass_f64 * phi_.astype(cp.float64)))
        return KE, PE

    E_ref = 0.0
    _phi_gpu: cp.ndarray | None = None
    if debug_energy:
        _phi_gpu = compute_nbody_potential_gpu(
            pos_gpu, mass_gpu, softening, G, precision, kernel, return_cupy=True
        )
        KE0, PE0 = _energy_gpu(vel_gpu, _phi_gpu)
        E_ref = KE0 + PE0
        if verbose:
            print(f"  [Energy t=0] KE={KE0:.4e}  PE={PE0:.4e}  E={E_ref:.4e}")

    # Warmup complete, start timing
    if verbose:
        print("\nStarting integration...")

    # Save initial snapshot if requested
    if snapshot_counter < len(snapshot_steps) and snapshot_steps[snapshot_counter] == start_step:
        if save_snapshots:
            xv_cpu = np.hstack([cp.asnumpy(pos_gpu), cp.asnumpy(vel_gpu)])
            _save_snapshot(xv_cpu, snapshot_counter, time, output_path,
                           **_snap_kwargs)
            if verbose:
                print(f"Saved snapshot snap: {snapshot_counter:03d} at step "
                      f"{start_step}, time {time:.6e}...")
            _update_snapshot_times(output_path, snapshot_counter, time)
        snapshot_counter += 1

    # ============================================================================
    # Main integration loop: iterate over the remaining steps (1..remaining_steps)
    # ============================================================================
    t_start = pytime.perf_counter()
    io_clock = _IOClock(sync=cp.cuda.Device().synchronize)   # output wall time
    _report_every = max(1, remaining_steps // 20)

    if _TQDM_OK and verbose:
        _loop   = _trange(1, remaining_steps + 1, desc="N-body simulation", unit="step")
        _vprint = _tqdm_cls.write
    else:
        _loop   = range(1, remaining_steps + 1)
        def _vprint(msg: str) -> None:  # type: ignore[misc]
            print(msg, flush=True)

    for step_i in _loop:
        current_step = start_step + step_i

        # === KDK Leapfrog (all on GPU, fused, in place) ===

        # Kick (half-step) + drift (full-step)
        _gpu_kick_drift(acc_gpu, 0.5 * dt, dt, vel_gpu, pos_gpu)

        # Update time
        time += dt

        # Compute new accelerations
        a_self, a_ext, cached_external_acc = _accelerations(
            pos_gpu, time, current_step, cached_external_acc)

        # Extra non-conservative forces (e.g. dynamical friction).
        # pos_gpu and vel_gpu are CuPy arrays; return may be CuPy or NumPy.
        if force_extra is not None:
            extra = cp.asarray(force_extra(pos_gpu, vel_gpu, masses, time), dtype=cp.float64)
            a_ext = extra if a_ext is None else a_ext + extra

        # acc = self + external; kick (half-step)
        _close(a_self, a_ext, 0.5 * dt, True)

        # === I/O Operations ===
        while snapshot_counter < len(snapshot_steps) and current_step >= snapshot_steps[snapshot_counter]:
            if save_snapshots:
                with io_clock:
                    xv_cpu = np.hstack([cp.asnumpy(pos_gpu), cp.asnumpy(vel_gpu)])
                    _check_finite(xv_cpu, current_step, time)
                    _save_snapshot(xv_cpu, snapshot_counter, time, output_path,
                                   **_snap_kwargs)
                    _update_snapshot_times(output_path, snapshot_counter, time)
                if verbose:
                    _vprint(f"Saved snapshot id={snapshot_counter:03d} at step "
                            f"{current_step}, time {time:.6e}...")
            snapshot_counter += 1

        # Progress update — suppress manual line when tqdm bar is active
        _is_report_step = step_i % _report_every == 0
        if verbose and (not _TQDM_OK or debug_energy) and _is_report_step:
            elapsed = pytime.perf_counter() - t_start - io_clock.total
            rate = step_i / elapsed if elapsed > 0 else 0
            eta = (remaining_steps - step_i) / rate if rate > 0 else 0
            avg_step_time = elapsed / step_i if step_i > 0 else 0
            line = (f"  Step {current_step:>6}/{total_steps} | "
                    f"t={time:.4e} | "
                    f"Snapshots: {snapshot_counter}/{len(snapshot_steps)} | "
                    f"{rate:.1f} steps/s | "
                    f"avg {avg_step_time*1000:.1f}ms/step | "
                    f"ETA {eta:.0f}s")
            if debug_energy and E_ref != 0.0:
                _phi_gpu = compute_nbody_potential_gpu(
                    pos_gpu, mass_gpu, softening, G, precision, kernel, return_cupy=True
                )
                KE, PE = _energy_gpu(vel_gpu, _phi_gpu)
                dE = (KE + PE - E_ref) / abs(E_ref)
                Q  = KE / abs(PE) if PE != 0.0 else float("nan")
                line += f" | Q={Q:.3f}  dE/E={dE:+.2e}"
            if not _TQDM_OK or debug_energy:
                _vprint(line)

        # Save restart file
        if restart_interval and current_step > 0 and (current_step % restart_interval) == 0:
            with io_clock:
                xv_cpu = np.hstack([cp.asnumpy(pos_gpu), cp.asnumpy(vel_gpu)])
                _save_restart(xv_cpu, time, current_step, output_path, snapshot_counter,
                              **_restart_kwargs)
    # =============================================================================
    # End of integration loop
    # =============================================================================

    # Ensure final snapshot saved
    if snapshot_counter < len(snapshot_steps) and snapshot_steps[-1] == total_steps:
        if save_snapshots:
            if verbose:
                print(f"<=Saving final snapshot snap.{snapshot_counter:03d} at "
                      f"step {total_steps}, time {time:.6e}=>")
            with io_clock:
                xv_cpu = np.hstack([cp.asnumpy(pos_gpu), cp.asnumpy(vel_gpu)])
                _save_snapshot(xv_cpu, snapshot_counter, time, output_path,
                               **_snap_kwargs)
                _update_snapshot_times(output_path, snapshot_counter, time)
        snapshot_counter += 1

    # Save final restart
    with io_clock:
        xv_final_cpu = np.hstack([cp.asnumpy(pos_gpu), cp.asnumpy(vel_gpu)])
        if restart_interval:
            _save_restart(xv_final_cpu, time, total_steps, output_path, snapshot_counter,
                          **_restart_kwargs)

    if verbose:
        t_end = pytime.perf_counter()
        total_time = t_end - t_start
        step_time = max(total_time - io_clock.total, 1e-12)   # integration only
        avg_step_time = step_time / remaining_steps if remaining_steps > 0 else 0

        print("\n" + "="*80)
        print("Integration Complete")
        print("="*80)
        print(f"Final time: {time:.6e}")
        print(f"Total wall time: {total_time:.2f} s "
              f"(integration {step_time:.2f} s, output {io_clock.total:.2f} s)")
        print(f"Steps per second: {remaining_steps / step_time:.1f}")
        print(f"Average step time: {avg_step_time*1000:.1f} ms (excluding output)")
        print(f"Snapshots saved: {snapshot_counter}")
        print("="*80)
    
    # Return final state (reuse already-computed array from final restart save)
    return xv_final_cpu

def run_nbody_cpu(
    phase_space: np.ndarray,
    masses: np.ndarray,
    time_start: float,
    time_end: float,
    dt: float,
    softening: float | np.ndarray,
    G: float = 4.302e-6,
    method: str = "direct",
    theta: float = 0.6,
    kernel: int | str | None = None,
    nthreads: int | None = None,
    external_potential: agama.Potential | None = None,
    force_extra: 'Callable | None' = None,
    output_dir: str = "./",
    save_snapshots: bool = True,
    snapshots: int = 1,
    num_files_to_write: int = 1,
    restart_interval: int | None = 1000,
    continue_run: bool = False,
    overwrite: bool = False,
    verbose: bool = True,
    debug_energy: bool = False,
    species: list[Species] | None = None,
) -> np.ndarray:
    """
    Run CPU-NUMBA accelerated N-body simulation with leapfrog (KDK) integration.
    
    Parameters
    ----------
    phase_space : np.ndarray
        Initial phase space coordinates, shape (N, 6) with columns [x, y, z, vx, vy, vz].
    masses : np.ndarray
        Particle masses, shape (N,).
    time_start : float
        Starting time in Gyr | kpc/(km/s).
    time_end : float
        End time in Gyr | kpc/(km/s).
    dt : float
        Time step in Gyr | kpc/(km/s).
    softening : float | np.ndarray
        Gravitational softening length. Can be a single value or array of shape (N,).
    G : float, optional
        Gravitational constant (default: 4.302e-6 kpc^3 / (Msun Gyr^2)).
    method : {'tree', 'direct'}, optional
        Gravity solver method (default: 'tree'):
        - 'tree': Fast tree algorithm via pyfalcon (good for >20K particles)
        - 'direct': Direct O(N^2) pairwise summation (faster for <20K particles)
    theta : float, optional
        Opening angle for tree algorithm (only for method='tree', default: 0.6).
    kernel : int | str | None, optional
        Softening kernel (default ``None``: chosen from ``method``):
        - For method='tree': integer kernel type for pyfalcon (default: 1)
        - For method='direct': string kernel type (default: 'spline')
          Options: 'newtonian', 'plummer', 'spline', 'dehnen_k1', 'dehnen_k2'
    nthreads : int | None, optional
        Number of threads for parallelization (only for method='direct', default: None = auto).
    external_potential : agama.Potential | None, optional
        External time-dependent potential (default: None).

        .. note:: **Dynamical friction is not included.**
            The host is modelled as a smooth background field; there is no
            back-reaction or granularity-driven scattering.  Host-satellite
            dynamical friction is therefore implicitly zero.  Safe for
            M_sat < ~1e9 Msun at r > 10 kpc.  For LMC-class objects
            (M_sat > 1e10 Msun), friction should be added explicitly.

    force_extra : callable or None, optional
        Extra acceleration term added after gravity + external_potential at
        every step.  Signature::

            force_extra(pos, vel, masses, time) -> array_like, shape (N, 3)

        On the CPU path ``pos`` and ``vel`` are NumPy arrays.  Default: None.
    output_dir : str, optional
        Directory for output files (default: "./").
    save_snapshots : bool, optional
            If True, saves the phase space (positions and velocities) to disk 
            at intervals defined by the `snapshots` parameter. 
            If False, snapshot I/O is skipped to improve performance, but 
            the final state is still returned and restart files are still 
            generated. Default is True.
    snapshots : int, optional
        Number of snapshots to save. If 1, only saves final state (default: 1).
    num_files_to_write : int, optional
        Number of snapshot files to write (for load balancing). Default: 1.
    restart_interval : int or None, optional
        Save restart file every N steps and at the end (default: 1000).
        ``None`` or 0: no restart files.
    continue_run : bool, optional
        Continue from restart file if it exists (default: False).
    verbose : bool, optional
        low-key outputs for sanity (default: True).
        
    Returns
    -------
    np.ndarray
        Final phase space coordinates, shape (N, 6).
    
    Notes
    -----
    Uses kick-drift-kick (KDK) leapfrog integration scheme, which is symplectic
    and second-order accurate. Snapshots are saved as 'snap_XXX.nbody' files.
    Restart files are saved as 'restart.npz' for crash recovery.
    
    **Method Selection:**
    - Use 'tree' for large particle counts (>20K). The FMM scales as O(N).
    - Use 'direct' for small particle counts (<20K). Scales as O(N^2) but with 
      better accuracy and faster wall time for small N when parallelized.
    - Direct method requires the 'compute_characteristics_ut' package.
    
    **IMPORTANT - Unit Consistency:**
    The gravitational constant G must be consistent with your unit system. The default
    value assumes:
    - Positions in kpc
    - Velocities in kpc/Gyr
    - Masses in Msun
    - Time in Gyr
    
    Common unit systems and corresponding G values:
    - **kpc, Msun, Gyr:** G = 4.302e-6 kpc^3 / (Msun Gyr^2)  [DEFAULT]
    - **kpc, Msun, Myr:** G = 4.302 kpc^3 / (Msun Myr^2)
    - **kpc, Msun, kpc/(km/s):** G = 4.30092e-6 kpc^3 / (Msun * (kpc/(km/s))^2)
    - **pc, Msun, Myr:** G = 4.302e-3 pc^3 / (Msun Myr^2)
    
    If using an external_potential, ensure it uses the same unit system and G value.
    You can access agama's G value via `agama.G` if needed.
    
    Examples
    --------
    >>> # Simple self-gravity simulation with tree method (default)
    >>> phase_space = np.random.randn(1000, 6)
    >>> masses = np.ones(1000) * 1e5
    >>> final_state = run_nbody(phase_space, masses, 0.0, 0.1, 1e-4, softening=0.01)
    
    >>> # Small system with direct method for better accuracy
    >>> final_state = run_nbody(phase_space, masses, 0.0, 0.1, 1e-4, 
    ...                          softening=0.01, method='direct', 
    ...                          kernel='spline', nthreads=48)
    
    >>> # With external time-evolving potential (matching agama's G)
    >>> pot = agama.Potential(type='Dehnen', mass=1e12, scaleRadius=10.0)
    >>> final_state = run_nbody(phase_space, masses, 0.0, 0.1, 1e-4, 
    ...                          softening=0.01, G=agama.G, 
    ...                          external_potential=pot)
    
    >>> # Different unit system (kpc, Msun, Myr)
    >>> final_state = run_nbody(phase_space, masses, 0.0, 100.0, 0.1, 
    ...                          softening=0.01, G=4.302)
    """
    # Validate method
    if method not in ['tree', 'direct']:
        raise ValueError(f"method must be 'tree' or 'direct', got '{method}'")
    
    if method == 'tree' and not HAS_FALCON:
        raise ImportError(
            "method='tree' requires 'git@github.com:GalacticDynamics-Oxford/pyfalcon.git' package. "
            "Install it or use method='direct' instead."
        )
    
    # Validate and normalise kernel for each method path
    _DIRECT_KERNELS = {'newtonian', 'plummer', 'dehnen_k1', 'dehnen_k2', 'spline'}
    _TREE_KERNEL_MAP = {'plummer': 0, 'dehnen_k1': 1, 'dehnen_k2': 2}

    if kernel is None:
        kernel = 'spline' if method == 'direct' else 1

    if method == 'direct':
        if isinstance(kernel, int):
            raise ValueError(
                f"method='direct' requires a string kernel, got int {kernel!r}. "
                f"Valid options: {sorted(_DIRECT_KERNELS)}"
            )
        if kernel not in _DIRECT_KERNELS:
            raise ValueError(
                f"Unknown kernel {kernel!r} for method='direct'. "
                f"Valid options: {sorted(_DIRECT_KERNELS)}"
            )
    else:  # method == 'tree'
        if isinstance(kernel, str):
            if kernel not in _TREE_KERNEL_MAP:
                raise ValueError(
                    f"Unknown kernel {kernel!r} for method='tree'. "
                    f"Valid string options: {sorted(_TREE_KERNEL_MAP)} "
                    f"or pass an integer (0=plummer, 1=dehnen_k1, 2=dehnen_k2)."
                )
            kernel = _TREE_KERNEL_MAP[kernel]
        elif kernel not in (0, 1, 2):
            raise ValueError(
                f"method='tree' kernel must be 0, 1, or 2, got {kernel!r}."
            )

    N = phase_space.shape[0]
    output_path = Path(output_dir)

    if save_snapshots and not continue_run:
        existing = sorted(output_path.glob("snapshot*.h5"))
        if existing:
            if overwrite:
                for f in existing:
                    f.unlink()
                if verbose:
                    print(f"Removed {len(existing)} existing snapshot file(s) in '{output_dir}'.")
            else:
                raise FileExistsError(
                    f"Output directory '{output_dir}' already contains snapshot files: "
                    f"{[f.name for f in existing]}. "
                    "Pass overwrite=True to delete them, or continue_run=True to resume."
                )

    start_step = 0
    time = time_start
    snapshot_counter = None

    # Load restart if requested
    if continue_run:
        restart_data = _load_restart(output_path)
        if restart_data is not None:
            xv, time, start_step, saved_snap_counter = restart_data[:4]
            snapshot_counter = int(saved_snap_counter)
            if verbose:
                print(f"✓ Resuming from step {start_step}, time {time:.6e}")
    else:
        xv = phase_space.copy()

    # Build per-snapshot and per-restart kwarg dicts once
    _snap_kwargs: dict = dict(
        num_files_to_write=num_files_to_write,
        total_expected_snapshots=snapshots,
    )
    _restart_kwargs: dict = {}
    if species is not None:
        _snap_kwargs["species"] = species
        _snap_kwargs["time_step"] = dt
        _soft_arr = (
            np.full(N, float(softening), dtype=np.float64)
            if np.isscalar(softening)
            else np.asarray(softening, dtype=np.float64)
        )
        _restart_kwargs = dict(
            mass_arr=np.asarray(masses, dtype=np.float64),
            softening_arr=_soft_arr,
            species_names=[s.name for s in species],
            species_N=[s.N for s in species],
        )
    else:
        _snap_kwargs["mass_dark"] = float(masses[0])

    # Compute steps reliably (use round to avoid off-by-one)
    total_steps = int(round((time_end - time_start) / dt))
    remaining_steps = total_steps - start_step

    # Compute snapshot steps (evenly spaced from 0 to total_steps)
    if snapshots > 1:
        snapshot_steps = np.round(np.linspace(0, total_steps, snapshots)).astype(int)
    else:
        snapshot_steps = np.array([total_steps], dtype=int)

    # If not resuming from restart, initialize snapshot_counter from start_step
    if snapshot_counter is None:
        snapshot_counter = int(np.searchsorted(snapshot_steps, start_step, side="left"))

    if verbose:
        print("="*80)
        print("CPU N-body Integration")
        print("="*80)
        print(f"Particles: {N:,}")
        if species is not None:
            for s in species:
                print(f"  [{s.name}] N={s.N:,}")
        print(f"Time: {time_start:.3e} -> {time_end:.3e} (dt={dt:.3e})")
        print(f"Steps: {total_steps:,} ({remaining_steps:,} remaining)")
        print(f"Kernel: {kernel}, Softening: {softening if np.isscalar(softening) else 'variable'}")
        print(f"External potential: {'Yes' if external_potential is not None else 'No'}")
        print(f"Snapshots: {snapshots} (every ~{total_steps//snapshots:,} steps)")
        print(f"Restart files: every {restart_interval} steps" if restart_interval else "Restart files: off")
        print("="*80)
    
    # Initial acceleration (with warmup)
    if verbose:
        print("Computing initial forces (compiling NUMBA kernel)...")

    if method == 'tree':
        if verbose: print(f"Using tree method (theta={theta}, kernel={kernel})")
        acc_cpu, phi_cpu = _compute_accelerations_tree(
            xv[:, :3], masses, softening, theta, kernel, G, external_potential, time
        )
    else:  # method == 'direct'
        if verbose: print(f"Using direct method (kernel={kernel}, nthreads={nthreads})")
        acc_cpu = _compute_accelerations_cpu(
            xv[:, :3], masses, softening, G, kernel, nthreads, external_potential, time
        )
        phi_cpu = (compute_nbody_potential_cpu(xv[:, :3], masses, softening, G, kernel, nthreads)
                   if debug_energy else None)

    # Energy diagnostics setup
    def _energy_cpu(vel_: np.ndarray, phi_: np.ndarray) -> tuple[float, float]:
        v2 = np.sum(vel_ ** 2, axis=1)
        KE = 0.5 * np.dot(masses, v2)
        PE = 0.5 * np.dot(masses, phi_)
        return KE, PE

    E_ref = 0.0
    if debug_energy and phi_cpu is not None:
        KE0, PE0 = _energy_cpu(xv[:, 3:6], phi_cpu)
        E_ref = KE0 + PE0
        if verbose:
            print(f"  [Energy t=0] KE={KE0:.4e}  PE={PE0:.4e}  E={E_ref:.4e}")

    # Warmup complete, start timing
    if verbose:
        print("\nStarting integration...")

    # Save initial snapshot if requested
    if snapshot_counter < len(snapshot_steps) and snapshot_steps[snapshot_counter] == start_step:
        if save_snapshots:
            _save_snapshot(xv, snapshot_counter, time, output_path, **_snap_kwargs)
            _update_snapshot_times(output_path, snapshot_counter, time)
            if verbose:
                print(f"Saved snapshot snap: {snapshot_counter:03d} at step "
                      f"{start_step}, time {time:.6e}...")
        snapshot_counter += 1

    # ============================================================================
    # Main integration loop: iterate over the remaining steps (1..remaining_steps)
    # ============================================================================
    t_start = pytime.perf_counter()
    io_clock = _IOClock()   # output wall time
    _report_every = max(1, remaining_steps // 50)

    if _TQDM_OK and verbose:
        _loop   = _trange(1, remaining_steps + 1, desc="N-body simulation", unit="step")
        _vprint = _tqdm_cls.write
    else:
        _loop   = range(1, remaining_steps + 1)
        def _vprint(msg: str) -> None:  # type: ignore[misc]
            print(msg, flush=True)

    for step_i in _loop:
        current_step = start_step + step_i

        # Kick-Drift-Kick leapfrog

        # Kick (half-step)
        xv[:, 3:6] += acc_cpu * (dt / 2)

        # Drift (full-step)
        xv[:, 0:3] += xv[:, 3:6] * dt

        # Update time before force computation
        time += dt

        # Recompute accelerations (and phi for tree — free; for direct only at report steps)
        if method == 'tree':
            acc_cpu, phi_cpu = _compute_accelerations_tree(
                xv[:, :3], masses, softening, theta, kernel, G, external_potential, time
            )
        else:
            acc_cpu = _compute_accelerations_cpu(
                xv[:, :3], masses, softening, G, kernel, nthreads, external_potential, time
            )
            if debug_energy and step_i % _report_every == 0:
                phi_cpu = compute_nbody_potential_cpu(
                    xv[:, :3], masses, softening, G, kernel, nthreads
                )

        # Extra non-conservative forces (e.g. dynamical friction).
        # pos and vel are NumPy arrays on the CPU path.
        # phi_cpu is available for free on the tree path; None on direct path.
        if force_extra is not None:
            acc_cpu = acc_cpu + np.asarray(
                force_extra(xv[:, :3], xv[:, 3:6], masses, time, phi=phi_cpu)
            )

        # Kick (half-step)
        xv[:, 3:6] += acc_cpu * (dt / 2)

        # === I/O Operations ===
        while snapshot_counter < len(snapshot_steps) and current_step >= snapshot_steps[snapshot_counter]:
            if save_snapshots:
                with io_clock:
                    _check_finite(xv, current_step, time)
                    _save_snapshot(xv, snapshot_counter, time, output_path, **_snap_kwargs)
                    _update_snapshot_times(output_path, snapshot_counter, time)
                if verbose:
                    _vprint(f"Saved snapshot id={snapshot_counter:03d} at step "
                            f"{current_step}, time {time:.6e}...")
            snapshot_counter += 1

        # Progress update — suppress manual line when tqdm bar is active
        _is_report_step = step_i % _report_every == 0
        if verbose and (not _TQDM_OK or debug_energy) and _is_report_step:
            elapsed = pytime.perf_counter() - t_start - io_clock.total
            rate = step_i / elapsed if elapsed > 0 else 0
            eta = (remaining_steps - step_i) / rate if rate > 0 else 0
            avg_step_time = elapsed / step_i if step_i > 0 else 0
            line = (f"  Step {current_step:>6}/{total_steps} | "
                    f"t={time:.4e} | "
                    f"Snapshots: {snapshot_counter}/{len(snapshot_steps)} | "
                    f"{rate:.1f} steps/s | "
                    f"avg {avg_step_time*1000:.1f}ms/step | "
                    f"ETA {eta:.0f}s")
            if debug_energy and phi_cpu is not None and E_ref != 0.0:
                KE, PE = _energy_cpu(xv[:, 3:6], phi_cpu)
                dE = (KE + PE - E_ref) / abs(E_ref)
                Q  = KE / abs(PE) if PE != 0.0 else float("nan")
                line += f" | Q={Q:.3f}  dE/E={dE:+.2e}"
            if not _TQDM_OK or debug_energy:
                _vprint(line)

        # Save restart file
        if restart_interval and current_step > 0 and (current_step % restart_interval) == 0:
            with io_clock:
                _save_restart(xv, time, current_step, output_path, snapshot_counter,
                              **_restart_kwargs)

    # =============================================================================
    # End of integration loop
    # =============================================================================
    
    # Ensure final snapshot saved
    if snapshot_counter < len(snapshot_steps) and snapshot_steps[-1] == total_steps:
        if save_snapshots:
            if verbose:
                print(f"<=Saving final snapshot snap.{snapshot_counter:03d} at "
                      f"step {total_steps}, time {time:.6e}=>")
            with io_clock:
                _save_snapshot(xv, snapshot_counter, time, output_path, **_snap_kwargs)
                _update_snapshot_times(output_path, snapshot_counter, time)
        snapshot_counter += 1

    # Save final restart
    if restart_interval:
        with io_clock:
            _save_restart(xv, time, total_steps, output_path, snapshot_counter,
                          **_restart_kwargs)

    if verbose:
        t_end = pytime.perf_counter()
        total_time = t_end - t_start
        step_time = max(total_time - io_clock.total, 1e-12)   # integration only
        avg_step_time = step_time / remaining_steps if remaining_steps > 0 else 0

        print("\n" + "="*80)
        print("Integration Complete")
        print("="*80)
        print(f"Final time: {time:.6e}")
        print(f"Total wall time: {total_time:.2f} s "
              f"(integration {step_time:.2f} s, output {io_clock.total:.2f} s)")
        print(f"Steps per second: {remaining_steps / step_time:.1f}")
        print(f"Average step time: {avg_step_time*1000:.1f} ms (excluding output)")
        print(f"Snapshots saved: {snapshot_counter}")
        print("="*80)
    
    # Return final state
    return xv

# ============================================================================
# INITIAL CONDITIONS GENERATORS
# ============================================================================

def make_plummer_sphere(
    N: int,
    M_total: float = 10_000, # Msun
    a: float = 0.01, # kpc
    seed: int = 42069,
    G: float = G_DEFAULT, # default code units. 
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a Plummer sphere in virial equilibrium.

    Positions are sampled from the Plummer density profile:
        rho(r) = (3 M / 4 pi a^3) * (1 + r^2/a^2)^(-5/2)

    Velocities are sampled from the Plummer distribution function via
    rejection sampling following Aarseth, Henon & Wielen (1974).

    Parameters
    ----------
    N : int
        Number of particles.
    M_total : float
        Total mass.
    a : float
        Plummer scale radius.
    seed : int
        Random seed.
    G : float
        Gravitational constant. Defaults to G_DEFAULT.

    Returns
    -------
    phase_space : np.ndarray, shape (N, 6)
        Positions (x, y, z) and velocities (vx, vy, vz).
    masses : np.ndarray, shape (N,)
        Particle masses (equal mass).
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Sample radii via inverse CDF of the Plummer mass profile
    #    M(<r) = M_total * r^3 / (r^2 + a^2)^(3/2)
    #    Inverted: r = a / sqrt(u^(-2/3) - 1),  u ~ Uniform(0, 1)
    # ------------------------------------------------------------------
    u = rng.uniform(0.0, 1.0, N)
    r = a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)

    # Isotropic position angles
    cos_theta = rng.uniform(-1.0, 1.0, N)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    phi = rng.uniform(0.0, 2.0 * np.pi, N)

    x = r * sin_theta * np.cos(phi)
    y = r * sin_theta * np.sin(phi)
    z = r * cos_theta

    # ------------------------------------------------------------------
    # 2. Sample speeds via rejection sampling (Aarseth, Henon & Wielen 1974)
    #
    #    The Plummer DF in terms of q = v / v_esc is:
    #        f(q) dq  ∝  q^2 (1 - q^2)^(7/2)   for q in [0, 1)
    #
    #    Maximum of h(q) = q^2 (1 - q^2)^3.5:
    #        dh/dq = 0  =>  q_peak = sqrt(2/9)  => h_max ≈ 0.092
    #
    #    We draw (q, g) with q ~ Uniform(0,1), g ~ Uniform(0, h_max)
    #    and accept when g <= h(q).
    # ------------------------------------------------------------------
    v_esc = np.sqrt(2.0 * G * M_total / np.sqrt(r ** 2 + a ** 2))

    h_max = 0.09375  # exact: (2/9)*(7/9)^3.5 — safe upper envelope

    v_mag = np.empty(N)
    for i in range(N):
        while True:
            q = rng.uniform(0.0, 1.0)
            g = rng.uniform(0.0, h_max)
            if g <= q ** 2 * (1.0 - q ** 2) ** 3.5:
                break
        v_mag[i] = q * v_esc[i]

    # Isotropic velocity directions
    cos_theta_v = rng.uniform(-1.0, 1.0, N)
    sin_theta_v = np.sqrt(1.0 - cos_theta_v ** 2)
    phi_v = rng.uniform(0.0, 2.0 * np.pi, N)

    vx = v_mag * sin_theta_v * np.cos(phi_v)
    vy = v_mag * sin_theta_v * np.sin(phi_v)
    vz = v_mag * cos_theta_v

    # ------------------------------------------------------------------
    # 3. Centre-of-mass correction
    #    Shift positions and velocities so the system has zero net
    #    momentum and is centred on the origin.
    # ------------------------------------------------------------------
    x -= x.mean();  y -= y.mean();  z -= z.mean()
    vx -= vx.mean(); vy -= vy.mean(); vz -= vz.mean()

    phase_space = np.column_stack([x, y, z, vx, vy, vz])
    masses = np.full(N, M_total / N, dtype=np.float64)

    return phase_space, masses


def place_on_orbit(
    phase_space: np.ndarray,
    r_peri: float,
    r_apo: float,
    potential: 'agama.Potential',
) -> np.ndarray:
    """
    Place system on orbit in external potential.
    
    Parameters
    ----------
    phase_space : np.ndarray, shape (N, 6)
        System in its rest frame.
    r_peri : float
        Pericenter radius.
    r_apo : float
        Apocenter radius.
    potential : agama.Potential
        External potential.
    
    Returns
    -------
    np.ndarray, shape (N, 6)
        System shifted to orbit.
    """
    # Start at apocenter (x-axis)
    r_center = r_apo
    
    # Compute circular velocity at geometric mean radius
    r_circ = np.sqrt(r_peri * r_apo)
    v_circ = (-r_circ * potential.force(np.array([[r_circ, 0, 0]]))[0, 0])**0.5
    
    # Tangential velocity at apocenter (energy/angular momentum match)
    v_tang = v_circ * np.sqrt(2 * r_circ / r_apo - 1)
    
    # Shift system
    xv_orbit = phase_space.copy()
    xv_orbit[:, 0] += r_center  # Shift x
    xv_orbit[:, 4] += v_tang    # Add tangential velocity (y-direction)
    
    return xv_orbit

__all__ = [
    'run_nbody_gpu',
    'run_nbody_cpu',
    'G_DEFAULT',
    'NBODY_UNITS',
]

if __name__ == "__main__":
    print("="*80)
    print("GPU N-body Integration - Test Run")
    print("="*80)
    
    # Test 1: Plummer sphere in isolation
    print("\n### Test 1: Plummer sphere (self-gravity only) ###\n")
    
    N = 10_000
    xv, masses = make_plummer_sphere(N, M_total=1e6, a=1.0)
    
    final = run_nbody_gpu(
        phase_space=xv,
        masses=masses,
        time_start=0.0,
        time_end=0.01,
        dt=1e-4,
        softening=0.01,
        G=1.0,
        kernel='spline',
        snapshots=5,
        restart_interval=50,
        output_dir="./test_plummer",
        verbose=True,
    )
    
    print(f"\nFinal state check:")
    print(f"  COM position: {final[:, :3].mean(axis=0)}")
    print(f"  COM velocity: {final[:, 3:6].mean(axis=0)}")
    print(f"  RMS position: {np.std(final[:, :3]):.3f}")
    print(f"  RMS velocity: {np.std(final[:, 3:6]):.3f}")
    
    # Test 2: With external potential (if Agama available)
    if AGAMA_AVAILABLE:
        print("\n### Test 2: Plummer with external NFW (on orbit) ###\n")
        
        # External NFW potential
        agama.setUnits(mass=1, length=1, velocity=1)
        pot_nfw = agama.Potential(type='NFW', mass=1e12, scaleRadius=20.0) 
        
        # Simple orbit: place cluster at (30, 0, 0) with tangential velocity
        xv_orbit = xv.copy()
        xv_orbit[:, 0] += 30.0  # Shift 30 kpc in x
        xv_orbit[:, 4] += 150.0  # Add 150 km/s in y (tangential)
        
        print(f"Initial orbit state:")
        print(f"  COM position: {xv_orbit[:, :3].mean(axis=0)}")
        print(f"  COM velocity: {xv_orbit[:, 3:6].mean(axis=0)}")
        
        final_orbit = run_nbody_gpu(    
            phase_space=xv_orbit,
            masses=masses,
            time_start=0.0,
            time_end=0.01,
            dt=1e-4,
            softening=0.01,
            G=1.0,
            kernel='spline',
            external_potential=pot_nfw,
            external_update_interval=1,  # Update external forces every 5 steps
            snapshots=5,
            restart_interval=50,
            output_dir="./test_orbit",
            verbose=True,
        )
        
        print(f"\nFinal orbit state:")
        print(f"  COM position: {final_orbit[:, :3].mean(axis=0)}")
        print(f"  COM velocity: {final_orbit[:, 3:6].mean(axis=0)}")
        print(f"  COM displacement: {np.linalg.norm(final_orbit[:, :3].mean(axis=0) - xv_orbit[:, :3].mean(axis=0)):.3f} kpc")

    print("="*80)
    print("CPU N-body Integration - Direct Run")
    print("="*80)
    
    N = 10_000
    xv, masses = make_plummer_sphere(N, M_total=1e6, a=1.0)
    
    final = run_nbody_cpu(
        phase_space=xv,
        masses=masses,
        time_start=0.0,
        time_end=0.01,
        dt=1e-4,
        softening=0.01,
        G=1.0,
        kernel='spline',
        method='direct',
        snapshots=5,
        restart_interval=50,
        output_dir="./tests_nbody/test_plummer_cpu",
        verbose=True,
    )
    
    print(f"\nFinal state check:")
    print(f"  COM position: {final[:, :3].mean(axis=0)}")
    print(f"  COM velocity: {final[:, 3:6].mean(axis=0)}")
    print(f"  RMS position: {np.std(final[:, :3]):.3f}")
    print(f"  RMS velocity: {np.std(final[:, 3:6]):.3f}")
    
    print("\n" + "="*80)
    print("Tests complete! ✓")
    print("="*80)
