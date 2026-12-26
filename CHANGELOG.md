# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.4.2] - 2026-12-26

### Added

- **`read_hdf5_parallel`**: reads datasets of a (multi-file) HDF5 snapshot with helper
  processes; values identical to h5py. Compressed GIZMO/FIRE snapshots are limited by
  single-core decompression, which threads cannot help because of h5py's global lock.
- **`gizmo_parallel_read`**: a `with` block in which `gizmo_analysis` reads in parallel, with
  its calls and results unchanged and the installed package untouched. m12i snapshot 600,
  stars and gas: 27 s to 11 s with 12 processes. See "Parallel reading" in `docs/io.md`.
- **GPU tree: `cell_softening` option** (`tree_gravity_gpu`, `TreeGPU`,
  `run_nbody_gpu_tree`, and `run_simulation` with `method='tree'` on the GPU).
  Cell (multipole) interactions use `eps2 = max(eps_i^2, eps_cell^2)`;
  `eps_cell` is the mass-weighted mean of `eps^2` over the cell's particles
  with `'mean'` and their largest softening with `'max'`. The rules differ
  only for cells that mix softenings and are bitwise identical for uniform
  softening. See "Softening convention" in `docs/tree_gpu.md`.

### Changed

- **GPU tree: cells are softened with the mass-weighted mean of `eps^2`**
  (`cell_softening='mean'` is the default; before, the largest softening in
  the cell). Runs with one softening for all particles are unchanged, bit for
  bit. Runs that give species different softenings change: the largest
  softening was applied to all of a mixed cell's mass, which softened the
  forces from its small-softening particles. For a star cluster (0.15 pc) in a
  minihalo (2.3 pc) at theta = 0.6 that was a 13% median force error on the
  stars and a 10.6% too large half-mass radius after 40 crossing times,
  against 1.0% and 0.7% with the mean; for dwarfs with 29 pc / 4 pc both rules
  are at 3e-4. `cell_softening='max'` restores the old rule. Rebuild the
  library (`nbody-build-tree`): with an older `libtreeGPU.so` the default
  falls back to `'max'` with a warning.

## [2.4.1] - 2026-12-21

### Added

- **`ExternalPotential`**: base class (or function wrapper) for users' own host
  potentials in CPU and GPU runs. `architecture = "gpu"` gives `force()` CuPy
  positions, without a host copy on GPU runs; `static = True` allows a
  `force(xyz)` without a time. See "Your own host potential" in `docs/run.md`
  and `examples/custom_potential.ipynb`.
- **`nbs.orbit` (`agama_helper.orbit`): orbit integration on the GPU** in any
  `PotentialGPU`, the counterpart of `agama.orbit`. One GPU thread per orbit,
  each with its own start time, duration and adaptive steps; ports of Agama's
  `'dprkn8'` (default) and `'dop853'` steppers; steps end on the snapshot
  times of `Evolving` potentials. A call lasts as long as its slowest orbit
  on one GPU thread, so it pays off from about 1e4 orbits per call. See
  "Orbit integration" in `docs/agama_helper.md`.
- **`agama_helper.fit_multipole_gpu`**: Agama's Multipole fit from particles
  with the particle sums on the GPU; same parameters and defaults, returns
  `MultipoleCoefs`, agrees with Agama to ~2e-9 of the l = 0 term; 4e6
  particles at lmax = 8 in 75 ms (Agama: 2.4 s).
- **`agama_helper.fit_cylspline_gpu`**: Agama's CylSpline fit from particles
  on the GPU (a direct sum of ring potentials over particles at every grid
  node); same parameters and defaults, `mmax <= 12`, returns
  `CylSplineCoefs`. Node values agree with Agama's to 5e-14 of the m = 0 term
  and forces to 2e-11 (1e5 particles). 4 to 14 times faster than Agama on 16
  CPU threads in float64 and 11 to 50 times with `precision='float32'`, from
  1e4 to 4e6 particles (RTX 3080 Laptop). `fit_potential(..., gpu=True)` now
  fits both expansions on the GPU and does not need Agama.
- **Particle spray and restricted N-body on the GPU.**
  `create_particle_spray_stream` and `run_restricted_nbody` take the host as
  an `agama.Potential` (CPU, as before) or as a `PotentialGPU`, and run where
  the host lives; `backend='auto' | 'cpu' | 'gpu'` states the intent and
  raises a `TypeError` on a mismatch. On the GPU the progenitor, the perturber
  and all particles are integrated by the kernel of `nbs.orbit`, the tidal
  tensor is a 4th-order finite difference of the force, and restricted N-body
  keeps the particles on the device (refit by `fit_multipole_gpu(lmax=0)`).
  The single orbits (progenitor, perturber) run on one CPU thread, through
  the same kernel source compiled for the host with `$CXX` or `g++` on first
  use and cached (`$NBODY_STREAMS_CACHE`, else `~/.cache/nbody_streams`): a
  GPU thread needs seconds for one orbit in an expensive host. Without a
  compiler they run on a GPU thread, after one warning. In restricted N-body
  the progenitor's trajectory is a `'dprkn8'` orbit like the others, and the
  number of potential updates is still the `'dop853'` step count of that
  orbit divided by `step_size`. Arguments,
  defaults and outputs are unchanged. Spray particles agree with the CPU path
  to 3e-5 kpc (median) in an analytic host; restricted N-body agrees
  statistically. On an RTX 3080 Laptop against 16 CPU threads, 1e5 spray
  particles take 0.53 s against 4.2 s in an NFW + Miyamoto-Nagai host, and
  1e4 particles take 5.6 s (1.6 s with float32 expansions) against 115 s in a
  301-snapshot Multipole + CylSpline host. At 1e3 particles in an analytic
  host the two are level. See `docs/fast_sims.md`.
- **Several species in `run_restricted_nbody`.** `masses=` (one per particle)
  or `species=` (a list of `Species`, as for `run_simulation`) describe the
  rows of `xv_init`: the satellite potential is refitted from every particle
  that has mass, zero-mass particles are tracers, and the bound mass and
  bound fraction are also returned per species (`'species'`,
  `'bound_mass_species'`, `'bound_fraction_species'`). `initmass` may be
  `None` then. Both backends.
- **`orbit(..., output_times=t)`**: every orbit sampled at the same absolute
  times from the integrator's dense output, NaN outside each orbit's own
  span; returns `times` of shape `(S,)` and trajectories `(N, S, 6)`. The
  counterpart of Agama's `dtype=object` interpolators for orbits that start at
  different times.
- **`run_restricted_nbody(..., seed=)`** seeds Agama's random-number
  generator before the satellite is sampled, for a reproducible run.

### Changed

- **Python 3.14 is supported** (`python_requires = >=3.8, <3.15`). numba,
  CuPy, numpy, scipy and h5py all ship cp314 wheels; the test suite passes
  on 3.14 with and without Agama. 3.15 stays out until h5py ships wheels.
- **`run_restricted_nbody(save_rate=1)['bound_mass']`** is now the bound mass
  at `time_end` (one value). It used to be a ragged `(times, bound_mass)`
  tuple of the internal update history. All other outputs of the CPU path are
  bit-identical to before.
- **`load_agama_evolving_potential(..., gpu=True)` is 2-7x faster**: 12.3 s
  to 1.7 s for 301 CylSpline snapshots and 1.2 s to 0.66 s for 301 Multipole
  snapshots (Agama on the CPU: 2.0 s and 1.0 s). The thread pool over
  snapshots was slower than a serial loop; the CylSpline build repeated
  grid-only work for each snapshot. Results are bit-identical.

### Fixed

- **One gravitational constant** (`_constants.py`), equal to `agama.G`, instead
  of four values across modules. Results change for `run_nbody_cpu` called
  without `G`: its default was 4.302e-6, 2.5e-4 too large, against 4.300917e-6
  everywhere else (`run_simulation` always passed the right one). Other
  defaults move by less than 1e-8. Wrong `G` values for Gyr and Myr units are
  gone from its docstring.
- **External potentials are called and checked in one place** (`_external.py`)
  by the CPU, GPU direct and GPU tree integrators:
  - a `force()` that returns anything but `(N, 3)` raises `ValueError`. Before,
    `(3,)` was broadcast to all particles or read out of bounds, and `(3, N)`
    ran with scrambled components on the GPU direct backend;
  - a `force()` that modifies its input in place no longer changes the particle
    positions on CPU runs;
  - a `PotentialGPU`, or any `force()` returning CuPy, works on CPU runs;
  - `force(xyz)` without a time argument is accepted if the host sets
    `static = True`, and refused with a clear error otherwise;
  - the GPU tree takes any object with a `force()` method without Agama
    installed, as the other backends do.
- **Non-finite particles stop a run.** `run_simulation` raises
  `FloatingPointError` for NaN/inf initial conditions (naming the first bad
  row), and the GPU direct and CPU backends raise it when a snapshot about to
  be written holds non-finite positions or velocities (the GPU tree already
  aborted on NaN forces). Checked only where the data is already on the
  host, so it costs no GPU synchronisation.
- **`run_nbody_gpu` with a `PotentialGPU` host no longer needs Agama.** It
  raised `ImportError` whenever Agama was missing, although a GPU host never
  uses it; it now only checks that the host has a `force()` method (as the
  GPU tree already did).

- **`MultipolePotentialGPU` beyond the radial grid, and near its ends.**
  Every harmonic now continues as a power law inside the first and beyond the
  last radial node (before, only l = 0 did: order-unity force errors inside
  r_min of a cusp, a 6 % step at r_max), and the inner l = 0 extrapolation is
  Agama's current one. Results change near and outside the grid ends.

- **`create_particle_spray_stream`: azimuthal unit vector on a purely radial
  orbit.** Where the angular momentum of the progenitor vanishes the vector
  was left uninitialised (`np.divide(..., where=...)` without `out=`); it is
  now zero there.

- **`fast_sims` works with Agama builds that predate `separateTime`.**
  2.4.0 passed `separateTime=True` to every `agama.orbit` call, which Agama
  older than June 2026 rejects (`TypeError: ... unexpected keyword argument
  'separateTime'`), breaking `create_particle_spray_stream` and
  `run_restricted_nbody`. The calls now go through one wrapper that requests
  the two-array output where Agama offers it and repacks the older packed
  output otherwise. Results are bit-identical on both and no `FutureWarning`
  is raised on either.

- **`CylSplinePotentialGPU.density()` had the wrong sign.** It returned minus
  the density (the trace was taken with the sign of `forceDeriv`). Potential,
  force and force derivatives were right. Changes every result that used the
  density of a GPU host with a CylSpline component, such as dynamical
  friction.

- **Multipole on a radial grid that is not uniform in ln r** (Agama's `King`
  export, so `PotentialGPU(type='King')` and the `'King'` progenitor of
  `fast_sims` when it is evaluated on the GPU): the force was 1e-3 to 1e-2
  off inside the King radius. The grid is now resampled from
  Agama's own quintic spline (force to 5e-8 or better). Log-uniform grids
  (every FIRE file, every Multipole that Agama fits) are bit-identical.

- **Multipole `forceDeriv` on and next to the z axis** was 15-20 % wrong on
  the axis and grew without bound next to it (a factor 4 at 1e-9 rad). It now
  equals finite differences of the force to ~1e-9 at any distance from the
  axis. Force, potential and density were not affected.

- **Spherical `Dehnen` with gamma > 1 returned a NaN force at r = 0**; it
  returns zero there, as Agama and the other models do.

## [2.4.0] - 2026-11-21

Highlights: GPU tree to 2^29 particles with an accurate memory guard and
recovery from build-buffer overflow (4.8e8 particles in 6.0 s per force call
on an H200); small-N GPU direct sum 2-5x faster per step; float32 and
mixed-precision host potentials (analytic, Multipole, CylSpline) and
time-dependent triaxial Spheroids; CylSpline matching Agama to machine
precision; coefficient time series and comoving FIRE hosts; softening-kernel,
restart and rendering fixes; `benchmarks/`.

### Added

- **`nbody_streams.tree_gpu.set_memory_fraction(f)` / `get_memory_fraction()`.**
  The GPU tree memory guard plans for 80% of the free GPU memory by default;
  raise it on a dedicated GPU (H200: ~4.2e8 -> ~4.9e8 particles per call at
  0.95; measured 4.8e8 at 6.0 s per call, 108.6 GB).
- **`benchmarks/`**: `timing_sweep.py` (CPU direct, FMM, GPU direct and tree
  against N), `max_n.py` (largest N and peak memory per GPU), `plot_timings.py`
  (the README figure, now with the L40), `large_n_check.py` (tree forces
  above 2^28 particles against a float64 direct sum) and a Slurm job script.
- **`pip install` builds the GPU tree library.** A new `setup.py` runs the
  `tree_gpu` Makefile during `build_py` (editable and regular installs), so
  `libtreeGPU.so` is installed with the package instead of needing a separate
  `make`. Without `nvcc` / `make` in `PATH` the install still succeeds and
  prints a warning; `NBODY_STREAMS_BUILD_TREE=1` makes the build mandatory and
  `0` skips it. Rebuild later with `nbody-build-tree` (e.g. on a cluster GPU
  node, after a GPU or CUDA change).

- **Mixed precision Multipole: `MultipolePotentialGPU(precision='float32')`.**
  The l > 0 harmonic sums run in float32; r, log r, the l = 0 term with its
  log-scaling, the extrapolation and the final combination stay float64.
  Force within ~1e-8 of float64 (max 5e-7) on m12i; 33.5 -> 3.7 ms per 1e6
  forces at lmax = 8 (12.1 -> 2.1 ms at lmax = 4) on an RTX 3080 Laptop.
  `precision=` now reaches every component of an INI file or composite,
  `load_agama_potential` / `load_agama_evolving_potential(gpu=True)`, and the
  types Agama builds as a Multipole (Spheroid, King, Disk, triaxial Dehnen).
  The Multipole potential/force kernels read the (N,3) array and write the
  force directly (no column copies or negation pass), and take cos/sin(phi)
  from x/R, y/R instead of atan2 + sincos.

- **Mixed precision CylSpline: `CylSplinePotentialGPU(precision='float32')`.**
  The m != 0 harmonics run in float32; the asinh coordinates, grid search,
  m = 0 term, outer region and combination stay float64. m12i baryons at
  mmax = 8: 21.7 -> 3.5 ms per 1e6 forces (float64 path 14.6 ms), within
  ~5e-9 of float64 (max 8e-7). Whole m12i host: 47.1 -> 6.6 ms; a 1e6-particle
  GPU-tree step 75.5 -> 38.0 ms (RTX 3080 Laptop).


- **Time-dependent halo shapes: `SpheroidPotentialGPU`.** Agama's Spheroid
  density (same keywords; also NFW and Dehnen) with `axisRatioY`,
  `axisRatioZ`, `mass` or `densityNorm` given as `[t, value]` tables. The
  potential is evaluated directly from the density with the homoeoid-theorem
  1D integral, so the shape can change every step without rebuilding
  anything, and there is no lmax truncation. `PotentialGPU(type='Spheroid' |
  'NFW' | 'Dehnen', ...)` routes here only when one of those keywords is a
  table; static shapes keep the Agama Multipole route unchanged. `mass=`
  holds the mass inside every ellipsoid fixed as the shape changes. Force
  ~1e-14 to ~3e-9, 14-28 ms per 1e6 particles (RTX 3080 Laptop, FP64), versus
  51 ms for the lmax=6 Multipole route. `precision='float32'` runs the
  kernels in single precision (~5e-7 force, 0.4 ms per 1e6 particles);
  inputs and outputs stay float64. Composes with `rotation=`,
  `orientation=`, `center=`, `scale=`.

- **GPU rotation modifiers.** `TiltedPotentialGPU` (`orientation=`) and
  `RotatingPotentialGPU` (`rotation=`, constant angle or `[t, angle]` table)
  mirror Agama's modifiers; `PotentialGPU(..., orientation=, rotation=)` and
  component dicts / INI sections accept them, nesting in Agama's order (scale,
  rotation, orientation, center). Nested rotations collapse into one matrix.
  This makes time-dependent tilts (e.g. a halo tumbling about x) run fully on
  the GPU. `euler_matrix()` gives Agama's orientation matrix.

### Changed

- **Restart files are written uncompressed and atomically**, with constant
  mass / softening stored as one value (or one per species), as in the
  snapshots; the loader expands them and still reads older files.  At 1e7
  particles 0.7 s instead of 15.3 s (zlib on one core took minutes at 1e8+).
  `restart_interval=None` (or 0) turns restart files off, including the final
  one, in `run_nbody_gpu`, `run_nbody_cpu`, `run_nbody_gpu_tree` and
  `run_simulation`.
- **Integrator timing summaries separate integration from output**: ms/step
  and steps/s exclude snapshot and restart writes (the tree's "ms/step"
  previously included the final restart, e.g. 161 s/step for 3.6 s steps).
- **`fast_sims` uses Agama's `separateTime=True` orbit output** in all
  `agama.orbit` calls (`create_particle_spray_stream`, `run_restricted_nbody`,
  the progenitor rewind and the perturber orbit), ahead of it becoming Agama's
  only format. Results are bit-identical; the `FutureWarning` is gone.
- **GPU tree: 2^29 particles and cells, smaller buffers, an accurate memory
  guard.** The particle index has 29 bits (was 28) and the cell level moved
  out of `CellData` (cells 2^27 -> 2^29 - 1). Initial build buffers are sized
  from measured usage (200 -> 151 B/particle at allocation, ~238 -> 188 after
  a call); `TreeGPU` and `run_nbody_gpu_tree` raise `ValueError` when N would
  not fit in 80% of free GPU memory (the old 52 B/particle estimate admitted
  ~5x too many particles). Forces bitwise unchanged; new `TreeGPU.build_stats()`.
- **GPU direct sum: source loop split across blocks at small N.** When the
  grid cannot fill the GPU, up to 16 slices each sum part of the sources and a
  reduction kernel adds them in a fixed order (deterministic, no atomics); S is
  chosen from the device's SM count and occupancy. `run_nbody_gpu` (float32,
  L40) per step: 2.2x faster at N = 1e3, 5.5x at 1e4, 2.1x at 3e4, 1.03x at
  1e5; kernel-only 1.6-8.5x at N <= 16k (float64 4-7x at N <= 4k). Large grids
  keep the unsplit kernel, bitwise unchanged; below the threshold (GPU
  dependent, ~870k particles on an L40) only the summation order changes
  (float32 ~1e-6, float64 ~1e-15 relative).
- Direct-sum CUDA kernels moved to `nbody_streams/cuda/` (`.cu` + shared
  `softening.cuh`); softening is a compile-time choice and the self pair is
  masked only on the diagonal tile. Float32 Plummer forces 2.1x faster at
  N >= 65k (3.2x at 16k), spline 1.4-1.6x (RTX 3080 Laptop). Same results.
- CylSpline potential/force kernels compute the cell geometry once per
  particle and cos/sin(m phi) by recurrence (no atan2 / cos / sin per
  harmonic), read the (N,3) array and write the force directly.
- The CylSpline module keeps `-Xptxas -O0` (Hopper ptxas workaround) only on
  compute capability >= 9.0.


- **Fewer passes in the GPU direct-sum integrator** (`run_nbody_gpu`). Mass
  and softening are cast to the force precision once (a per-particle
  softening array was re-uploaded every step), positions and masses are
  packed into float4 in one kernel, the force kernel's x/y/z output feeds a
  fused closing kick (self + external + kick, in place), and kick + drift is
  one kernel. 2.7-2.9x faster per step at N = 1e3, ~25% at 3e3, ~8% at 1e4
  (RTX 3080 Laptop); results agree with the old loop to rounding (1e-15
  km/s after two steps). `compute_nbody_forces_gpu` packs float4 and
  assembles its output in one kernel each (bitwise unchanged).
- **Analytic GPU kernels return the force and `-Hessian` directly**, reading
  the float64 `(N,3)` positions in-kernel: the separate negation and
  per-axis slicing passes are gone, 1.2-3x faster in float64 too.
- **Fewer passes around the GPU tree.** `tree_gravity_gpu` writes the
  recentred float32 positions straight into the tree's SoA layout, finishes
  with one kernel (layout, self-term, G), and checks a softening array only
  the first time a tree handle sees it (the check cost a host sync).
  `run_nbody_gpu_tree` updates positions, velocities and acceleration in
  place with two fused kick kernels. 1.9 -> 0.8 ms per step at 1e6 particles;
  tree forces are bitwise unchanged, and the kick increment `h a` is now
  formed in float64 also without an external potential.


- **`MultipoleCoefs.to_coef_string()` raises when `dphi_dr is None`.**  Agama
  fails with `RuntimeError: Error loading Multipole potential` on a
  `#Phi`-only Multipole file, so writing one is now refused up front rather
  than deferred to load time.  A `#Phi`-only *CylSpline* file does load (Agama
  reconstructs the derivatives, ~7e-5 relative error on `Phi`) and stays a
  legal fallback.

- **`load_agama_evolving_potential(..., gpu=True)` skips the text round-trip**
  when the source is already a coefficient object, feeding the arrays straight
  to `_build_multipole_data` / `_build_cylspline_data`.  This is
  precision-preserving, not merely faster: the text format writes `%.13g` /
  `%.14g`, which truncates float64.  Verified bit-identical potential and force
  against the string path on fixtures quantised to the text format.

### Fixed

- **CPU surface-density rendering lost mass** (`render_surface_density(...,
  arch='cpu')`): `grid[i, j] += ...` inside Numba `prange` is a data race,
  not the per-thread reduction the code assumed, so overlapping particles
  dropped deposits (up to 2x per pixel in dense regions; intermittent test
  failure).  Each thread now splats into a private grid, summed by rows;
  deterministic, ~1.5x slower.
- `run_nbody_cpu` with its defaults raised (`kernel=1` with `method='direct'`);
  the kernel now defaults from the method (`'spline'` direct, 1 tree), as
  documented.
- **GPU tree with very few particles** (`tree_gravity_gpu`, N = 1-2 always,
  N = 3-4 or a few more than `nleaf` coincident particles sometimes) hit a
  device assert in `buildOctant` that killed the CUDA context (e.g. the bound
  subset of a dissolved satellite). The cell buffer has a 65536-cell floor
  (2.6 MB) and the off-by-one in the cell and node-pool overflow checks is
  fixed. N = 0 returns empty `(0, 3)` / `(0,)` float32 arrays (it hung);
  `TreeGPU(n)` with negative or non-integer `n` raises `ValueError`.
- **GPU tree build overflow no longer kills the CUDA context.** Inputs with
  thousands of > `nleaf` coincident clumps (e.g. 4000 x 17 identical positions,
  N = 68k) overflowed the node pool / cell list and hit a device assert. The
  build now flags the overflow without any out-of-bounds write
  (compute-sanitizer clean), grows the buffers (>= 2x, kept on the handle) and
  rebuilds; the result is bitwise equal to a large-enough handle. Normal-path
  speed unchanged (L40, within 1%); an unrecoverable case raises `RuntimeError`.
- `python_requires` was `<=3.13`, which rejects every 3.13 patch release
  (pip refused Python 3.13.9); now `<3.14`.
- **Dehnen K2 force** used `3.75 h^4` instead of `1.875 h^4` (CUDA and CPU),
  inconsistent with its potential. K2 accelerations change by up to ~10% of
  max |a| inside the softening length.
- **Spline potential** for q <= 0.5 used `q^4` for `q^2` (discontinuous at
  q = 0.5); potentials change by up to 0.23%. Forces unchanged.
- CPU Dehnen K2 potential used `d^-2` instead of `d^-5/2` (up to 0.9%).
- **CylSpline now matches Agama to machine precision on the grid** (force
  1e-14 typical, was 1e-4 to 2e-3 with 0.5% in the inner disk). The
  associated-Legendre recurrence used for the outer asymptote
  (`_sph_harm_agama[_vect]`, `sphHarm_device`) took P_{l-3} for P_{l-2}, so
  the asymptote fit was wrong from l = 2 up, and through `Mtot` so was
  `Rscale`, the coordinate scale of the whole spline. `Mtot` now comes from
  the asymptote on the z axis, as in Agama. Off the grid the force includes
  dPhi/dtheta (dropped, with a wrong-signed Jacobian) and the Hessian is
  exact (was monopole-only); on the grid the Hessian has the dPhi/dphi terms
  of non-axisymmetric harmonics (Hxx, Hyy, Hxy were up to 18% off). On the z
  axis all quantities are the limit along +x (the Hessian assumed
  axisymmetry). New pointwise tests (`test_cylspline_agama.py`).

- **Agama difference, recorded:** off the grid Agama evaluates only the
  m = 0, even-l terms of its fitted CylSpline asymptote (`PowerLawMultipole`
  takes its (l, m) set from the all-zero `U` array). The GPU keeps every
  term, which makes the potential 13x closer to continuous across the grid
  edge for m12i; there the two differ by ~1%.

- Multipole force exactly on the -z axis had the wrong sign in its x/y
  component from m = 1 terms (the pole limit of Y_l1/sin(theta) is
  -dY/dtheta there); also in the Hessian kernel.

- **`precision='float32'` for the analytic GPU potentials.** NFW, Plummer,
  Hernquist, Isochrone, MiyamotoNagai, LogHalo, spherical Dehnen,
  DiskAnsatz and UniformAcceleration (and `PotentialGPU(type=..., precision=)`)
  run their arithmetic in single precision: ~1e-7 typical error, ~0.12 ms
  per 1e6 forces (bandwidth floor) versus 0.2-1.5 ms in float64 on an RTX
  3080 Laptop. Inputs and outputs stay float64. Multipole-backed types raise
  for float32.


- Cancellation in the analytic kernels: NFW force/Hessian at r << rs
  (2e-11 at 1 pc), cusp Hessians' radial component, `DiskAnsatz` potential
  near the midplane (1e-2 at |z| < 1e-3 h), Dehnen potential at r >> a,
  isochrone density at r >> b.


- `ShiftedPotentialGPU` accepted only CuPy positions; NumPy input now works
  (it is moved to the GPU, like the other modifiers).

- **Comoving host frame: flat-LCDM cosmology and the galactic-centre
  correction.**  A FIRE host potential is fitted in the *comoving* frame while
  orbits integrate in physical coordinates.  The change of variables is exact
  and the expansion terms cancel identically, leaving

  ```
  r'' = -grad(Phi)(r, t) - u_dot(t),
  ```

  where `u_dot = a x_com'' + H a x_com'` is the acceleration of the galactic
  centre itself.  It is the one term that does *not* cancel, and dropping it
  moves 5 Gyr orbit endpoints by tens of kpc.

  `nbody_streams.utils` gains the background — pure NumPy, no agama, no FIRE
  paths:

  ```python
  from nbody_streams.utils import FlatLCDM, comoving_to_physical, physical_to_comoving

  cosmo = FlatLCDM.from_snapshot_times(sim_dir)   # fits (h, Om) to snapshot_times.txt
  cosmo.time(a=1.0)                               # 13.79 Gyr, exact analytic inverse
  x, v_pec = physical_to_comoving(xv[:, :3], xv[:, 3:], t, cosmo)
  ```

  `FlatLCDM` is closed-form throughout — `a(t)`, `t(a)`, `H(a)` and `a''(a)` —
  which matters for `a''`, since differentiating a spline through tabulated
  `a(t)` twice gives errors of order the value itself.  Against
  `astropy.cosmology.FlatLambdaCDM` with `Tcmb0=0`, `a` agrees to 8e-12 and
  `t(z)` to 1.1e-10 Gyr across h in 0.5–0.8, Om in 0.15–0.5.  Radiation is
  omitted because gizmo's own background omits it: the m12i `snapshot_times.txt`
  a(t) matches this closed form to 5.2e-7, against 1.5e-3 for a
  radiation-inclusive model.  `FlatLCDM.static()` gives the degenerate `a = 1`,
  `H = 0` background, for which both transforms are the identity.

  `agama_helper` gains the FIRE-side pieces, which build `u_dot` and hand it to
  Agama as a `UniformAcceleration` component:

  ```python
  cosmo = FlatLCDM.from_snapshot_times(sim_dir)
  rot   = ah.read_rotation(sim_dir, nsnap=600)
  acc   = ah.center_acceleration(f"{sim_dir}/m12i_reg_spl_{{}}.txt", rot, cosmo)
  pot   = agama.Potential(host_evolving, acc)
  ```

  - `read_rotation` — the `(3, 3)` principal-axis rotation, taken as the last
    three uncommented rows rather than a fixed line offset, because m12m/m12f
    label the block with a comment that m12i/m12b omit.
  - `read_center_splines` / `write_center_splines` — the three comoving
    centre-of-mass splines.  The text form round-trips a `BSpline` bit for bit,
    survives scipy/numpy upgrades, and carries no code-execution risk on read,
    unlike a pickle.
  - `center_acceleration_table` / `write_center_acceleration` — the
    `(n_samples, 4)` table `[t, -u_dot]`, optionally with a one-section `.ini`
    beside it.
  - `center_acceleration(..., gpu=True)` returns a
    `PotentialGPU(type="UniformAcceleration", ...)`.  CPU, GPU, and the written
    `.ini` all interpolate the same table with Agama's regularized natural cubic
    spline, so their forces agree to machine precision.

  Two traps are documented at the call sites and in the docs: the kpc/Gyr^2
  conversion **divides** by `K^2` (multiplying is wrong by 9.4 percent), and the
  `.ini` timestamps, the acceleration table's time column, and
  `timestart`/`time` must share one time convention — mixing Gyr with Agama's
  `kpc/(km/s)` desynchronises the centre correction from the host.

  `docs/utils.md` and `docs/agama_helper.md` cover both halves;
  `tests/test_cosmology.py` and
  `nbody_streams/agama_helper/tests/test_comoving_host.py` add 34 tests.

- **Time-dependent `UniformAcceleration` on the GPU.**  `UniformAccelerationGPU`
  previously accepted only constant `ax/ay/az`, which meant the form actually
  used in practice — `agama.Potential(type='UniformAcceleration', file=accMW)`,
  the non-inertial MW-frame term from an infalling LMC — had no GPU equivalent.
  It now takes `file=`, accepting the same inputs Agama does:

  ```python
  accMW = np.loadtxt('accMW_McM17streams')     # (T, 4): t, ax, ay, az
  pot   = PotentialGPU(type='UniformAcceleration', file=accMW)
  F     = pot.force(xyz, t=-3.5)
  ```

  A `(T,4)` table is interpolated with a **natural** cubic spline plus Agama's
  Hyman (1983) regularization filter, reproducing `agama.Spline(t, a, reg=True)`
  to machine precision — deliberately *not* SciPy's default `not-a-knot` spline,
  which differs near the endpoints and around sharp jumps.  A `(T,7)` table
  `[t, a, da/dt]` uses a cubic Hermite spline.  Outside the tabulated range the
  acceleration is extrapolated linearly from the endpoint value and slope, as in
  Agama.  Accepted as an array or a file path, through `PotentialGPU(type=...)`,
  a `[Potential]` INI section (relative paths resolved against the INI), or a
  component dict.

  Interpolation is a CPU-side O(log T) lookup once per call, so a time-dependent
  instance costs a flat ~2–7 µs more per `force()` than a constant one,
  independent of N.  Verified against Agama CPU at ~1e-14 (potential) and
  ~1e-15 (force) in `tests/test_uniform_acceleration.py`.


- **Optional trailing time axis on the coefficient dataclasses.**
  `MultipoleCoefs` and `CylSplineCoefs` now hold either a single snapshot or a
  whole time series in the *same* class.  Time is always the last array axis
  and always optional; the new `times` field is appended last with default
  `None`, so every existing positional construction and every existing call
  keeps working unchanged.  `phi` becomes `(nR, n_lm, nt)` / `(nR, nz, nt)`
  when a time axis is present.

  There is no separate series reader and no separate series class:
  `read_coefs` / `read_mult_coefs` / `read_cylspl_coefs` gained a `times=`
  argument and a `group_name` that accepts a plain `str` (one snapshot,
  unchanged), `"all"`, or an explicit sequence of group names.  `source`
  additionally accepts an Agama Evolving `.ini` and a sequence of paths or raw
  coef strings.  Times resolve as: explicit argument, then the `.h5` root
  `times` dataset, then the `.ini` timestamps — never an invented index axis.

  New on both classes: `has_time_axis`, `n_times`, `copy`, `snapshot(i)` /
  `__getitem__`, `validate`, `with_times`, `to_coef_strings`, `to_coef_files`,
  `to_h5`, `to_evolving_ini`, `materialize_potential`; `column(l, m)` on
  Multipole.  New module-level `stack_coefs(items, times)`.
  `load_agama_evolving_potential` accepts a coef object carrying a time axis
  and a `Sequence[Coefs | str]`.

  Grids and labels are never interpolated: stacking snapshots whose `R_grid`,
  `z_grid`, `lm_labels`, `m_values` or header `metadata` differ is a hard
  error, as is mixing expansion types.  Direct field assignment stays legal and
  `validate()` catches the damage, naming the offending field and both shapes;
  it runs at the top of every write and materialize entry point.

- **`refine_times` and `spline_resample_coefs`** (`agama_helper._fire`) —
  opt-in cubic-spline resampling of a coefficient time series onto an arbitrary
  new time grid, built on `agama.Spline`.  The package itself never
  interpolates coefficients; these are a convenience wrapper around
  `with_times`.  `agama.Spline` is a *natural* cubic spline:
  `scipy.interpolate.CubicSpline` matches it to ~4e-16 only with
  `bc_type="natural"`, while scipy's default `"not-a-knot"` differs by up to
  ~6e-3 relative near the endpoints on real coefficient series, so no scipy
  fallback is applied.  `refine_times` subdivides each interval rather than
  using a global `linspace`, which keeps the original nodes — FIRE snapshot
  cadence is uneven (~12x spread on m12i).

- **`examples/coef_time_axis.ipynb`** — end-to-end walkthrough on a
  301-snapshot potential: reading, round-trips, materialization, the GPU fast
  path, zeroing across a series, and spline resampling.  Point `POT_DIR` (or
  `NBODY_STREAMS_POT_DIR`) at your own coefficient archives; the models are not
  shipped with the package.


- **`agama_helper` no longer needs CuPy to import.**  CuPy is an optional extra
  (`nbody_streams[cuda]`), but `agama_helper/__init__.py` imported
  `PotentialGPU` from `_potential.py`, which raised `ImportError` at module
  level when CuPy was absent.  On a CPU-only install that took the whole
  subpackage down: the guard in `nbody_streams/__init__.py` swallowed the error
  and `nbody_streams.agama_helper` simply did not exist, so a user who only
  wanted `read_coefs` or `load_agama_potential` — neither of which touches the
  GPU — got an `AttributeError` with no hint about the cause.

  CuPy access now goes through `agama_helper/_cupy.py`, which exports the real
  module when available and a stub otherwise.  The stub raises a descriptive
  `ImportError` (naming `pip install 'nbody_streams[cuda]'`) on attribute
  access, except for the kernel constructors — `ElementwiseKernel`,
  `RawKernel`, `RawModule`, `ReductionKernel`, `fuse` — which return a
  placeholder that raises only when the kernel is called.  That exception is
  what lets `_analytic_potentials.py`, with ~35 module-level
  `cp.ElementwiseKernel` definitions, import on a CPU-only box.  Instantiating
  any GPU potential fails immediately via `_GPUPotBase.__new__`, rather than
  deep inside a kernel launch.

  `agama_helper.CUPY_AVAILABLE` reports whether the GPU paths are usable.
  Nothing changes on a GPU install.  `tests/test_no_cupy.py` runs the CPU-only
  import and round-trip checks in a subprocess with `import cupy` blocked.

- **`file=` was silently dropped for `UniformAcceleration`.**
  `PotentialGPU(type='UniformAcceleration', file=acc)` ignored `file=` — only
  `CylSpline` and `Multipole` honoured it — and returned a zero-acceleration
  no-op instead of raising.  Simulations built this way ran with no reflex
  acceleration at all, with nothing in the output to indicate it.

- **`center=` and `scale=` used the wrong cubic spline.**
  `ShiftedPotentialGPU` interpolated time-varying centers with
  `scipy.interpolate.CubicSpline(bc_type='not-a-knot')` and `ScaledPotentialGPU`
  did the same for `scale`/`ampl`.  Agama reads `center=`, `scale=` and the
  `UniformAcceleration` table through one `readTimeDependentArray`, which builds
  a **natural** cubic spline with the Hyman (1983) regularization filter — a
  different curve.  On a 40-sample LMC-like trajectory the two differed by up to
  44 pc in position (186 pc at 20 samples, sub-pc by ~300); the discrepancy grows
  as the trajectory is subsampled, and the docstring's own example subsamples by
  100.  All three inputs now share one `_AgamaTimeSpline`, matching
  `agama.Spline(..., reg=True)` to machine precision, with Agama's linear
  extrapolation beyond the endpoints.  The `(T,7)` Hermite path is unchanged in
  kind.  As a side effect the interpolation is ~3x cheaper per call (1.3–1.9 µs
  vs 3.9–5.4 µs), since it avoids SciPy's per-call array overhead.

  The pre-existing tests only asserted that `ShiftedPotentialGPU` came back from
  the factory and never compared trajectory values against Agama, so nothing
  caught this; `tests/test_time_modifiers.py` now covers `center=`, `scale=` and
  the combined stack numerically.

  **This changes results** for any run using a time-varying `center=` or
  `scale=`.

- **`PotentialGPU(agama_pot)` returned the Agama CPU object unchanged.**
  The duck-typed "already a GPU potential" pass-through (`.potential` and
  `.force` are callable) matched `agama.Potential` first, shadowing the
  conversion branch below it and making that branch dead code.  Every
  documented `PotentialGPU(<agama.Potential>)` call — including
  `PotentialGPU(agama.Potential(type='Spheroid', ...))` in the docs — silently
  produced a CPU potential.  Agama potentials are now matched before the
  pass-through, so exportable types (Multipole, CylSpline, Spheroid, King)
  convert as documented and Agama analytic types raise the existing explanatory
  error instead of quietly degrading to CPU.

- **`read_cylspl_coefs` was section-blind.**  An Agama CylSpline export carries
  three sections — `#Phi`, `#dPhi/dR` and `#dPhi/dz` — each repeating the full
  set of `\t#m` blocks.  The parser scanned every `#m` line across the whole
  file and overwrote `m_start[m]` each time, so it landed on the *last*
  section: `phi` silently held the `dPhi/dz` table and `m_values` came back
  duplicated (`[0,0,0,2,2,2,4,4,4]` on a real `mmax=4` export), with no
  exception raised.  The stream is now split on the section markers before the
  `#m` blocks are scanned, and the new `dphi_dR` / `dphi_dz` fields hold their
  own sections.

  **This changes existing CylSpline results** for any file with more than one
  section — i.e. anything produced by `fit_potential` via `Potential.export()`.
  `#Phi`-only files (including the 2021-era FIRE archives) parse exactly as
  before and give `dphi_dR is None` / `dphi_dz is None`.

- **`read_coefs` mis-paired stored times with an explicit `group_name`.**  The
  fallback to the archive's root `times` dataset used file order, so an
  explicit group list that reordered the archive silently paired every snapshot
  with the wrong time (lengths matched, so nothing raised).  Each requested
  group's time is now taken from its canonical sorted position, and subsetting
  works too.

- **`zeroed()` shared the `times` array with its parent**, so relabelling the
  filtered copy rewrote the original's time labels.

- **`to_coef_files` / `to_h5` silently collapsed a series** when `name_fmt` /
  `group_fmt` did not vary with the time index — every time overwrote the last,
  and `to_coef_files` returned N identical paths.  A collapsing template is now
  a hard error.

- **GPU-tree snapshot schedule now matches the direct/CPU backends.**
  `run_nbody_gpu_tree` derived its output cadence from
  `snap_every = max(1, n_steps // snapshots)` and saved whenever
  `current_step % snap_every == 0`.  When `snapshots` did not divide the step
  count this wrote the wrong number of datasets and stopped short of
  `time_end` — e.g. `time_start=7.90065004, time_end=13.799, dt=5e-4`
  (`n_steps=11797`) with `snapshots=300` gave `snap_every=39`, **303**
  datasets, and a last snapshot at step 11778 instead of 11797.  The tree
  backend now builds the same `snapshot_steps =
  np.round(np.linspace(0, n_steps, snapshots))` array as `run_nbody_gpu`
  (`nbody_streams/run.py`) and drains it with the same
  `while snapshot_counter < len(snapshot_steps) and current_step >=
  snapshot_steps[snapshot_counter]` loop, including the initial-step save and
  `np.searchsorted(..., side="left")` resume for `continue_run=True`.
  Result: exactly `snapshots` datasets, 0-based ids `000..snapshots-1`
  (unchanged — `ParticleReader` depends on 0-based ids), last snapshot at
  `time_end`, and snapshot ids/times identical to the direct-sum backend for
  the same `(time_start, time_end, dt, snapshots)`.  `snap_every` is gone and
  the verbose banner no longer reports it.
- New regression test `tests/test_snapshot_schedule.py` runs both GPU
  backends over the same interval and asserts identical ids, exact count, and
  matching `snap_time` attributes — covering the non-dividing 11797/300 case
  and `snapshots=1`.

## [2.3.0] - 2026-05-12

### Added

- **Chandrasekhar dynamical friction** — `dynamical_friction=True` in
  `run_simulation` applies BT2008 eq. 8.13 DF to the satellite CoM.
  Requires `external_potential`; raises `ValueError` otherwise.
- **`nbody_streams/_chandrasekhar.py`** — internal module (not part of the
  public API):
  - `compute_sigma_r(pot, t_eval, grid_r)` — quasispherical DF → Jeans
    fallback velocity-dispersion profile.
  - `_jeans_sigma_r()` — Jeans-equation sigma(r) numerical integration
    (private helper).
  - `_shrinking_sphere_com()` — iterative shrinking-sphere CoM estimator
    (private).
  - `chandrasekhar_friction()` — BT2008 eq. 8.13 core formula.
  - `make_df_force_extra(pot, M_sat, ...)` — factory returning a
    `force_extra` closure with predictor-corrector CoM tracking.
    Advanced users: `from nbody_streams._chandrasekhar import make_df_force_extra`.
- **`force_extra` hook** in `run_nbody_gpu`, `run_nbody_cpu`, and
  `run_nbody_gpu_tree` — `callable(pos, vel, masses, t) -> (N, 3)`;
  on GPU paths `pos`/`vel` are CuPy arrays.
- **PerformanceWarning** emitted when total satellite mass exceeds
  `1e10 M_sun` and `external_potential` is set but `dynamical_friction=False`.
- **`nbody_streams.agama_helper`** properly exported as a subpackage in
  `nbody_streams/__init__.py`; accessible as `nb.agama_helper`.
- **`docs/dynamical_friction.md`** — new reference page covering the
  Chandrasekhar formula, Coulomb logarithm modes, core-stalling suppression,
  sigma(r) computation, CoM detection, all `df_*` kwargs, timescale table,
  and caveats.

### Changed

- `fast_sims/_common.py`: replaced hardcoded MW sigma fallback with the
  Jeans-equation integrator from `_chandrasekhar`.
- `docs/main.md`: `dynamical_friction` parameter row updated (removed
  "Not yet implemented"); new "Dynamical friction kwargs" subsection added;
  `PerformanceWarning` table updated with the mass-threshold row.
- `README.md`: "Caveats and known limitations" section updated with working
  `dynamical_friction=True` example, `agama_helper` note, and
  `make_df_force_extra` advanced-user note.

### Changed

- **`utils` spherical grid generators** — `spherical_spiral_grid` (file-backed)
  replaced by `fibonacci_sphere_grid(num_pts, ...)` (fully computed, no data file).
  `uniform_spherical_grid` signature updated: `num_pts` is now the first required
  positional argument; `proj` (case-insensitive, default `'cart'`) and `seed`
  (default 42) added to both functions.  `spherical_grid_unit.xyz` data file removed.

### Fixed

- `dynamical_friction=True` in `run_simulation` no longer raises
  `NotImplementedError`.

## [2.2.0] - 2026-03-24

### Added

- **`nbody_streams.agama_helper` submodule** — secondary utilities for fitting,
  storing, modifying, and loading Agama expansion-based potentials (Multipole
  and CylSpline BFEs).  Sets `agama.setUnits(mass=1, length=1, velocity=1)` at
  import time (graceful no-op when agama is not installed).

  **Coefficient dataclasses** (`MultipoleCoefs`, `CylSplineCoefs`):
  - Structured in-memory representation of Agama coefficient tables.
  - `MultipoleCoefs` — R-grid, (l,m) labels, Φ and ∂Φ/∂r tables.
    Analysis: `radial_power(l)`, `total_power(l)`.
    `zeroed(keep_lm)` accepts int l (keep all m for that l) or (l,m) tuples; mixed forms supported.
  - `CylSplineCoefs` — per-m 2-D spline tables.
    `zeroed(keep_m, include_negative=True)`.
  - Both: `.to_coef_string()` for lossless round-trip back to Agama text format.
  - `generate_lmax_pairs(lmax, mmax)` utility.

  **Unified reading API** (`read_*` → coef data):
  - `read_coefs(source, group_name="snap_000")` — single entry point; auto-detects
    Multipole vs CylSpline; transparently accepts a plain-text `.coef_mult` /
    `.coef_cylsp` file, an HDF5 archive, or a raw coefficient string.
  - `read_coef_string(source, group_name)` — return the raw UTF-8 text only.

  **HDF5 I/O** (`write_*`):
  - `write_coef_to_h5(h5_path, coef_string, group_name, ...)` — store one snapshot
    in an HDF5 group with optional metadata attributes.
  - `write_snapshot_coefs_to_h5(snapshot_ids, patterns, h5_paths, times=None, ...)`
    — batch-pack many snapshots; optionally embeds simulation times in the archive
    (`"times"` dataset) so `load_agama_evolving_potential` can be called without
    explicit times.

  **Agama potential loading** (`load_*` → `agama.Potential`):
  - `load_agama_potential(source, ...)` — single-snapshot loader; accepts a file,
    HDF5 archive, raw string, or a `MultipoleCoefs` / `CylSplineCoefs` dataclass
    directly.  `keep_lm_mult` / `keep_m_cylspl` for in-memory harmonic filtering;
    raises `TypeError` with a clear message on type mismatch or if an Evolving config
    is passed by mistake.
  - `load_agama_evolving_potential(source, times=None, ...)` — time-varying potential
    from an **HDF5 archive** or a native Agama **Evolving `.ini` file**; times may be
    embedded in the archive or parsed from the `.ini`; `keep_lm_mult` / `keep_m_cylspl`
    applied to every snapshot in memory.
  - `create_evolving_ini(times, coef_paths, output_path)` — write an Agama Evolving
    `.ini` config from explicit file paths.

  **`center` parameter** (all load functions) now handles:
  - Length-3 sequence `[x, y, z]` — static centre passed directly.
  - (N, 4) array `[time, x, y, z]` — time-varying; materialised to a temp file.
  - (N, 7) array `[time, x, y, z, vx, vy, vz]` — time-varying with velocities.
  - File path (str or Path) — passed through to Agama as-is.
  All temporary files are cleaned up in `finally` blocks even on failure.

  **FIRE-simulation helpers** (isolated in `_fire.py`):
  - `read_snapshot_times(sim_dir)` — reads `snapshot_times.txt` with robust
    header-driven + statistical column detection; pandas is a lazy optional
    dependency (raises `ImportError` with install hint if absent).
  - `create_fire_evolving_ini(sim_dir, model_pattern, output_filename, snap_range)`.
  - `load_fire_pot(sim_dir, nsnap, lmax=4, keep_lm_mult=None, keep_m_cylspl=None,
    include_negative_m=True, ...)` — renamed params from previous internal versions.

  **Potential fitting** (`_fit.py`):
  - `create_snapshot_dict(pos_dark, mass_dark, pos_star, mass_star, ...)`.
  - `fit_potential(snap, nsnap, sym, lmax, rmax_sel, save_dir, ...)`.

- **`docs/agama_helper.md`** — detailed reference documentation for the
  `agama_helper` submodule (Sphinx/MyST-compatible structure for future
  readthedocs integration).
- **`docs/index.md`** — top-level docs index.

### Changed

- `setup.cfg` and `nbody_streams/__version__.py` bumped from **2.1.0** → **2.2.0**.
  (`__version__.py` was also corrected from the stale `2.0.0` value.)

### Upgrade Notes

No breaking changes.  The `agama_helper` submodule is independent of all existing
simulation machinery.  Required dependencies (`numpy`, `h5py`) are already in the
package; `agama` is an optional extra; `pandas` is only needed for
`read_snapshot_times`.

## [2.1.0] - 2026-03-07

### Added

- **SPH surface-density renderer** -- new `nbody_streams/viz/sph_kernels.py` module.
  - `render_surface_density(x, y, mass, ...)` -- unified entry point with automatic GPU
    (Numba CUDA + CuPy KDTree) -> CPU (Numba `prange` + SciPy KDTree) fallback.
    Exposed at `nbody_streams.viz.render_surface_density`.
  - `get_smoothing_lengths(pos, k_neighbors, ...)` -- per-particle smoothing lengths
    via k-NN; GPU-accelerated with CuPy KDTree and transparent CPU fallback.
    Exposed at `nbody_streams.viz.get_smoothing_lengths`.
  - `render_cpu` / `render_gpu` -- low-level Numba-parallel / CUDA splatting kernels
    (direct use optional; `render_surface_density` is the recommended entry point).
  - 2-D cubic-spline SPH kernel (40 / (7*pi*h^2) normalisation) on both CPU and GPU.
  - `verbose=False` on all public SPH functions; GPU fallback events raise
    `RuntimeWarning` regardless of verbosity.
- **`examples/density_methods_comparison.ipynb`** -- notebook comparing `'histogram'`,
  `'gauss_smooth'`, and `'sph'` rendering on the included example dark-matter stream
  data (`nbody_streams/data/example_nbody_dm_stream.npz`).

### Changed

- **`plot_density` refactored** -- cosmological and Gizmo-style dependencies removed;
  API is now purely nbody_streams-native.
  - Removed parameters: `part`, `host_props`, `spec_ind`, `cosmo_box`.
  - `pos=(N,3)` and `mass=(N,)` are now explicit keyword arguments.
  - New `snap` parameter accepts a `ParticleReader` snapshot directly; positions and
    masses are extracted from `snap[spec]`.
  - `no_bins` renamed to `resolution` (pixels per axis).
  - New `gridsize` parameter (total size in data coordinates; grid spans
    `[-gridsize/2, gridsize/2]`) replaces the old `grid_len`.  Default ``200.0`` kpc.
  - `gauss_convol: bool` replaced by `method: str` with three choices:
    - `'sph'` *(new default)* -- physics-motivated SPH kernel splatting.
    - `'gauss_smooth'` -- 2-D histogram + Gaussian filter (`smooth_sigma` pixels).
    - `'histogram'` -- raw 2-D mass histogram divided by pixel area.
  - `arch`, `k_neighbors`, `chunk_size` moved to `**kwargs` (advanced options, still
    documented; `smooth_sigma` remains an explicit parameter).
  - `return_dens=True` now returns the method-specific density before log10 is applied.
  - Scale bar: `scale_size` is directly in kpc data units; cosmo correction removed.
- **`sph_kernels.py` API aligned** with `plot_density`:
  - `res` renamed to `resolution`; `grid_len` replaced by `gridsize` (total size in
    data coordinates; grid spans `[-gridsize/2, gridsize/2]`).  Default ``200.0``.
  - `k` (public) renamed to `k_neighbors` in `get_smoothing_lengths` and
    `render_surface_density`.
  - All public functions have `verbose: bool = False`.
  - GPU fallback and OOM events now raise `RuntimeWarning` (were silent prints).
  - All non-ASCII characters removed from source.
- `nbody_streams.viz` now exports `render_surface_density` and `get_smoothing_lengths`
  alongside the existing plot functions.
- Version bumped to **2.1.0**.

### Removed

- `plot_density`: `part`, `host_props`, `spec_ind`, `cosmo_box`, `gauss_convol`,
  `no_bins`, `grid_len` parameters (replaced by `gridsize`, `resolution`, `method`).

## [2.0.0] - 2026-02-28

### Added

- **GPU Barnes-Hut tree-code** — new `nbody_streams.tree_gpu` subpackage.
  - C++/CUDA shared library (`libtreeGPU.so`) implementing a GPU Barnes-Hut tree
    with monopole + quadrupole moments, per-particle softening (max convention),
    and auto-detected GPU architecture.  Build with `make -j$(nproc)` inside
    `nbody_streams/tree_gpu/`.
  - `tree_gravity_gpu(pos, mass, eps, G, theta, ...)` — one-shot force + potential
    computation; accepts scalar or per-particle softening.
  - `TreeGPU(N, eps, theta)` — pre-allocated tree handle for time-stepping loops
    (saves ~27 ms of GPU malloc/free overhead per step).
  - `cuda_alive()` — lightweight CUDA context health check via `cudaGetLastError()`;
    zero GPU overhead, no synchronisation.
  - `run_nbody_gpu_tree(phase_space, masses, ...)` — KDK leapfrog integrator using
    the GPU tree code; same call signature as `run_nbody_gpu`.
    - `_StepWatchdog` background thread: fires `KeyboardInterrupt` in the main
      thread if any integration step exceeds `step_timeout_s` seconds, protecting
      against deadlocked CUDA kernels.
    - Restart/snapshot I/O is fully compatible with the existing nbody_streams
      HDF5 format.
    - Supports `external_potential` (Agama) and multi-species via `species=` kwarg.
  - `nbody_streams/tree_gpu/tests/` — self-contained test suite (accuracy, API
    timing, comprehensive validation, cross-comparison with direct-sum).
- `run_simulation(..., architecture='gpu', method='tree')` now dispatches to
  `run_nbody_gpu_tree` (previously raised `NotImplementedError`).
- `examples/mw_stability.ipynb` — end-to-end Milky Way stability test (2M
  particles, 5 Gyr, GPU tree, multi-species IC from Agama).
- `examples/plummer_stability.ipynb` — Plummer sphere energy conservation test.
- `setup.cfg`: added `gpu` extra (`cupy-cuda12x`); `tree_gpu` package data
  (`*.cu`, `*.h`, `Makefile`, `libtreeGPU.so`).

### Changed

- `sim.py`: `architecture='gpu', method='tree'` route now works (dispatches to
  `run_nbody_gpu_tree`).  `ImportError` is raised if `libtreeGPU.so` is not built
  yet, with build instructions in the message.
- `nbody_streams/__init__.py`: tree_gpu symbols exposed at top level when the
  shared library is built (`tree_gravity_gpu`, `TreeGPU`, `cuda_alive`,
  `run_nbody_gpu_tree`, `_TREE_GPU_AVAILABLE`).
- README: GPU tree section (build, API, watchdog); updated package table and
  "Under the hood" implementation table.

## [1.3.0] - 2026-02-24

### Added

- **Multi-species simulation support** — arbitrary number of particle types (dark matter, stars, gas tracers, black holes, …) in a single run.
  - `Species` dataclass (`name`, `N`, `mass`, `softening`) with `Species.dark()` and `Species.star()` convenience constructors; scalar or per-particle mass/softening.
  - `run_simulation(phase_space, species, ..., architecture='cpu'|'gpu', method='direct'|'tree')` — unified high-level entry point; returns `dict[str, ndarray]` keyed by species name.
  - `PerformanceWarning` emitted automatically when particle counts exceed recommended thresholds (CPU direct >20k, GPU direct >500k, any >2M).
  - `nbody_streams.species` module exposing `Species`, `PerformanceWarning`, and internal helpers.
  - `nbody_streams.sim` module containing `run_simulation`.

- **Smart HDF5 snapshot storage** — uniform mass/softening stored as a scalar dataset; variable (per-particle) stored as a compressed `m_array`/`eps_array` dataset.

- **New HDF5 schema** for multi-species snapshots — `properties.attrs['n_species']` and `properties.attrs['species_names']`; each species in its own HDF5 group.

- **Enriched restart files** — species names, per-species N, combined mass and softening arrays stored alongside phase-space data; old restart files load cleanly (missing keys return `None`).

- **Physics test suite** (`tests/test_physics.py`, 24 tests):
  - Energy and momentum conservation for old API (`run_nbody_cpu`, devel-equivalent) and new API (`run_simulation`).
  - Multi-species energy and momentum conservation (2-species and 3-species).
  - Regression suite: devel-style trajectory vs feat-multi_spec trajectory agree to `rtol=1e-5`.
  - IO round-trip: final returned array matches last written snapshot.
  - GPU conservation tests (auto-skipped without CuPy).

- **`examples/run_simulation.ipynb`** — end-to-end notebook demonstrating single-species (Globular Cluster) and multi-species (Dwarf Galaxy: DM + Stars + Gas) workflows with visualisation.

### Changed

- **`ParticleReader` (backward-compatible rewrite)**:
  - Detects HDF5 format automatically: presence of `n_species` attribute → new multi-species schema; absence → legacy dark/star schema.
  - Populates `reader.species_list: list[Species]` for any format.
  - `read_snapshot()` returns `part.species: dict[str, dict]` as the primary API.
  - Legacy attributes (`part.dark`, `part.star`, `reader.num_dark`, `reader.mass_dark`, …) remain fully functional — no code changes required for existing workflows.
  - `extract_orbits` returns `orbits.species` dict plus `orbits.dark`/`orbits.star` aliases.

- **`make_plummer_sphere` overhaul**:
  - Default units changed to physical (kpc/km/s/Msun): `M_total=10_000` Msun, `a=0.01` kpc.
  - Added `G` parameter (defaults to `G_DEFAULT`) so the virial velocity scale is computed in physical units.
  - Rejection sampling now uses the correct theoretical envelope `h_max = 0.09375`; velocity direction sampling switched to the cosine form for isotropy.
  - Centre-of-mass and centre-of-momentum correction applied before returning.
  - `masses` returned as `float64` (was `float32`).
  - Improved docstring (references Aarseth, Henon & Wielen 1974).

- **`run_nbody_gpu` / `run_nbody_cpu`** — added optional `species: list[Species] | None = None` parameter (default `None` preserves full backward compatibility); snapshot and restart kwargs now built once from species context.

- **README** — multi-species overview, `Species` parameter table, `run_simulation` signature, single-species (Globular Cluster) and multi-species (Dwarf Galaxy) worked examples; package overview table updated.

### Fixed

- `_load_restart` now returns an 8-tuple; callers unpack via `[:4]` so both old (4-element) and new (8-element) restart files load without error.

## [1.2.0] - 2026-02-14

### Added
- **`nbody_streams.fast_sims` subpackage** — fast stream-generation methods as lightweight alternatives to full N-body integration (requires AGAMA).
  - `create_particle_spray_stream` — particle-spray method with Chen+2025 (default) or Fardal+2015 initial conditions.
  - `run_restricted_nbody` — restricted (collisionless) N-body with an evolving progenitor potential rebuilt from bound particles at each step.
  - `create_ic_particle_spray_chen2025` / `create_ic_particle_spray_fardal2015` — standalone IC generators for custom workflows.
- Support for **custom stripping times** (`time_stripping`) in particle spray, enabling episodic / pericenter-weighted particle release with automatic strict-monotonicity guard rails at floating-point precision.
- Support for **subhalo perturbers** on a self-consistent orbit in the host potential (NFW profile), available in both particle spray and restricted N-body methods.
- Optional **dynamical friction** on the progenitor orbit (Chandrasekhar formula with core-stalling suppression).
- `fit_dehnen_profile` and `fit_plummer_profile` utilities with input validation.
- `nbody_streams.coords` subpackage — coordinate transforms and stream-to-observable conversions.
- `nbody_streams.viz` subpackage — mollweide projections, surface density, stream evolution plots.

## [1.1.0] - 2026-02-08

### Added
- Float4 vectorized memory loads for float32 kernels (3x performance improvement)
- Comprehensive Newton's 3rd Law test suite (`tests/test_newtons_third_law.py`)
- Kahan summation variants with float4 support for all kernels (forces and potential)
- Branch-free kernel implementations using switch statements
- Detailed documentation on float32 precision limitations at small scales
- Performance benchmarking framework in `fields.py`
- Best practices guide for unit scaling with AGAMA Plummer spheres

### Changed
- **TILE_SIZE reduced from 256 to 128** for better GPU occupancy on modern GPUs
- Kernel selection now uses switch statements instead of if/else chains (eliminates branch divergence)
- Self-interaction masking now branch-free (multiplication by 0/1 instead of continue)
- Optimized mathematical operations (use rsqrt where possible, reduced divisions)
- Updated all potential kernels to match force kernel optimizations

### Fixed
- **Critical bug**: Strided array views in `skip_validation` path now properly converted to contiguous arrays
- Float64 force calculation accuracy restored (was affected by CuPy disk cache)
- Memory layout issues when converting NumPy arrays to CuPy
- Jupyter kernel caching issues documented with workarounds

### Performance
- Float32 force computation: **8.0ms → 2.3ms** (3.5x speedup, N=10,240 particles, RTX 3080)
- Float32_kahan: **8.1ms → 2.4ms** (3.4x speedup)
- Memory bandwidth utilization: **99% of theoretical peak** (760 GB/s)
- Throughput: **45.7 Ginteractions/s** for float32 (was 12.9)
- Energy conservation: **<0.001% drift** over 20 dynamical times (all precision modes)

### Documentation
- Added comprehensive analysis of float32 precision vs scale
- Documented three workflow options (scaling, as-is, float64)
- Added comparison: direct N-body vs tree methods for energy conservation
- Included production-ready code examples with AGAMA integration

## [1.0.0] - 2025-XX-XX

### Added
- Initial GPU N-body force and potential computation with CUDA/CuPy
- CPU fallback implementation using Numba (multithreaded)
- Support for multiple softening kernels:
  - Newtonian (regularized 1/r³)
  - Plummer
  - Dehnen k=1 and k=2 (C2/C4 corrections)
  - Spline (Monaghan 1992, compact support)
- Three precision modes: float32, float32_kahan, float64
- Leapfrog integrator for symplectic time evolution
- AGAMA external potential integration
- Snapshot and restart file management (HDF5)
- Particle reader utilities for analysis
- Basic test suite

### Features
- Direct O(N²) computation with tiled shared memory optimization
- Validation and error handling for all input arrays
- Automatic GPU detection and fallback to CPU
- Configurable time-stepping and snapshot intervals
- Support for both CPU and GPU arrays (NumPy/CuPy)

---

## Version History

- **2.3.0** (2026-05-12): PotentialGPU external_potential integration, Chandrasekhar DF + PotentialGPU compatibility, fibonacci_sphere_grid, utils API refresh
- **2.2.0** (2026-03-24): agama_helper submodule (Multipole/CylSpline BFE fitting, HDF5 I/O, in-memory filtering, evolving potentials)
- **2.0.0** (2026-02-28): GPU Barnes-Hut tree-code (`nbody_streams.tree_gpu`), `run_nbody_gpu_tree`, watchdog, `run_simulation` gpu+tree path
- **1.3.0** (2026-02-24): Multi-species simulation support, `run_simulation` API, ParticleReader rewrite, `make_plummer_sphere` overhaul
- **1.2.0** (2026-02-14): Fast stream-generation methods (particle spray, restricted N-body)
- **1.1.0** (2026-02-08): Float4 vectorization and major performance improvements
- **1.0.0** (2025-XX-XX): Initial release

---

## Upgrade Notes

### From 1.3.0 to 2.0.0

**No breaking changes — fully backwards compatible!**

**What you get:**
- `architecture='gpu', method='tree'` in `run_simulation` now works (previously raised `NotImplementedError`).
- Build `libtreeGPU.so` once to unlock the GPU tree backend:
  `cd nbody_streams/tree_gpu && make -j$(nproc)`
- `tree_gravity_gpu`, `TreeGPU`, `cuda_alive`, and `run_nbody_gpu_tree` available at the top level when the library is built.
- `_TREE_GPU_AVAILABLE` flag in `nbody_streams` indicates whether the library is loaded.
- Old `run_nbody_gpu` / `run_nbody_cpu` / `run_simulation` calls work unchanged.

### From 1.2.0 to 1.3.0

**No breaking changes** — fully backwards compatible!

**What you get:**
- Call `run_simulation(xv, [Species.dark(N, mass, softening)], ...)` instead of `run_nbody_gpu/cpu` for the new cleaner API.
- Old `run_nbody_gpu` / `run_nbody_cpu` calls work unchanged — nothing needs updating.
- Old HDF5 snapshot files and restart files are still read correctly.
- Multi-species systems (dark matter + stars + gas + …) are now first-class citizens.
- `make_plummer_sphere` now returns physically-scaled ICs by default (kpc/km/s/Msun); pass `M_total`, `a`, and `G` explicitly if you were relying on the old dimensionless defaults.

### From 1.1.0 to 1.2.0

**No breaking changes** — fully backwards compatible!

**New dependency:** AGAMA is required for `fast_sims` (optional extra: `pip install nbody_streams[agama]`).

**What you get:**
- Particle spray streams in seconds instead of hours
- Restricted N-body with automatic bound-mass tracking
- Subhalo perturbers on self-consistent orbits
- Custom episodic stripping with monotonicity guard rails

### From 1.0.0 to 1.1.0

**No breaking changes** - fully backwards compatible!

**Action items:**
1. Clear CuPy kernel cache: `rm -rf ~/.cupy/kernel_cache/*`
2. Reinstall: `pip install -e .` (if using editable install)
3. Restart Jupyter kernels if using notebooks

**What you get:**
- Automatic 3x speedup on float32 (no code changes needed)
- Better energy conservation at all scales
- More accurate Newton's 3rd Law

**Recommended for new projects:**
- Use unit scaling for AGAMA Plummer spheres (see documentation)
- Consider float32 instead of float32_kahan (marginal difference now)

---

## Future Roadmap

### Planned

- [ ] `feat-cuda_kernel`: RawKernel → RawModule, `kernels.cu`, CUDA 13 double4 workaround
- [ ] Additional integrators (RK4, Hermite)
- [ ] `agama_helper`: CylSpline analysis methods (power spectra analogous to `radial_power`)
- [ ] `agama_helper`: `_xmc.py` for XMC simulation potential conventions
- [ ] Full Sphinx / readthedocs documentation
