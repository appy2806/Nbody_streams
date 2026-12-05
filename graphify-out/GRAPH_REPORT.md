# Graph Report - Nbody_streams  (2026-12-05)

## Corpus Check
- 160 files · ~318,079 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 27 file(s) not represented in the graph (top: .ipynb 10, (none) 6, .ini 4)

## Summary
- 3963 nodes · 8656 edges · 260 communities (130 shown, 130 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 446 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `78c383f4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- _AnalyticBase
- sph_kernels.py
- _build_single
- _nfw_potential
- ParticleReader
- tree_gravity_gpu
- `nbody_streams.viz` — Visualization
- convert_coords
- numpy
- test_orbit.py
- test_fit_cylspline.py
- ndarray
- generate_stream_coords
- CylSplineCoefs
- tree_gravity_gpu
- CylSplineCoefs dataclass
- test_precision_edges.py
- test_phase2_analytic.py
- PotentialGPU
- Species
- buildTree.cu
- test_newtons_third_law.py
- nbody_streams/__init__.py
- .radial_power
- test_fit_multipole.py
- `nbody_streams.utils` — Analysis Utilities
- fit_dehnen_profile
- _fit_multipole.py
- load_agama_evolving_potential
- create_evolving_ini
- Treecode.h
- Treecode
- kpc km/s Msun unit system
- create_snapshot_dict
- .dark
- test_coords.py
- _CoefTimeAxisMixin
- test_multipole_nonuniform.py
- _emit_performance_warnings
- `nbody_streams.agama_helper`
- Changelog
- _fire.py
- spray.py
- AGAMA_GPU
- _isothermal_potential
- .G
- _random_xv
- .force
- r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I
- test_fast_sims_gpu.py
- test_multipole_edges.py
- treewalk_warp
- treeGPU_interface.cu
- Ellipsoidal radius and particle selection (numba-accelerated).      Computes the
- run.py
- cuda_mem
- Generate num_pts points on a sphere using the Fibonacci spiral.      Points are
- Implementation internals
- _dpsi_table
- computeMultipoles.cu
- load_agama_potential
- create_particle_spray_stream
- Particle4
- test_analytic_precision.py
- _find_cudart
- .alloc
- make_df_force_extra
- ScaledPotentialGPU
- CylSplinePotentialGPU
- test_cylspline_agama.py
- warnings
- transforms.py
- EvolvingPotentialGPU
- agama
- main.py
- vec<4,float>
- plot_density
- test_multipole_precision.py
- test_no_cupy.py
- Writers and materialization
- tree_gravity_gpu
- os
- GPU potential evaluation (PotentialGPU)
- FIRE helpers
- Dynamical friction
- cuda_primitives.h
- Quick-start workflow
- MultipoleCoefs
- agama_helper/__init__.py
- TestBoundCenterPhi
- TreeGPU
- UniformAccelerationGPU
- Quadrupole
- vector3
- Loading Agama potentials
- OrbDesc
- nbody_streams/__init__.py
- index.md
- plots.py
- Quick start
- TestPerturberWindowBoundaries
- OrbDPRKN8
- convert_vectors
- render_surface_density
- _cylspl_potential_kernel.cu
- test_direct_split.py
- test_phase3_cylspline.py
- ShiftedPotentialGPU
- plot_stream_evolution
- test_phase2_analytic.py
- get_smoothing_lengths
- mfit_angular
- Public API
- vec<3,float>
- _multipole_potential_kernel.cu
- _CPUBackend
- fit_double_spheroid_profile
- GroupData
- _MissingKernel
- .test_fallback_gives_reasonable_sigma
- Chandrasekhar dynamical friction
- _Tables
- AGAMA_GPU — Development Notes
- run_nbody_gpu
- _dwarf
- run_simulation
- Chandrasekhar dynamical friction
- _orbit_kernel.cu
- nbody_streams — Documentation
- CLAUDE.md
- PotentialGPU
- _chandrasekhar module
- FIRE simulation helpers
- force_extra hook
- libtreeGPU.so shared library
- load_agama_evolving_potential
- load_agama_potential
- matplotlib dependency
- graphify knowledge graph rules
- NBODY_UNITS constant
- fit_double_spheroid_profile
- make_df_force_extra
- cuda_alive
- MultipoleCoefs dataclass
- `nbody_streams.fields`
- `nbody_streams.nbody_io` — HDF5 Snapshot I/O
- nbody_streams Changelog
- read_coefs unified API
- render_surface_density SPH
- _StepWatchdog
- Unreleased feat-dynamicFric
- version 1.0.0 initial release
- version 1.1.0 float4 vectorization
- version 1.2.0 fast_sims
- version 1.3.0 multi-species
- version 2.0.0 GPU tree code
- version 2.1.0 SPH renderer
- version 2.2.0 agama_helper
- write_snapshot_coefs_to_h5
- create_fire_evolving_ini
- fit_potential
- load_agama_potential
- load_fire_pot
- read_coefs
- read_snapshot_times
- write_coef_to_h5
- write_snapshot_coefs_to_h5
- _bound_center_phi
- core-stalling suppression
- make_df_force_extra
- _shrinking_sphere_com
- sigma(r) jeans method
- sigma(r) local_circular method
- sigma(r) quasispherical method
- Kahan compensated summation
- nbody_streams Documentation Index
- ParticleReader class
- ndarray
- G_DEFAULT constant
- empirical_circular_velocity_profile
- empirical_velocity_dispersion_profile
- fit_plummer_profile
- Morton Z-curve sort
- render_cpu SPH kernel
- render_gpu SPH kernel
- add_perturber subhalo
- create_ic_particle_spray_chen2025
- create_particle_spray_stream
- dynamical friction progenitor orbit
- create_ic_particle_spray_fardal2015
- run_restricted_nbody
- custom stripping times
- truncated NFW perturber profile
- run_restricted_nbody
- _GPUBackend
- _fit_cylspline.py
- ScaledPotentialGPU
- _LogDensityFit
- OrbSys
- _SplineApproxFit
- _potential.py
- OrbDOP853
- test_zero_pruning.py
- .zeroed
- timing_sweep.py
- host_gpu
- CompositePotentialGPU
- test_basic.py
- OrbFrame
- xyz
- Agama external potential integration
- CPU direct N-body backend
- CPU tree FMM backend falcON
- GPU direct N-body backend
- GPU Barnes-Hut tree backend
- KDK symplectic leapfrog integrator
- make_plummer_sphere
- nbody_streams package
- ParticleReader
- PerformanceWarning
- Species
- nbody_streams.agama_helper subpackage
- nbody_streams.coords subpackage
- nbody_streams.cuda_kernels subpackage
- nbody_streams.fast_sims subpackage
- nbody_streams.fields subpackage
- nbody_streams.io subpackage
- nbody_streams.run subpackage
- nbody_streams.sim subpackage
- nbody_streams.species subpackage
- nbody_streams.tree_gpu subpackage
- nbody_streams.utils subpackage
- nbody_streams.viz subpackage
- h5py dependency
- numba dependency
- numpy dependency
- scipy dependency
- TestAgamaOrbitCompat
- buildTree phase
- CellData data structure
- computeForces phase
- computeMultipoles phase
- ctypes interface _force.py
- libtreeGPU.so
- makeGroups phase
- Particle4 data structure
- Quadrupole tensor data structure
- run_nbody_gpu_tree
- _StepWatchdog
- tree_gravity_gpu
- TreeGPU handle
- test_multi_species.py
- Reading API
- timing_sweep.py
- LogHaloPotentialGPU
- __init__.py
- Species dataclass

## God Nodes (most connected - your core abstractions)
1. `PotentialGPU()` - 117 edges
2. `Treecode` - 77 edges
3. `MultipolePotentialGPU` - 63 edges
4. `tree_gravity_gpu()` - 61 edges
5. `read_coefs()` - 60 edges
6. `Species` - 57 edges
7. `fit_cylspline_gpu()` - 41 edges
8. `load_agama_potential()` - 41 edges
9. `run_nbody_gpu_tree()` - 40 edges
10. `SpheroidPotentialGPU` - 39 edges

## Surprising Connections (you probably didn't know these)
- ``convert_to_vel_los`` --references--> `convert_to_vel_los()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/transforms.py
- ``convert_coords`` --references--> `convert_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/transforms.py
- ``generate_stream_coords`` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py
- ``get_observed_stream_coords`` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py
- ``nbody_streams.coords` — Coordinate Transforms` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py

## Import Cycles
- 2-file cycle: `nbody_streams/agama_helper/_coefs.py -> nbody_streams/agama_helper/_load.py -> nbody_streams/agama_helper/_coefs.py`

## Communities (260 total, 130 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.07
Nodes (13): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationNewAPI (+5 more)

### Community 1 - "_AnalyticBase"
Cohesion: 0.20
Nodes (4): _AnalyticBase, AnalyticPotentialGPU(), _prep_xyz(), _squeeze()

### Community 2 - "sph_kernels.py"
Cohesion: 0.10
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 3 - "_build_single"
Cohesion: 0.23
Nodes (3): _build_single(), _rotate_sym6(), _RotatedBase

### Community 5 - "ParticleReader"
Cohesion: 0.11
Nodes (4): _make_times_ns(), ParticleReader, _worker_write_shared_multi(), TestParticleReaderBackwardCompat

### Community 6 - "tree_gravity_gpu"
Cohesion: 0.26
Nodes (15): check_nan_inf(), direct_sum_max_eps(), generate_plummer(), hdr(), rel_err_stats(), subhdr(), test_edge_cases(), test_multi_species() (+7 more)

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "numpy"
Cohesion: 0.07
Nodes (16): uniform_spherical_grid(), plummer_density(), plummer_enclosed_mass(), plummer_v_circ(), test_empirical_circular_velocity(), test_empirical_density_profile(), test_empirical_velocity_anisotropy(), test_empirical_velocity_dispersion() (+8 more)

### Community 10 - "test_orbit.py"
Cohesion: 0.09
Nodes (43): _agama(), _agama_sampled(), _analytic_snapshots(), _dx(), _evolving(), _evolving_files(), _host_pair(), _ics() (+35 more)

### Community 11 - "test_fit_cylspline.py"
Cohesion: 0.07
Nodes (43): _azimuthal_indices(), fit_cylspline_gpu(), _has(), _parse_symmetry(), _agama_fit(), _agama_nodes(), _assert_same_fit(), _bad_inputs() (+35 more)

### Community 12 - "ndarray"
Cohesion: 0.13
Nodes (11): _asympt_geometry(), _clamped_left_cubic_deriv_batch(), _determine_asympt_cylspline(), _natural_cubic_deriv_batch(), _regularize_deriv(), _rot_z(), _setup_cubic2d_nodes(), _setup_cubic2d_nodes_batch() (+3 more)

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "CylSplineCoefs"
Cohesion: 0.08
Nodes (15): CylSplineCoefs, cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base(), cylsp_series(), cylsp_snaps(), mult_series() (+7 more)

### Community 15 - "tree_gravity_gpu"
Cohesion: 0.10
Nodes (18): _apply_modifiers(), euler_matrix(), RotatingPotentialGPU, TiltedPotentialGPU, Modifiers, _pair(), _pts(), _rel() (+10 more)

### Community 17 - "test_precision_edges.py"
Cohesion: 0.10
Nodes (23): _agama_fields(), analytic(), _comoving_host(), cyl(), _fd_deriv(), _fields(), multipoles(), _points() (+15 more)

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.10
Nodes (19): SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot(), test_hessian_matches_finite_difference() (+11 more)

### Community 19 - "PotentialGPU"
Cohesion: 0.10
Nodes (6): _build_spheroid_direct(), _has_time_table(), PotentialGPU(), TestMultiSectionINI, test_ini_components_get_precision(), test_potentialgpu_file_precision()

### Community 20 - "Species"
Cohesion: 0.12
Nodes (7): _build_particle_arrays(), Species, _split_by_species(), TestBuildParticleArrays, TestParticleReaderMultiSpecies, TestSpeciesDataclass, TestSplitBySpecies

### Community 21 - "buildTree.cu"
Cohesion: 0.08
Nodes (16): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow, compute_level_begIdx() (+8 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 23 - "nbody_streams/__init__.py"
Cohesion: 0.06
Nodes (11): Benchmarks, get_gpu_info(), run_simulation(), PerformanceWarning, run_nbody_gpu_tree(), _ext_acc(), _is_gpu_potential(), _save_restart_now() (+3 more)

### Community 24 - ".radial_power"
Cohesion: 0.05
Nodes (54): read_coefs(), stack_coefs(), built(), mult_snaps(), _scale_mult(), test_copy_is_deep_cylsp(), test_copy_is_deep_mult(), test_copy_is_deep_mult_series() (+46 more)

### Community 25 - "test_fit_multipole.py"
Cohesion: 0.08
Nodes (35): fit_multipole_gpu(), _agama_lambdas(), _bad_inputs(), _directions(), _errors(), _fit(), _force_error(), _halo() (+27 more)

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.07
Nodes (30): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles (+22 more)

### Community 28 - "_fit_multipole.py"
Cohesion: 0.05
Nodes (21): run_classify(), _agama_mass_unit(), _Basis, _basis_for(), _bspl_derivs(), _bspl_values(), _choose_grid_radii(), _denom() (+13 more)

### Community 31 - "Treecode.h"
Cohesion: 0.08
Nodes (10): Treecode<real_t>::computeForces(), Treecode<real_t>::computeMultipoles(), groupByBeg, __device__, Treecode<real_t>::makeGroups(), rtc(), kernelSuccess(), ThrustCachingAllocator (+2 more)

### Community 32 - "Treecode"
Cohesion: 0.03
Nodes (53): Treecode, build_max_work, BUILD_PENDING_WORK_BYTES, cell_max, d_build_octCounter, d_build_octCounterN, d_build_workCount, d_build_workQueue (+45 more)

### Community 35 - ".dark"
Cohesion: 0.13
Nodes (4): _plummer_like(), TestDebugEnergy, TestOldAPIBackwardCompat, TestRunSimulationCPU

### Community 36 - "test_coords.py"
Cohesion: 0.12
Nodes (7): convert_to_vel_los(), _mock_stream(), test_optimizer_reduces_phi2_objective(), test_progenitor_pinned_for_multiple_streams(), test_progenitor_pinned_to_frame_origin(), test_stream_frame_rotation_is_orthonormal(), TestConvertToVelLos

### Community 37 - "_CoefTimeAxisMixin"
Cohesion: 0.04
Nodes (25): _check_presence(), _check_stackable(), _check_unique_names(), _CoefTimeAxisMixin, _describe_grid_mismatch(), MultipoleCoefs, _read_auto_snapshot(), _read_cylspl_snapshot() (+17 more)

### Community 38 - "test_multipole_nonuniform.py"
Cohesion: 0.16
Nodes (15): _build_multipole_data(), _resample_quintic(), _solve_quintic_d2(), Non-uniform grid resampling, _grid(), _king(), _points(), test_float32_on_a_resampled_grid() (+7 more)

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "_fire.py"
Cohesion: 0.06
Nodes (28): center_acceleration(), center_acceleration_table(), create_fire_evolving_ini(), read_center_splines(), read_rotation(), read_snapshot_times(), _spline_block(), write_center_acceleration() (+20 more)

### Community 43 - "spray.py"
Cohesion: 0.13
Nodes (5): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), _get_jacobi_rad_vel_mtx(), test_jacobi_radius_matches(), TestICGenerators

### Community 44 - "AGAMA_GPU"
Cohesion: 0.10
Nodes (16): _cpu_build_obj(), _build_cylspline_data(), Accuracy, AGAMA_GPU, API, Coefficient objects — one snapshot or a whole time series, File layout, Fitting a CylSpline on the GPU - `fit_cylspline_gpu` (+8 more)

### Community 45 - "_isothermal_potential"
Cohesion: 0.11
Nodes (3): _isothermal_potential(), TestComputeSigmaR, TestOrbitDecay

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 48 - ".force"
Cohesion: 0.10
Nodes (4): _get_kernel(), MultipolePotentialGPU, _prep_xyz(), test_irregular_grid_with_harmonics()

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (32): countAtRootNode(), Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct() (+24 more)

### Community 50 - "test_fast_sims_gpu.py"
Cohesion: 0.11
Nodes (24): _dwarf(), _dx(), _radii(), _rnb(), _spray(), test_backend_follows_the_host(), test_custom_stripping_times(), test_float32_host() (+16 more)

### Community 51 - "test_multipole_edges.py"
Cohesion: 0.12
Nodes (17): _asymptotes(), _central_coefs(), _is_potential_ini(), _power_law_coefs(), _direct_sum(), _points(), _regions(), test_central_fit_of_a_cored_and_a_cusped_profile() (+9 more)

### Community 52 - "treewalk_warp"
Cohesion: 0.20
Nodes (10): approxAcc(), directAcc(), __forceinline__ typename vec<4,real_t>::type add_acc(), ringAddr(), split_node_grav_impbh(), treewalk(), treewalk_warp(), GroupData (+2 more)

### Community 53 - "treeGPU_interface.cu"
Cohesion: 0.13
Nodes (25): check_particle4(), k_extract_unsorted(), k_load_pos_mass(), k_load_pos_mass_eps(), real_t, Res, w, x (+17 more)

### Community 54 - "Ellipsoidal radius and particle selection (numba-accelerated).      Computes the"
Cohesion: 0.06
Nodes (19): _coerce_eps(), cuda_alive(), _find_cudart(), get_memory_fraction(), _gpu_ptr(), _ResInteractions, set_memory_fraction(), generate_plummer() (+11 more)

### Community 55 - "run.py"
Cohesion: 0.05
Nodes (25): _compact_per_particle(), _expand_per_particle(), _IOClock, _load_restart(), _save_restart(), _update_snapshot_times(), _worker_write_shared(), _compute_accelerations_cpu() (+17 more)

### Community 56 - "cuda_mem"
Cohesion: 0.08
Nodes (11): cuda_mem, ~cuda_mem(), n, ptr, host_mem, ~host_mem(), n, ptr (+3 more)

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.07
Nodes (20): test_hubble_term_scales_with_a_h(), test_table_matches_the_closed_form(), _aH(), comoving_to_physical(), FlatLCDM, physical_to_comoving(), test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced() (+12 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "_dpsi_table"
Cohesion: 0.15
Nodes (7): _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.20
Nodes (11): buildOctreeHost(), collect_leaves(), shuffle_cells(), sortLeafParticles(), Treecode<real_t>::buildTree(), nodeMultipoles(), cellGroups(), CellData (+3 more)

### Community 61 - "load_agama_potential"
Cohesion: 0.05
Nodes (22): read_cylspl_coefs(), load_agama_potential(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises(), test_phi_is_not_dphi_dz(), test_phi_matches_the_phi_section_of_the_raw_file(), test_read_coefs_dispatches_to_the_section_aware_parser() (+14 more)

### Community 63 - "Particle4"
Cohesion: 0.11
Nodes (8): finalizeParticles(), addMonopole(), addQuadrupole(), leafMultipoles(), storeCell(), Particle4, __device__, packed_data

### Community 64 - "test_analytic_precision.py"
Cohesion: 0.13
Nodes (12): NFWPotentialGPU, _nfw_exact(), _rel(), test_dehnen_and_isochrone_large_radius(), test_disk_near_midplane(), test_float32_close_to_float64(), test_force_and_deriv_signs(), test_invalid_precision() (+4 more)

### Community 65 - "_find_cudart"
Cohesion: 0.16
Nodes (13): clusters(), fmt(), galaxy(), galaxy_svg(), mark(), path_points(), rdp(), rdp_closed() (+5 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.12
Nodes (4): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra, TestSigmaLocalCircular

### Community 68 - "ScaledPotentialGPU"
Cohesion: 0.17
Nodes (6): crossover(), load(), main(), _close_figures(), orbit_data(), random_particles()

### Community 69 - "CylSplinePotentialGPU"
Cohesion: 0.09
Nodes (18): CylSplinePotentialGPU, pots(), pots(), _pts(), _rel(), test_hessian_and_density_stay_float64(), test_invalid_precision(), test_pointwise() (+10 more)

### Community 70 - "test_cylspline_agama.py"
Cohesion: 0.17
Nodes (13): _sph_harm_agama_vect(), _extra_terms(), _region(), _rel(), test_axis_is_limit_along_x(), test_density_vs_agama(), test_grid_nodes_and_midpoints(), test_off_grid_derivatives_consistent() (+5 more)

### Community 71 - "warnings"
Cohesion: 0.09
Nodes (11): compute_sigma_r(), _is_gpu_potential(), _jeans_sigma_r(), _force_extra(), _sigma_scalar(), _get_sigma(), _shrinking_sphere_com(), _sigma_local_circular() (+3 more)

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 73 - "EvolvingPotentialGPU"
Cohesion: 0.18
Nodes (5): _coerce(), EvolvingPotentialGPU, _lerp(), _load_potential_ini(), Unified factory  — `PotentialGPU`

### Community 74 - "agama"
Cohesion: 0.14
Nodes (17): _AgamaTimeSpline, _as_agama_scale(), _pts(), _rel(), _scale_ampl_table(), _scale_table(), test_center_hermite_seven_column(), test_center_regression_not_a_knot_would_fail() (+9 more)

### Community 75 - "main.py"
Cohesion: 0.11
Nodes (16): compute_iterative_boundness(), empirical_circular_velocity_profile(), empirical_density_profile(), empirical_velocity_anisotropy_profile(), empirical_velocity_dispersion_profile(), empirical_velocity_rms_profile(), fit_dehnen_profile(), log_model() (+8 more)

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "test_multipole_precision.py"
Cohesion: 0.23
Nodes (8): _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64(), test_load_agama_potential_precision(), test_pointwise(), test_tidal_difference()

### Community 79 - "test_no_cupy.py"
Cohesion: 0.15
Nodes (8): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_multipole_fit_raises_clear_import_error_without_cupy(), test_package_imports_without_cupy()

### Community 80 - "Writers and materialization"
Cohesion: 0.29
Nodes (7): `materialize_potential(*, center=None, interp_linear=True, gpu=False)`, `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`, `to_coef_string(t=None) -> str`, `to_coef_strings() -> list[str]`, `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`, `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`, Writers and materialization

### Community 81 - "tree_gravity_gpu"
Cohesion: 0.10
Nodes (22): compute_nbody_forces_gpu(), tree_gravity_gpu(), _self_gravity(), generate_plummer(), rel_err_stats(), test_accuracy_vs_n(), test_angular_momentum_conservation(), test_forces_inward() (+14 more)

### Community 82 - "os"
Cohesion: 0.05
Nodes (30): _make_from_agama(), _make_from_coef_file(), _pts(), _rel_force(), _rel_phi(), _rel_scalar(), run_precomputed_benchmark(), run_speedup_benchmark() (+22 more)

### Community 83 - "GPU potential evaluation (PotentialGPU)"
Cohesion: 0.18
Nodes (11): Accuracy (vs Agama CPU), API (matches `agama.Potential`), CuPy is optional, Factory: `PotentialGPU(...)`, GPU potential evaluation (PotentialGPU), Requirements, Rotation modifiers: `orientation=` and `rotation=`, Single precision: `precision=` (+3 more)

### Community 84 - "FIRE helpers"
Cohesion: 0.33
Nodes (6): `create_fire_evolving_ini(sim_dir, model_pattern, output_filename, snap_range=None, verbose=True) -> str`, FIRE helpers, `load_fire_pot(sim_dir, nsnap, sym="n", lmax=4, kind="whole", keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, file_ext="DR", out_acc=False, halo=None, verbose=True, return_coefs=False, save_modified=False, save_dir=None)`, `read_snapshot_times(sim_dir, sep=r'\s+') -> pandas.DataFrame`, `refine_times(times, factor=10) -> ndarray`, `spline_resample_coefs(coefs, times_new) -> MultipoleCoefs | CylSplineCoefs`

### Community 85 - "Dynamical friction"
Cohesion: 0.09
Nodes (23): Caveats, Centre-of-mass detection, Chandrasekhar formula (BT2008 eq. 8.13), Contents, Core-stalling suppression, Coulomb logarithm, df_* kwargs reference, Dynamical friction (+15 more)

### Community 86 - "cuda_primitives.h"
Cohesion: 0.13
Nodes (26): buildOctant(), buildOctantBatch(), buildOctantBody(), PendingWork, box, cellFirstChildIndex, cellParentIndex, level (+18 more)

### Community 87 - "Quick-start workflow"
Cohesion: 0.40
Nodes (5): 1 — Fit and save coefficient files, 2 — Pack text files into HDF5, 3 — Inspect and modify coefficients, 4 — Load Agama potential, Quick-start workflow

### Community 88 - "MultipoleCoefs"
Cohesion: 0.15
Nodes (11): estimate_centre(), _gpu_centre(), _gpu_sub_cast(), _gpu_sub_cast_soa(), to_float32_relative(), to_float32_relative_soa(), _cluster(), _p99() (+3 more)

### Community 89 - "agama_helper/__init__.py"
Cohesion: 0.06
Nodes (32): _add_negative_m(), _as_existing_path(), _as_times(), _detect_expansion_type(), generate_lmax_pairs(), _is_source_sequence(), read_mult_coefs(), _reject_group_name() (+24 more)

### Community 91 - "TreeGPU"
Cohesion: 0.12
Nodes (9): _max_n(), TreeGPU, _free(), _positions(), test_guard_model_covers_measured_footprint(), test_guard_rejects_too_many_particles(), test_memory_fraction(), test_realistic_trees_fit_initial_capacity() (+1 more)

### Community 93 - "Quadrupole"
Cohesion: 0.17
Nodes (4): Quadrupole, __device__, q0, q1

### Community 94 - "vector3"
Cohesion: 0.12
Nodes (9): dvec3, fvec3, maxeach(), mineach(), operator <<(), vector3, x, y (+1 more)

### Community 95 - "Loading Agama potentials"
Cohesion: 0.50
Nodes (4): `create_evolving_ini(times, coef_paths, output_path, interp_linear=True) -> str`, `load_agama_evolving_potential(source, times=None, *, group_names=None, dataset_name="coefs", center=None, interp_linear=True, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`, `load_agama_potential(source, group_name="snap_000", dataset_name="coefs", center=None, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`, Loading Agama potentials

### Community 96 - "OrbDesc"
Cohesion: 0.16
Nodes (19): orb_leaf(), orb_leaf_single(), orb_pot_eval(), orb_spheroid(), orb_spline(), orb_u64, OrbDesc, D (+11 more)

### Community 97 - "nbody_streams/__init__.py"
Cohesion: 0.11
Nodes (12): direct_source(), _compute_forces_cpu(), compute_nbody_forces_cpu(), compute_nbody_potential_cpu(), compute_nbody_potential_gpu(), _compute_potential_cpu(), _get_force_kernel(), _get_kernel() (+4 more)

### Community 98 - "index.md"
Cohesion: 0.22
Nodes (8): Quick start guide, Documentation, Example notebooks, How to cite, Installation, License, Performance, Quick start

### Community 99 - "plots.py"
Cohesion: 0.11
Nodes (7): _aggregate_data_chunk(), _extract_particles_at_step(), _gauss_filter_surf_dens(), _generate_ticks(), plot_mollweide(), plot_stream_sky(), TestPlotMollweide

### Community 100 - "Quick start"
Cohesion: 0.15
Nodes (13): Choosing a backend, Core package, CPU fallback (no GPU required), GPU support (CuPy), GPU tree code, Hello world: Plummer sphere self-gravity, Installation, Next steps (+5 more)

### Community 102 - "OrbDPRKN8"
Cohesion: 0.11
Nodes (16): OrbDPRKN8, accRel, d4, d5, h, j1, k1, nbad (+8 more)

### Community 103 - "convert_vectors"
Cohesion: 0.20
Nodes (4): `convert_vectors`, convert_vectors(), vec, TestConvertVectors

### Community 105 - "_cylspl_potential_kernel.cu"
Cohesion: 0.13
Nodes (26): bicubic_patch(), binSearch_device(), cyl_hess_to_cart(), CylCell, hR, hz, ihR, ihz (+18 more)

### Community 106 - "test_direct_split.py"
Cohesion: 0.13
Nodes (15): _choose_split(), _direct_forces_gpu_soa(), _fused(), _launch_direct(), _split_launch_info(), _cluster(), test_run_nbody_gpu_precisions_agree(), test_soa_hot_path_matches_public() (+7 more)

### Community 107 - "test_phase3_cylspline.py"
Cohesion: 0.11
Nodes (22): _read_accel_table(), _acc_table(), _acc_table_jumpy(), _pts(), _rel(), test_agama_object_conversion_rejected(), test_bad_shape_rejected(), test_composite_with_nfw() (+14 more)

### Community 110 - "test_phase2_analytic.py"
Cohesion: 0.22
Nodes (8): _frel(), GPUTimer, _hess_fd_check(), _pts(), _pts_king(), _rel(), run_comprehensive_benchmark(), test_accuracy()

### Community 112 - "mfit_angular"
Cohesion: 0.15
Nodes (13): mfit_accumulate(), mfit_angular, cp, ct, sp, st, u, w (+5 more)

### Community 113 - "Public API"
Cohesion: 0.25
Nodes (8): `create_ic_particle_spray_chen2025`, `create_ic_particle_spray_fardal2015`, `create_particle_spray_stream`, Dynamical friction, `nbody_streams.fast_sims` — Fast Stream Generation, Perturber potential, Public API, `run_restricted_nbody`

### Community 114 - "vec<3,float>"
Cohesion: 0.22
Nodes (9): `center_acceleration(center_splines, rotation, cosmo, t_range=None, n_samples=1201, gpu=False)`, `center_acceleration_table(...) -> ndarray (n_samples, 4)`, Comoving host frame, End-to-end, Gotchas: units and end knots, `read_center_splines(file_pattern) -> list[BSpline]`, `read_rotation(sim_dir, nsnap=600, spl=True, subdir="potential/10kpc") -> ndarray`, `write_center_acceleration(path, center_splines, rotation, cosmo, t_range=None, n_samples=1201, ini=True) -> str` (+1 more)

### Community 115 - "_multipole_potential_kernel.cu"
Cohesion: 0.23
Nodes (16): multipole_asym_term(), multipole_density_kernel(), multipole_eval_beyond(), multipole_eval_device(), multipole_eval_impl(), multipole_force_kernel(), multipole_force_kernel_f32(), multipole_hess_kernel() (+8 more)

### Community 116 - "_CPUBackend"
Cohesion: 0.06
Nodes (13): _CPUBackend, _is_gpu_potential(), _select_backend(), _agama_orbit(), _compute_vel_disp_from_Potential(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles() (+5 more)

### Community 117 - "fit_double_spheroid_profile"
Cohesion: 0.27
Nodes (7): double_power_law_density(), _base(), _integrand(), rho(), fit_double_spheroid_profile(), objective(), test_fit_double_spheroid_profile()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 119 - "_MissingKernel"
Cohesion: 0.15
Nodes (4): _error(), _MissingCuPy, _deferred(), _MissingKernel

### Community 122 - "_Tables"
Cohesion: 0.12
Nodes (8): _analytic_classes(), _analytic_source(), _get_module(), _n_threads(), orbit(), _orbit_impl(), _probe(), _Tables

### Community 123 - "AGAMA_GPU — Development Notes"
Cohesion: 0.29
Nodes (6): AGAMA_GPU — Development Notes, Architecture decisions, File layout, Numerical precision, Performance, Project overview

### Community 124 - "run_nbody_gpu"
Cohesion: 0.10
Nodes (21): Constants, Contents, Example: basic self-gravity, Example: direct method with specific kernel, Example: resume from crash, Example: tree method, Example: with external potential, GPU memory management (+13 more)

### Community 126 - "run_simulation"
Cohesion: 0.17
Nodes (12): Backend-specific kwargs, Dynamical friction kwargs, Example: GPU tree backend, Example: multi-species dark matter + stars, Example: single species, Example: with Chandrasekhar dynamical friction, Example: with external Agama potential, Parameters (+4 more)

### Community 128 - "_orbit_kernel.cu"
Cohesion: 0.35
Nodes (9): orb_bound(), orb_finite(), orb_knot(), orb_rotate(), orb_run(), orb_store(), orb_tfind(), orbit_dop853() (+1 more)

### Community 129 - "nbody_streams — Documentation"
Cohesion: 0.67
Nodes (3): Building docs (future), Module reference, nbody_streams — Documentation

### Community 131 - "PotentialGPU"
Cohesion: 0.13
Nodes (7): require_cupy(), create_snapshot_dict(), _get_fit_module(), fit_potential(), _require_agama(), _sample_disk(), _sample_spherical()

### Community 145 - "`nbody_streams.fields`"
Cohesion: 0.08
Nodes (25): compute_nbody_forces_cpu, compute_nbody_forces_gpu, compute_nbody_potential_cpu, compute_nbody_potential_gpu, Contents, Example, Example, Example (+17 more)

### Community 146 - "`nbody_streams.nbody_io` — HDF5 Snapshot I/O"
Cohesion: 0.20
Nodes (10): `extract_orbits`, HDF5 snapshot format, Internal I/O functions, `_load_restart`, `nbody_streams.nbody_io` — HDF5 Snapshot I/O, `ParticleReader`, `read_snapshot`, `_save_restart` (+2 more)

### Community 178 - "ndarray"
Cohesion: 0.13
Nodes (10): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), _compute_weighted_structure_tensor(), _density_peak_center(), fibonacci_sphere_grid(), find_center(), find_center_position(), fit_iterative_ellipsoid() (+2 more)

### Community 195 - "run_restricted_nbody"
Cohesion: 0.11
Nodes (7): _history_at(), _particle_masses(), run_restricted_nbody(), _to_host(), pot_host(), run(), TestRunRestrictedNbody

### Community 197 - "_fit_cylspline.py"
Cohesion: 0.06
Nodes (30): _deflate(), _exp(), _fcmp(), radius_of_rank(), _grid_extent(), _harmonic_weights_reference(), _hypergeom_m(), _hypergeom_single() (+22 more)

### Community 199 - "_LogDensityFit"
Cohesion: 0.15
Nodes (6): cfit_hypergeom(), cfit_hypergeom_f(), cfit_nodes(), cfit_pack(), real, _LogDensityFit

### Community 200 - "OrbSys"
Cohesion: 0.23
Nodes (9): orb_acc(), orb_eval6(), orb_init_step(), OrbSys, C, naf, neval, noise (+1 more)

### Community 202 - "_potential.py"
Cohesion: 0.10
Nodes (13): _build_dehnen_gpu(), _build_disk_gpu(), _build_king_gpu(), _build_spheroid_gpu(), _get_analytic_map(), _get_cylspl_kernel(), _get_cylspl_module(), _get_module() (+5 more)

### Community 203 - "OrbDOP853"
Cohesion: 0.17
Nodes (10): OrbDOP853, accRel, h, k1, nbad, next, prev, preverr (+2 more)

### Community 204 - "test_zero_pruning.py"
Cohesion: 0.36
Nodes (5): make_axisym(), make_halo(), test_correctness(), test_speedup(), timeit()

### Community 206 - "timing_sweep.py"
Cohesion: 0.07
Nodes (19): child(), poll(), sample(), used(), main(), device_info(), main(), make_call() (+11 more)

### Community 207 - "host_gpu"
Cohesion: 0.30
Nodes (3): host_cpu(), host_gpu(), test_rnb_update_times()

### Community 208 - "CompositePotentialGPU"
Cohesion: 0.09
Nodes (7): CompositePotentialGPU, _GPUPotBase, Composite types, CylSpl BFE - `CylSplinePotentialGPU`, Multipole BFE — `MultipolePotentialGPU`, Supported potential types, Time-dependent shape — `_spheroid.py`

### Community 210 - "OrbFrame"
Cohesion: 0.25
Nodes (8): OrbFrame, alpha, cur, end, first, M, w, x

### Community 289 - "test_multi_species.py"
Cohesion: 0.11
Nodes (8): _is_uniform(), _save_snapshot(), _validate_species(), _random_xv(), TestIsUniform, TestRunSimulationValidation, TestSmartSnapshotIO, TestValidateSpecies

### Community 290 - "Reading API"
Cohesion: 0.67
Nodes (3): `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`, `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`, Reading API

### Community 293 - "timing_sweep.py"
Cohesion: 0.29
Nodes (6): Colours (theme-proof), Construction, Coordinates, Files, History, nbody_streams logo spec

### Community 296 - "LogHaloPotentialGPU"
Cohesion: 0.07
Nodes (10): DehnenSphericalPotentialGPU, DiskAnsatzPotentialGPU, HernquistPotentialGPU, IsochronePotentialGPU, LogHaloPotentialGPU, _make_kernels(), MiyamotoNagaiPotentialGPU, PlummerPotentialGPU (+2 more)

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.11
Nodes (19): Backend dispatch table, Contents, Definition, Example, make_plummer_sphere, Named constructors, `nbody_streams` — main package, Parameters (+11 more)

## Knowledge Gaps
- **289 isolated node(s):** `accRel`, `d4`, `d5`, `h`, `j1` (+284 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1728 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **130 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.095) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `accRel`, `d4`, `d5` to the rest of the system?**
  _289 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.07080200501253132 - nodes in this community are weakly interconnected._
- **Why does `PotentialGPU()` connect `PotentialGPU` to `_build_single`, `test_orbit.py`, `tree_gravity_gpu`, `test_precision_edges.py`, `test_phase2_analytic.py`, `test_multipole_nonuniform.py`, `_fire.py`, `AGAMA_GPU`, `test_fast_sims_gpu.py`, `test_multipole_edges.py`, `load_agama_potential`, `test_analytic_precision.py`, `_GPUBackend`, `CylSplinePotentialGPU`, `_fit_cylspline.py`, `EvolvingPotentialGPU`, `_potential.py`, `agama`, `test_multipole_precision.py`, `host_gpu`, `CompositePotentialGPU`, `os`, `agama_helper/__init__.py`, `test_direct_split.py`, `test_phase3_cylspline.py`, `test_phase2_analytic.py`, `_CPUBackend`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `MultipolePotentialGPU` (e.g. with `load_agama_evolving_potential()` and `Multipole BFE — `MultipolePotentialGPU``) actually correct?**
  _`MultipolePotentialGPU` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Should `sph_kernels.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10317460317460317 - nodes in this community are weakly interconnected._