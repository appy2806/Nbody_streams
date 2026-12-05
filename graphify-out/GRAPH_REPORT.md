# Graph Report - Nbody_streams  (2026-12-05)

## Corpus Check
- 154 files · ~293,462 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 27 file(s) not represented in the graph (top: .ipynb 10, (none) 6, .ini 4)

## Summary
- 3750 nodes · 8072 edges · 262 communities (129 shown, 133 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 426 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `fbfeb081`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- _AnalyticBase
- sph_kernels.py
- _potential.py
- _nfw_potential
- ParticleReader
- tree_gravity_gpu
- `nbody_streams.viz` — Visualization
- convert_coords
- plummer_v_circ
- test_orbit.py
- _RotatedBase
- ndarray
- generate_stream_coords
- CylSplineCoefs
- tree_gravity_gpu
- CylSplineCoefs dataclass
- _StepWatchdog
- test_phase2_analytic.py
- PotentialGPU
- Species
- buildTree.cu
- test_newtons_third_law.py
- run_nbody_gpu_tree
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
- _potential.py
- nbody_streams/__init__.py
- `nbody_streams.agama_helper`
- Changelog
- _fire.py
- run_nbody_gpu_tree
- MultipoleCoefs
- _shrinking_sphere_com
- _stack_cylspl
- _random_xv
- ._desort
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
- PotentialGPU
- computeMultipoles.cu
- TreeGPU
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
- .G
- Writers and materialization
- test_accuracy.py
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
- _reference
- test_phase3_cylspline.py
- ShiftedPotentialGPU
- plot_stream_evolution
- test_viz.py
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
- _orbit_kernel.cu
- Chandrasekhar dynamical friction
- _Basis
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
- _emit_performance_warnings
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
- _find_asymptote
- require_cupy
- _LogDensityFit
- OrbSys
- test_guards.py
- _orbit.py
- OrbDOP853
- test_cylspline_precision.py
- _particle_sums
- timing_sweep.py
- Empirical radial profiles
- test_newtons_third_law.py
- test_empirical_density_profile
- OrbFrame
- workdir
- test_agama_mass_unit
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
- _common.py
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
- [2.3.0] - 2026-05-12
- timing_sweep.py
- LogHaloPotentialGPU
- __init__.py
- Species dataclass

## God Nodes (most connected - your core abstractions)
1. `PotentialGPU()` - 104 edges
2. `Treecode` - 77 edges
3. `tree_gravity_gpu()` - 61 edges
4. `read_coefs()` - 58 edges
5. `MultipolePotentialGPU` - 58 edges
6. `Species` - 56 edges
7. `load_agama_potential()` - 41 edges
8. `run_nbody_gpu_tree()` - 40 edges
9. `SpheroidPotentialGPU` - 39 edges
10. `fit_multipole_gpu()` - 38 edges

## Surprising Connections (you probably didn't know these)
- ``convert_coords`` --references--> `convert_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/transforms.py
- ``convert_to_vel_los`` --references--> `convert_to_vel_los()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/transforms.py
- ``generate_stream_coords`` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py
- ``get_observed_stream_coords`` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py
- ``nbody_streams.coords` — Coordinate Transforms` --references--> `generate_stream_coords()`  [INFERRED]
  docs/coords.md → nbody_streams/coords/streams.py

## Import Cycles
- 2-file cycle: `nbody_streams/agama_helper/_coefs.py -> nbody_streams/agama_helper/_load.py -> nbody_streams/agama_helper/_coefs.py`

## Communities (262 total, 133 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.07
Nodes (13): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationNewAPI (+5 more)

### Community 1 - "_AnalyticBase"
Cohesion: 0.22
Nodes (4): _AnalyticBase, AnalyticPotentialGPU(), _prep_xyz(), _squeeze()

### Community 2 - "sph_kernels.py"
Cohesion: 0.10
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 3 - "_potential.py"
Cohesion: 0.08
Nodes (17): _build_dehnen_gpu(), _build_disk_gpu(), _build_king_gpu(), _build_spheroid_gpu(), _coerce(), _get_analytic_map(), _get_cylspl_kernel(), _get_kernel() (+9 more)

### Community 5 - "ParticleReader"
Cohesion: 0.11
Nodes (4): _make_times_ns(), ParticleReader, _worker_write_shared_multi(), TestParticleReaderBackwardCompat

### Community 6 - "tree_gravity_gpu"
Cohesion: 0.14
Nodes (22): tree_gravity_gpu(), time_helper_api(), check_nan_inf(), direct_sum_max_eps(), generate_plummer(), hdr(), rel_err_stats(), subhdr() (+14 more)

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "plummer_v_circ"
Cohesion: 0.33
Nodes (3): plummer_enclosed_mass(), plummer_v_circ(), test_empirical_circular_velocity()

### Community 10 - "test_orbit.py"
Cohesion: 0.08
Nodes (40): _agama(), _agama_sampled(), _analytic_snapshots(), _dx(), _evolving(), _evolving_files(), _host_pair(), _ics() (+32 more)

### Community 11 - "_RotatedBase"
Cohesion: 0.23
Nodes (3): _build_single(), _rotate_sym6(), _RotatedBase

### Community 12 - "ndarray"
Cohesion: 0.10
Nodes (7): _clamped_left_cubic_deriv_batch(), CompositePotentialGPU, _natural_cubic_deriv_batch(), _regularize_deriv(), _setup_cubic2d_nodes(), _solve_quintic_d2(), _sph_harm_agama()

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "CylSplineCoefs"
Cohesion: 0.10
Nodes (14): CylSplineCoefs, _read_cylspl_snapshot(), _split_cylspl_sections(), cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base(), cylsp_series() (+6 more)

### Community 15 - "tree_gravity_gpu"
Cohesion: 0.10
Nodes (19): _apply_modifiers(), euler_matrix(), _rot_z(), RotatingPotentialGPU, TiltedPotentialGPU, Modifiers, _pair(), _pts() (+11 more)

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.09
Nodes (21): _build_spheroid_direct(), SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot() (+13 more)

### Community 20 - "Species"
Cohesion: 0.13
Nodes (5): _build_particle_arrays(), Species, TestBuildParticleArrays, TestParticleReaderMultiSpecies, TestSpeciesDataclass

### Community 21 - "buildTree.cu"
Cohesion: 0.08
Nodes (16): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow, compute_level_begIdx() (+8 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 23 - "run_nbody_gpu_tree"
Cohesion: 0.11
Nodes (11): _direct_forces_gpu_soa(), _is_gpu_potential(), run_nbody_gpu(), _accelerations(), _cluster(), test_run_nbody_gpu_precisions_agree(), test_soa_hot_path_matches_public(), _plummer_ic() (+3 more)

### Community 24 - ".radial_power"
Cohesion: 0.05
Nodes (53): read_coefs(), stack_coefs(), test_read_coefs_dispatches_to_the_section_aware_parser(), mult_series(), mult_snaps(), _scale_mult(), test_column_missing_pair_raises_keyerror(), test_copy_is_deep_cylsp() (+45 more)

### Community 25 - "test_fit_multipole.py"
Cohesion: 0.12
Nodes (25): fit_multipole_gpu(), _bad_inputs(), _directions(), _errors(), _halo(), _reference_basis(), _reference_harmonics(), _report() (+17 more)

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.08
Nodes (24): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `fibonacci_sphere_grid`, `find_center`, `find_center_position` (deprecated) (+16 more)

### Community 28 - "_fit_multipole.py"
Cohesion: 0.09
Nodes (14): _agama_mass_unit(), _bspl_derivs(), _bspl_values(), _denom(), _find_min(), _fold_natural(), _harmonic_terms(), _has() (+6 more)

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
Cohesion: 0.07
Nodes (10): _as_existing_path(), _check_unique_names(), _CoefTimeAxisMixin, test_cylsp_string_round_trip_per_snapshot_of_series(), test_cylsp_string_round_trip_timeless(), test_radial_power_missing_l_no_time_axis(), test_radial_power_missing_l_with_time_axis(), test_radial_power_shape_no_time_axis() (+2 more)

### Community 38 - "_potential.py"
Cohesion: 0.18
Nodes (7): _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 39 - "nbody_streams/__init__.py"
Cohesion: 0.09
Nodes (5): get_gpu_info(), _IOClock, run_simulation(), PerformanceWarning, _split_by_species()

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "_fire.py"
Cohesion: 0.06
Nodes (28): center_acceleration(), center_acceleration_table(), create_fire_evolving_ini(), read_center_splines(), read_rotation(), read_snapshot_times(), _spline_block(), write_center_acceleration() (+20 more)

### Community 43 - "run_nbody_gpu_tree"
Cohesion: 0.09
Nodes (11): _compact_per_particle(), _expand_per_particle(), _is_uniform(), _load_restart(), _save_restart(), _update_snapshot_times(), _worker_write_shared(), _save_restart_now() (+3 more)

### Community 44 - "MultipoleCoefs"
Cohesion: 0.07
Nodes (21): MultipoleCoefs, _read_auto_snapshot(), read_mult_coefs(), _read_mult_snapshot(), _filter_fn(), Accuracy, AGAMA_GPU, API (+13 more)

### Community 46 - "_stack_cylspl"
Cohesion: 0.28
Nodes (5): _check_presence(), _check_stackable(), _describe_grid_mismatch(), _stack_cylspl(), _stack_mult()

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 48 - "._desort"
Cohesion: 0.09
Nodes (6): MultipolePotentialGPU, make_axisym(), make_halo(), test_correctness(), test_speedup(), timeit()

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (32): countAtRootNode(), Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct() (+24 more)

### Community 50 - "test_fast_sims_gpu.py"
Cohesion: 0.08
Nodes (29): _get_jacobi_rad_vel_mtx(), _dwarf(), _dx(), host_cpu(), host_gpu(), _radii(), _rnb(), _spray() (+21 more)

### Community 51 - "test_multipole_edges.py"
Cohesion: 0.12
Nodes (17): _asymptotes(), _central_coefs(), _power_law_coefs(), built(), _direct_sum(), _points(), _regions(), test_central_fit_of_a_cored_and_a_cusped_profile() (+9 more)

### Community 52 - "treewalk_warp"
Cohesion: 0.20
Nodes (10): approxAcc(), directAcc(), __forceinline__ typename vec<4,real_t>::type add_acc(), ringAddr(), split_node_grav_impbh(), treewalk(), treewalk_warp(), GroupData (+2 more)

### Community 53 - "treeGPU_interface.cu"
Cohesion: 0.13
Nodes (25): check_particle4(), k_extract_unsorted(), k_load_pos_mass(), k_load_pos_mass_eps(), real_t, Res, w, x (+17 more)

### Community 54 - "Ellipsoidal radius and particle selection (numba-accelerated).      Computes the"
Cohesion: 0.07
Nodes (13): _coerce_eps(), cuda_alive(), _find_cudart(), get_memory_fraction(), _gpu_ptr(), _ResInteractions, set_memory_fraction(), generate_plummer() (+5 more)

### Community 55 - "run.py"
Cohesion: 0.12
Nodes (15): _compute_accelerations_cpu(), _compute_accelerations_tree(), make_plummer_sphere(), place_on_orbit(), run_nbody_cpu(), _ic(), _run(), _runners() (+7 more)

### Community 56 - "cuda_mem"
Cohesion: 0.08
Nodes (11): cuda_mem, ~cuda_mem(), n, ptr, host_mem, ~host_mem(), n, ptr (+3 more)

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.07
Nodes (20): test_hubble_term_scales_with_a_h(), test_table_matches_the_closed_form(), _aH(), comoving_to_physical(), FlatLCDM, physical_to_comoving(), test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced() (+12 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "PotentialGPU"
Cohesion: 0.06
Nodes (8): _pts(), _rel_force(), _rel_phi(), TestDiskGPUAccuracy, TestKingGPUAccuracy, TestLoadEvolvingGPU, TestLoadPotentialGPU, TestPotentialGPUCaseInsensitive

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.20
Nodes (11): buildOctreeHost(), collect_leaves(), shuffle_cells(), sortLeafParticles(), Treecode<real_t>::buildTree(), nodeMultipoles(), cellGroups(), CellData (+3 more)

### Community 61 - "TreeGPU"
Cohesion: 0.08
Nodes (19): _add_negative_m(), read_cylspl_coefs(), load_fire_pot(), _prepare_cylspl(), _prepare_mult(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises() (+11 more)

### Community 62 - "create_particle_spray_stream"
Cohesion: 0.10
Nodes (5): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), create_particle_spray_stream(), TestCreateParticleSprayStream, TestICGenerators

### Community 63 - "Particle4"
Cohesion: 0.11
Nodes (8): finalizeParticles(), addMonopole(), addQuadrupole(), leafMultipoles(), storeCell(), Particle4, __device__, packed_data

### Community 64 - "test_analytic_precision.py"
Cohesion: 0.12
Nodes (12): NFWPotentialGPU, _nfw_exact(), _rel(), test_dehnen_and_isochrone_large_radius(), test_disk_near_midplane(), test_float32_close_to_float64(), test_force_and_deriv_signs(), test_invalid_precision() (+4 more)

### Community 65 - "_find_cudart"
Cohesion: 0.09
Nodes (23): _shared_tables(), _track(), _tree_cases(), test_materialize_potential_series_scaling_cylsp(), test_materialize_potential_series_scaling_mult(), test_materialize_potential_timeless_mult(), clusters(), fmt() (+15 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.12
Nodes (4): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra, TestSigmaLocalCircular

### Community 68 - "ScaledPotentialGPU"
Cohesion: 0.25
Nodes (4): crossover(), load(), main(), _close_figures()

### Community 69 - "CylSplinePotentialGPU"
Cohesion: 0.10
Nodes (13): CylSplinePotentialGPU, _prep_xyz(), pots(), pots(), test_invalid_precision(), _pts(), _rel_deriv(), _rel_force() (+5 more)

### Community 70 - "test_cylspline_agama.py"
Cohesion: 0.16
Nodes (14): _build_cylspline_data(), _determine_asympt_cylspline(), _sph_harm_agama_vect(), _extra_terms(), _region(), _rel(), test_axis_is_limit_along_x(), test_grid_nodes_and_midpoints() (+6 more)

### Community 71 - "warnings"
Cohesion: 0.07
Nodes (12): compute_sigma_r(), _is_gpu_potential(), _jeans_sigma_r(), _force_extra(), _sigma_scalar(), _get_sigma(), _sigma_local_circular(), _to_numpy() (+4 more)

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 73 - "EvolvingPotentialGPU"
Cohesion: 0.17
Nodes (7): EvolvingPotentialGPU, _lerp(), Composite types, CylSpl BFE - `CylSplinePotentialGPU`, Multipole BFE — `MultipolePotentialGPU`, Supported potential types, Time-dependent shape — `_spheroid.py`

### Community 74 - "agama"
Cohesion: 0.11
Nodes (18): _AgamaTimeSpline, ScaledPotentialGPU, _as_agama_scale(), _pts(), _rel(), _scale_ampl_table(), _scale_table(), test_center_hermite_seven_column() (+10 more)

### Community 75 - "main.py"
Cohesion: 0.05
Nodes (38): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), compute_iterative_boundness(), _compute_weighted_structure_tensor(), _density_peak_center(), empirical_circular_velocity_profile(), empirical_density_profile(), empirical_velocity_anisotropy_profile() (+30 more)

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "test_multipole_precision.py"
Cohesion: 0.19
Nodes (10): _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64(), test_ini_components_get_precision(), test_load_agama_potential_precision(), test_pointwise() (+2 more)

### Community 80 - "Writers and materialization"
Cohesion: 0.29
Nodes (7): `materialize_potential(*, center=None, interp_linear=True, gpu=False)`, `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`, `to_coef_string(t=None) -> str`, `to_coef_strings() -> list[str]`, `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`, `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`, Writers and materialization

### Community 81 - "test_accuracy.py"
Cohesion: 0.14
Nodes (10): generate_plummer(), rel_err_stats(), test_accuracy_vs_n(), test_angular_momentum_conservation(), test_forces_inward(), test_momentum_conservation(), test_offset_invariance(), test_potential_consistency() (+2 more)

### Community 82 - "os"
Cohesion: 0.05
Nodes (28): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_multipole_fit_raises_clear_import_error_without_cupy(), test_package_imports_without_cupy() (+20 more)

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
Nodes (29): _as_times(), _detect_expansion_type(), generate_lmax_pairs(), _is_source_sequence(), _reject_group_name(), _resolve_snapshot_strings(), _source_to_lines(), _wants_many_groups() (+21 more)

### Community 91 - "TreeGPU"
Cohesion: 0.08
Nodes (14): Benchmarks, _max_n(), TreeGPU, run_nbody_gpu_tree(), _ext_acc(), _is_gpu_potential(), _save_snap_now(), _self_gravity() (+6 more)

### Community 92 - "UniformAccelerationGPU"
Cohesion: 0.19
Nodes (3): UniformAccelerationGPU, test_uniform_acceleration_float32(), test_from_agama_raises_informatively()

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
Cohesion: 0.17
Nodes (18): orb_leaf(), orb_pot_eval(), orb_spheroid(), orb_spline(), orb_u64, OrbDesc, D, I (+10 more)

### Community 97 - "nbody_streams/__init__.py"
Cohesion: 0.07
Nodes (25): direct_source(), _choose_split(), _compute_forces_cpu(), compute_nbody_forces_cpu(), compute_nbody_forces_gpu(), compute_nbody_potential_cpu(), compute_nbody_potential_gpu(), _compute_potential_cpu() (+17 more)

### Community 98 - "index.md"
Cohesion: 0.22
Nodes (8): Quick start guide, Documentation, Example notebooks, How to cite, Installation, License, Performance, Quick start

### Community 99 - "plots.py"
Cohesion: 0.13
Nodes (5): _aggregate_data_chunk(), _extract_particles_at_step(), _gauss_filter_surf_dens(), _generate_ticks(), plot_stream_sky()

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

### Community 106 - "_reference"
Cohesion: 0.23
Nodes (8): _agama_lambdas(), _fit(), _force_error(), _reference(), test_agrees_with_agama(), test_agrees_with_agama_at_its_smoothing_parameter(), test_cross_validation_score_matches_agama(), test_same_layout_as_agama()

### Community 107 - "test_phase3_cylspline.py"
Cohesion: 0.12
Nodes (21): _read_accel_table(), _acc_table(), _acc_table_jumpy(), _pts(), _rel(), test_agama_object_conversion_rejected(), test_bad_shape_rejected(), test_composite_with_nfw() (+13 more)

### Community 110 - "test_viz.py"
Cohesion: 0.20
Nodes (4): plot_mollweide(), orbit_data(), random_particles(), TestPlotMollweide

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
Cohesion: 0.25
Nodes (15): multipole_asym_term(), multipole_density_kernel(), multipole_eval_beyond(), multipole_eval_device(), multipole_eval_impl(), multipole_force_kernel(), multipole_force_kernel_f32(), multipole_hess_kernel() (+7 more)

### Community 117 - "fit_double_spheroid_profile"
Cohesion: 0.47
Nodes (5): double_power_law_density(), _base(), _integrand(), rho(), objective()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 119 - "_MissingKernel"
Cohesion: 0.15
Nodes (4): _error(), _MissingCuPy, _deferred(), _MissingKernel

### Community 123 - "AGAMA_GPU — Development Notes"
Cohesion: 0.22
Nodes (8): AGAMA_GPU — Development Notes, Architecture decisions, File layout, Kernel design, Non-uniform grid resampling, Numerical precision, Performance, Project overview

### Community 124 - "run_nbody_gpu"
Cohesion: 0.18
Nodes (11): Constants, Contents, Example: direct method with specific kernel, Example: tree method, make_plummer_sphere, Method selection guidance, `nbody_streams.run`, Parameters (+3 more)

### Community 126 - "_orbit_kernel.cu"
Cohesion: 0.35
Nodes (9): orb_bound(), orb_finite(), orb_knot(), orb_rotate(), orb_run(), orb_store(), orb_tfind(), orbit_dop853() (+1 more)

### Community 128 - "_Basis"
Cohesion: 0.19
Nodes (3): _Basis, _basis_for(), _gl()

### Community 129 - "nbody_streams — Documentation"
Cohesion: 0.67
Nodes (3): Building docs (future), Module reference, nbody_streams — Documentation

### Community 131 - "PotentialGPU"
Cohesion: 0.19
Nodes (5): create_snapshot_dict(), fit_potential(), _require_agama(), _sample_disk(), _sample_spherical()

### Community 145 - "`nbody_streams.fields`"
Cohesion: 0.08
Nodes (25): compute_nbody_forces_cpu, compute_nbody_forces_gpu, compute_nbody_potential_cpu, compute_nbody_potential_gpu, Contents, Example, Example, Example (+17 more)

### Community 146 - "`nbody_streams.nbody_io` — HDF5 Snapshot I/O"
Cohesion: 0.20
Nodes (10): `extract_orbits`, HDF5 snapshot format, Internal I/O functions, `_load_restart`, `nbody_streams.nbody_io` — HDF5 Snapshot I/O, `ParticleReader`, `read_snapshot`, `_save_restart` (+2 more)

### Community 195 - "run_restricted_nbody"
Cohesion: 0.07
Nodes (9): _history_at(), _particle_masses(), run_restricted_nbody(), _to_host(), pot_host(), TestAgamaOrbitCompat, orbit(), run() (+1 more)

### Community 197 - "_find_asymptote"
Cohesion: 0.15
Nodes (4): _find_asymptote(), _find_root(), _potential_from_density(), _SplineApproxFit

### Community 200 - "OrbSys"
Cohesion: 0.23
Nodes (9): orb_acc(), orb_eval6(), orb_init_step(), OrbSys, C, naf, neval, noise (+1 more)

### Community 201 - "test_guards.py"
Cohesion: 0.24
Nodes (9): _hernquist(), _rel_err(), test_coincident_particles(), test_integrator_galilean_invariance(), test_massless_tracers_finite_and_accurate(), test_nonpositive_softening_raises(), test_phi_excludes_self_term(), test_repeated_calls_deterministic() (+1 more)

### Community 202 - "_orbit.py"
Cohesion: 0.19
Nodes (7): _analytic_classes(), _analytic_source(), _get_module(), _n_threads(), orbit(), _orbit_impl(), _probe()

### Community 203 - "OrbDOP853"
Cohesion: 0.17
Nodes (10): OrbDOP853, accRel, h, k1, nbad, next, prev, preverr (+2 more)

### Community 204 - "test_cylspline_precision.py"
Cohesion: 0.43
Nodes (6): _pts(), _rel(), test_hessian_and_density_stay_float64(), test_pointwise(), test_routing(), test_tidal_difference()

### Community 205 - "_particle_sums"
Cohesion: 0.20
Nodes (5): _choose_grid_radii(), _get_fit_module(), _harmonic_tables(), _launch_shape(), _particle_sums()

### Community 206 - "timing_sweep.py"
Cohesion: 0.10
Nodes (14): child(), poll(), sample(), used(), main(), device_info(), main(), make_call() (+6 more)

### Community 207 - "Empirical radial profiles"
Cohesion: 0.33
Nodes (6): `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles, `empirical_velocity_anisotropy_profile`, `empirical_velocity_dispersion_profile`, `empirical_velocity_rms_profile`

### Community 210 - "OrbFrame"
Cohesion: 0.25
Nodes (8): OrbFrame, alpha, cur, end, first, M, w, x

### Community 270 - "_common.py"
Cohesion: 0.11
Nodes (12): _is_gpu_potential(), _select_backend(), _agama_orbit(), _compute_vel_disp_from_Potential(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles(), _get_prog_GalaxyModel() (+4 more)

### Community 289 - "test_multi_species.py"
Cohesion: 0.12
Nodes (7): _save_snapshot(), _validate_species(), _random_xv(), TestRunSimulationValidation, TestSmartSnapshotIO, TestSplitBySpecies, TestValidateSpecies

### Community 290 - "Reading API"
Cohesion: 0.67
Nodes (3): `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`, `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`, Reading API

### Community 291 - "[2.3.0] - 2026-05-12"
Cohesion: 0.20
Nodes (10): Example: basic self-gravity, Example: resume from crash, Example: with external potential, GPU memory management, Integration scheme, Parameters, Raises, Returns (+2 more)

### Community 293 - "timing_sweep.py"
Cohesion: 0.29
Nodes (6): Colours (theme-proof), Construction, Coordinates, Files, History, nbody_streams logo spec

### Community 296 - "LogHaloPotentialGPU"
Cohesion: 0.06
Nodes (18): DehnenSphericalPotentialGPU, DiskAnsatzPotentialGPU, HernquistPotentialGPU, IsochronePotentialGPU, LogHaloPotentialGPU, _make_kernels(), MiyamotoNagaiPotentialGPU, PlummerPotentialGPU (+10 more)

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.06
Nodes (31): Backend dispatch table, Backend-specific kwargs, Contents, Definition, Dynamical friction kwargs, Example, Example: GPU tree backend, Example: multi-species dark matter + stars (+23 more)

## Knowledge Gaps
- **289 isolated node(s):** `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PYTHONDONTWRITEBYTECODE` (+284 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1655 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **133 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.127) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR` to the rest of the system?**
  _289 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.07080200501253132 - nodes in this community are weakly interconnected._
- **Why does `generate_stream_coords()` connect `generate_stream_coords` to `_find_cudart`, `test_coords.py`, `__init__.py`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `tree_gravity_gpu()` (e.g. with `.close()` and `.theta()`) actually correct?**
  _`tree_gravity_gpu()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `sph_kernels.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09852216748768473 - nodes in this community are weakly interconnected._