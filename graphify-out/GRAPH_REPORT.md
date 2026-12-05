# Graph Report - wt-tstart  (2026-12-05)

## Corpus Check
- 145 files · ~245,831 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 26 file(s) not represented in the graph (top: .ipynb 8, (none) 7, .ini 4)

## Summary
- 3271 nodes · 6902 edges · 245 communities (115 shown, 130 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 384 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f1f859a7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- _AnalyticBase
- sph_kernels.py
- MultipoleCoefs
- _nfw_potential
- test_utils.py
- tree_gravity_gpu
- `nbody_streams.viz` — Visualization
- convert_coords
- test_fast_sims.py
- PotentialGPU
- _build_single
- run_simulation
- generate_stream_coords
- _AnalyticBase
- tree_gravity_gpu
- CylSplineCoefs dataclass
- test_chandrasekhar.py
- test_phase2_analytic.py
- CylSplineCoefs
- test_analytic_precision.py
- CellData
- test_newtons_third_law.py
- ._write_old_format
- .radial_power
- test_phase2_analytic.py
- `nbody_streams.utils` — Analysis Utilities
- fit_dehnen_profile
- ParticleReader
- load_agama_evolving_potential
- create_evolving_ini
- Treecode.h
- Treecode
- kpc km/s Msun unit system
- create_snapshot_dict
- .dark
- test_coords.py
- _CoefTimeAxisMixin
- nbody_io.py
- run_nbody_gpu
- `nbody_streams.agama_helper`
- Changelog
- test_multi_species.py
- Species
- test_phase3_cylspline.py
- _spheroid.py
- nbody_streams/__init__.py
- _random_xv
- MultipolePotentialGPU
- r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I
- Particle4
- UniformAccelerationGPU
- treewalk_warp
- treeGPU_interface.cu
- Ellipsoidal radius and particle selection (numba-accelerated).      Computes the
- create_particle_spray_stream
- cuda_mem
- Generate num_pts points on a sphere using the Fibonacci spiral.      Points are
- Implementation internals
- _pts
- computeMultipoles.cu
- TreeGPU
- test_chandrasekhar.py
- TestLoadPotentialGPU
- run_restricted_nbody
- _find_cudart
- .alloc
- make_df_force_extra
- test_viz.py
- computeMultipoles.cu
- EvolvingPotentialGPU
- ScaledPotentialGPU
- transforms.py
- compute_sigma_r
- _spheroid.py
- main.py
- vec<4,float>
- plot_density
- test_recentre.py
- CylSplinePotentialGPU
- Writers and materialization
- run_nbody_gpu
- ShiftedPotentialGPU
- GPU potential evaluation (PotentialGPU)
- FIRE helpers
- Dynamical friction
- cuda_primitives.h
- Quick-start workflow
- test_recentre.py
- load_agama_potential
- TestBoundCenterPhi
- TreeGPU
- Quadrupole
- vector3
- Loading Agama potentials
- test_phase1_multipole.py
- _coefs.py
- index.md
- plots.py
- Quick start
- ThrustCachingAllocator
- _StepWatchdog
- convert_vectors
- render_surface_density
- _cylspl_potential_kernel.cu
- AGAMA_GPU — Development Notes
- test_phase3_cylspline.py
- test_zero_pruning.py
- plot_stream_evolution
- Supported potential types
- get_smoothing_lengths
- TestPerturberWindowBoundaries
- Public API
- vec<3,float>
- _multipole_potential_kernel.cu
- _potential.py
- fit_double_spheroid_profile
- GroupData
- TestConservationMultiSpecies
- .test_fallback_gives_reasonable_sigma
- Chandrasekhar dynamical friction
- compute_nbody_forces_gpu
- run_nbody_gpu
- os
- _fire.py
- Chandrasekhar dynamical friction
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
- TestAgamaOrbitCompat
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
- .dark
- Reading API
- [2.3.0] - 2026-05-12
- timing_sweep.py
- _analytic_potentials.py
- test_cylspline_precision.py
- __init__.py
- _is_uniform
- _GPUPotBase
- Species dataclass

## God Nodes (most connected - your core abstractions)
1. `PotentialGPU()` - 79 edges
2. `Treecode` - 77 edges
3. `tree_gravity_gpu()` - 61 edges
4. `read_coefs()` - 53 edges
5. `Species` - 52 edges
6. `MultipolePotentialGPU` - 49 edges
7. `load_agama_potential()` - 41 edges
8. `run_nbody_gpu_tree()` - 40 edges
9. `CylSplinePotentialGPU` - 37 edges
10. `load_agama_evolving_potential()` - 37 edges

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

## Communities (245 total, 130 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.06
Nodes (14): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationGPU (+6 more)

### Community 1 - "_AnalyticBase"
Cohesion: 0.26
Nodes (3): _AnalyticBase, _prep_xyz(), _squeeze()

### Community 2 - "sph_kernels.py"
Cohesion: 0.10
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 3 - "MultipoleCoefs"
Cohesion: 0.09
Nodes (13): MultipoleCoefs, _read_auto_snapshot(), read_mult_coefs(), _read_mult_snapshot(), Coefficient objects — one snapshot or a whole time series, Manipulating, Materialising and writing, Reading (+5 more)

### Community 5 - "test_utils.py"
Cohesion: 0.07
Nodes (16): uniform_spherical_grid(), plummer_density(), plummer_enclosed_mass(), plummer_v_circ(), test_empirical_circular_velocity(), test_empirical_density_profile(), test_empirical_velocity_anisotropy(), test_empirical_velocity_dispersion() (+8 more)

### Community 6 - "tree_gravity_gpu"
Cohesion: 0.07
Nodes (27): compute_nbody_forces_cpu(), compute_nbody_forces_gpu(), compute_nbody_potential_gpu(), _launch_direct(), _prepare_gpu_arrays(), _validate_inputs(), tree_gravity_gpu(), _self_gravity() (+19 more)

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "test_fast_sims.py"
Cohesion: 0.19
Nodes (4): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), _get_jacobi_rad_vel_mtx(), TestICGenerators

### Community 10 - "PotentialGPU"
Cohesion: 0.13
Nodes (3): _has_time_table(), PotentialGPU(), TestMultiSectionINI

### Community 11 - "_build_single"
Cohesion: 0.23
Nodes (3): _build_single(), _rotate_sym6(), _RotatedBase

### Community 12 - "run_simulation"
Cohesion: 0.09
Nodes (9): _clamped_left_cubic_deriv_batch(), CompositePotentialGPU, _compute_invPhi0(), _compute_outer_extrap(), _natural_cubic_deriv_batch(), _regularize_deriv(), _setup_cubic2d_nodes(), _solve_quintic_d2() (+1 more)

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "_AnalyticBase"
Cohesion: 0.16
Nodes (7): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_package_imports_without_cupy()

### Community 15 - "tree_gravity_gpu"
Cohesion: 0.10
Nodes (18): _apply_modifiers(), euler_matrix(), _rot_z(), RotatingPotentialGPU, TiltedPotentialGPU, _pair(), _pts(), _rel() (+10 more)

### Community 17 - "test_chandrasekhar.py"
Cohesion: 0.13
Nodes (8): _is_gpu_potential(), _force_extra(), _sigma_scalar(), _get_sigma(), _sigma_local_circular(), _to_numpy(), TestSigmaLocalCircular, TestToNumpy

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.09
Nodes (21): _build_spheroid_direct(), SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot() (+13 more)

### Community 19 - "CylSplineCoefs"
Cohesion: 0.13
Nodes (12): CylSplineCoefs, cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base(), cylsp_series(), cylsp_snaps(), _scale_cylsp() (+4 more)

### Community 20 - "test_analytic_precision.py"
Cohesion: 0.12
Nodes (12): NFWPotentialGPU, _nfw_exact(), _rel(), test_dehnen_and_isochrone_large_radius(), test_disk_near_midplane(), test_float32_close_to_float64(), test_force_and_deriv_signs(), test_invalid_precision() (+4 more)

### Community 21 - "CellData"
Cohesion: 0.06
Nodes (32): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow, buildOctant() (+24 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 24 - ".radial_power"
Cohesion: 0.05
Nodes (57): read_coefs(), stack_coefs(), test_read_coefs_dispatches_to_the_section_aware_parser(), mult_series(), mult_snaps(), _scale_mult(), test_column_missing_pair_raises_keyerror(), test_copy_is_deep_cylsp() (+49 more)

### Community 25 - "test_phase2_analytic.py"
Cohesion: 0.22
Nodes (8): _frel(), GPUTimer, _hess_fd_check(), _pts(), _pts_king(), _rel(), run_comprehensive_benchmark(), test_accuracy()

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.07
Nodes (30): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles (+22 more)

### Community 28 - "ParticleReader"
Cohesion: 0.16
Nodes (3): _make_times_ns(), ParticleReader, _worker_write_shared_multi()

### Community 31 - "Treecode.h"
Cohesion: 0.09
Nodes (9): Treecode<real_t>::computeForces(), Treecode<real_t>::computeMultipoles(), emit(), groupByBeg, __device__, Treecode<real_t>::makeGroups(), rtc(), kernelSuccess() (+1 more)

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
Cohesion: 0.06
Nodes (11): _as_existing_path(), _as_times(), _check_unique_names(), _CoefTimeAxisMixin, test_cylsp_string_round_trip_per_snapshot_of_series(), test_cylsp_string_round_trip_timeless(), test_radial_power_missing_l_no_time_axis(), test_radial_power_missing_l_with_time_axis() (+3 more)

### Community 38 - "nbody_io.py"
Cohesion: 0.26
Nodes (15): check_nan_inf(), direct_sum_max_eps(), generate_plummer(), hdr(), rel_err_stats(), subhdr(), test_edge_cases(), test_multi_species() (+7 more)

### Community 39 - "run_nbody_gpu"
Cohesion: 0.09
Nodes (13): _direct_forces_gpu_soa(), _fused(), _is_gpu_potential(), run_nbody_gpu(), _accelerations(), test_integrator_galilean_invariance(), _cluster(), test_run_nbody_gpu_precisions_agree() (+5 more)

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "test_multi_species.py"
Cohesion: 0.07
Nodes (25): center_acceleration(), center_acceleration_table(), read_rotation(), _spline_block(), write_center_acceleration(), write_center_splines(), rotation(), splines() (+17 more)

### Community 43 - "Species"
Cohesion: 0.19
Nodes (4): _build_particle_arrays(), Species, TestBuildParticleArrays, TestSpeciesDataclass

### Community 44 - "test_phase3_cylspline.py"
Cohesion: 0.21
Nodes (10): pots(), test_invalid_precision(), _pts(), _rel_deriv(), _rel_force(), _rel_phi(), test_accuracy(), test_mmax_sweep() (+2 more)

### Community 45 - "_spheroid.py"
Cohesion: 0.18
Nodes (7): _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 46 - "nbody_streams/__init__.py"
Cohesion: 0.04
Nodes (27): _compact_per_particle(), _expand_per_particle(), _IOClock, _load_restart(), _save_restart(), _update_snapshot_times(), _worker_write_shared(), _compute_accelerations_cpu() (+19 more)

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (30): Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct(), __forceinline__ int Particle4<double>::set_idx() (+22 more)

### Community 50 - "Particle4"
Cohesion: 0.08
Nodes (18): direct_source(), _choose_split(), _compute_forces_cpu(), compute_nbody_potential_cpu(), _compute_potential_cpu(), _get_force_kernel(), get_gpu_info(), _get_kernel() (+10 more)

### Community 51 - "UniformAccelerationGPU"
Cohesion: 0.20
Nodes (3): UniformAccelerationGPU, test_uniform_acceleration_float32(), test_constant_form()

### Community 52 - "treewalk_warp"
Cohesion: 0.20
Nodes (10): approxAcc(), directAcc(), __forceinline__ typename vec<4,real_t>::type add_acc(), ringAddr(), split_node_grav_impbh(), treewalk(), treewalk_warp(), GroupData (+2 more)

### Community 53 - "treeGPU_interface.cu"
Cohesion: 0.13
Nodes (25): check_particle4(), k_extract_unsorted(), k_load_pos_mass(), k_load_pos_mass_eps(), real_t, Res, w, x (+17 more)

### Community 54 - "Ellipsoidal radius and particle selection (numba-accelerated).      Computes the"
Cohesion: 0.06
Nodes (19): _coerce_eps(), cuda_alive(), _find_cudart(), get_memory_fraction(), _gpu_ptr(), _ResInteractions, set_memory_fraction(), generate_plummer() (+11 more)

### Community 56 - "cuda_mem"
Cohesion: 0.08
Nodes (11): cuda_mem, ~cuda_mem(), n, ptr, host_mem, ~host_mem(), n, ptr (+3 more)

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.07
Nodes (19): test_hubble_term_scales_with_a_h(), _aH(), comoving_to_physical(), FlatLCDM, physical_to_comoving(), test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced(), test_fit_recovers_parameters() (+11 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "_pts"
Cohesion: 0.09
Nodes (6): _pts(), _rel_force(), _rel_phi(), TestDiskGPUAccuracy, TestKingGPUAccuracy, TestPotentialGPUCaseInsensitive

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.14
Nodes (15): buildOctreeHost(), collect_leaves(), shuffle_cells(), sortLeafParticles(), Treecode<real_t>::buildTree(), addMonopole(), addQuadrupole(), leafMultipoles() (+7 more)

### Community 61 - "TreeGPU"
Cohesion: 0.13
Nodes (13): read_cylspl_coefs(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises(), test_phi_is_not_dphi_dz(), test_phi_matches_the_phi_section_of_the_raw_file(), test_single_section_file_is_unchanged(), test_single_section_round_trip_is_byte_identical() (+5 more)

### Community 65 - "_find_cudart"
Cohesion: 0.12
Nodes (17): clusters(), fmt(), galaxy(), galaxy_svg(), mark(), path_points(), rdp(), rdp_closed() (+9 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.14
Nodes (3): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra

### Community 68 - "test_viz.py"
Cohesion: 0.17
Nodes (6): crossover(), load(), main(), _close_figures(), orbit_data(), random_particles()

### Community 69 - "computeMultipoles.cu"
Cohesion: 0.15
Nodes (14): _build_cylspline_data(), _determine_asympt_cylspline(), _sph_harm_agama_vect(), _extra_terms(), _region(), _rel(), test_axis_is_limit_along_x(), test_grid_nodes_and_midpoints() (+6 more)

### Community 70 - "EvolvingPotentialGPU"
Cohesion: 0.14
Nodes (6): _coerce(), EvolvingPotentialGPU, _is_potential_ini(), _lerp(), _load_potential_ini(), Unified factory  — `PotentialGPU`

### Community 71 - "ScaledPotentialGPU"
Cohesion: 0.25
Nodes (3): ScaledPotentialGPU, _as_agama_scale(), test_scaled_potential_vs_agama()

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 73 - "compute_sigma_r"
Cohesion: 0.09
Nodes (5): compute_sigma_r(), _jeans_sigma_r(), _isothermal_potential(), TestComputeSigmaR, TestOrbitDecay

### Community 74 - "_spheroid.py"
Cohesion: 0.17
Nodes (15): _AgamaTimeSpline, _pts(), _rel(), _scale_ampl_table(), _scale_table(), test_center_hermite_seven_column(), test_center_regression_not_a_knot_would_fail(), test_center_spline_matches_agama_spline() (+7 more)

### Community 75 - "main.py"
Cohesion: 0.08
Nodes (26): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), compute_iterative_boundness(), _compute_weighted_structure_tensor(), _density_peak_center(), empirical_circular_velocity_profile(), empirical_density_profile(), empirical_velocity_anisotropy_profile() (+18 more)

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "test_recentre.py"
Cohesion: 0.16
Nodes (11): _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64(), test_ini_components_get_precision(), test_invalid_precision(), test_load_agama_potential_precision() (+3 more)

### Community 80 - "Writers and materialization"
Cohesion: 0.29
Nodes (7): `materialize_potential(*, center=None, interp_linear=True, gpu=False)`, `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`, `to_coef_string(t=None) -> str`, `to_coef_strings() -> list[str]`, `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`, `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`, Writers and materialization

### Community 81 - "run_nbody_gpu"
Cohesion: 0.15
Nodes (4): _error(), _MissingCuPy, _deferred(), _MissingKernel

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
Cohesion: 0.27
Nodes (14): addBoxSize(), atomicAdd_double(), __forceinline__(), inclusive_scan_warp(), inclusive_segscan_warp(), inclusive_segscan_warp_step(), lanemask_le(), lanemask_lt() (+6 more)

### Community 87 - "Quick-start workflow"
Cohesion: 0.40
Nodes (5): 1 — Fit and save coefficient files, 2 — Pack text files into HDF5, 3 — Inspect and modify coefficients, 4 — Load Agama potential, Quick-start workflow

### Community 88 - "test_recentre.py"
Cohesion: 0.15
Nodes (11): estimate_centre(), _gpu_centre(), _gpu_sub_cast(), _gpu_sub_cast_soa(), to_float32_relative(), to_float32_relative_soa(), _cluster(), _p99() (+3 more)

### Community 89 - "load_agama_potential"
Cohesion: 0.06
Nodes (28): _detect_expansion_type(), _cleanup_tmp_file(), _extract_int_from_group(), _get_fast_tmp_dir(), read_coef_string(), _resolve_center(), _resolve_coef_string(), write_coef_to_h5() (+20 more)

### Community 91 - "TreeGPU"
Cohesion: 0.08
Nodes (14): Benchmarks, _max_n(), TreeGPU, run_nbody_gpu_tree(), _ext_acc(), _is_gpu_potential(), _save_restart_now(), _free() (+6 more)

### Community 93 - "Quadrupole"
Cohesion: 0.17
Nodes (4): Quadrupole, __device__, q0, q1

### Community 94 - "vector3"
Cohesion: 0.12
Nodes (9): dvec3, fvec3, maxeach(), mineach(), operator <<(), vector3, x, y (+1 more)

### Community 95 - "Loading Agama potentials"
Cohesion: 0.50
Nodes (4): `create_evolving_ini(times, coef_paths, output_path, interp_linear=True) -> str`, `load_agama_evolving_potential(source, times=None, *, group_names=None, dataset_name="coefs", center=None, interp_linear=True, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`, `load_agama_potential(source, group_name="snap_000", dataset_name="coefs", center=None, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`, Loading Agama potentials

### Community 96 - "test_phase1_multipole.py"
Cohesion: 0.29
Nodes (11): _make_from_agama(), _make_from_coef_file(), _pts(), _rel_force(), _rel_phi(), _rel_scalar(), run_precomputed_benchmark(), run_speedup_benchmark() (+3 more)

### Community 97 - "_coefs.py"
Cohesion: 0.09
Nodes (13): _check_presence(), _check_stackable(), _describe_grid_mismatch(), generate_lmax_pairs(), _is_source_sequence(), _read_cylspl_snapshot(), _reject_group_name(), _resolve_snapshot_strings() (+5 more)

### Community 98 - "index.md"
Cohesion: 0.21
Nodes (8): Quick start guide, Documentation, Example notebooks, How to cite, Installation, License, Performance, Quick start

### Community 99 - "plots.py"
Cohesion: 0.11
Nodes (7): _aggregate_data_chunk(), _extract_particles_at_step(), _gauss_filter_surf_dens(), _generate_ticks(), plot_mollweide(), plot_stream_sky(), TestPlotMollweide

### Community 100 - "Quick start"
Cohesion: 0.15
Nodes (13): Choosing a backend, Core package, CPU fallback (no GPU required), GPU support (CuPy), GPU tree code, Hello world: Plummer sphere self-gravity, Installation, Next steps (+5 more)

### Community 101 - "ThrustCachingAllocator"
Cohesion: 0.25
Nodes (3): ThrustCachingAllocator, allocated, free_blocks

### Community 103 - "convert_vectors"
Cohesion: 0.20
Nodes (4): `convert_vectors`, convert_vectors(), vec, TestConvertVectors

### Community 105 - "_cylspl_potential_kernel.cu"
Cohesion: 0.13
Nodes (26): bicubic_patch(), binSearch_device(), cyl_hess_to_cart(), CylCell, hR, hz, ihR, ihz (+18 more)

### Community 106 - "AGAMA_GPU — Development Notes"
Cohesion: 0.20
Nodes (9): AGAMA_GPU — Development Notes, Architecture decisions, File layout, Kernel design, Non-uniform grid resampling, Numerical precision, Outer extrapolation, Performance (+1 more)

### Community 107 - "test_phase3_cylspline.py"
Cohesion: 0.12
Nodes (21): _read_accel_table(), _acc_table(), _acc_table_jumpy(), _pts(), _rel(), test_agama_object_conversion_rejected(), test_bad_shape_rejected(), test_composite_with_nfw() (+13 more)

### Community 108 - "test_zero_pruning.py"
Cohesion: 0.36
Nodes (5): make_axisym(), make_halo(), test_correctness(), test_speedup(), timeit()

### Community 110 - "Supported potential types"
Cohesion: 0.33
Nodes (6): Composite types, CylSpl BFE - `CylSplinePotentialGPU`, Modifiers, Multipole BFE — `MultipolePotentialGPU`, Supported potential types, Time-dependent shape — `_spheroid.py`

### Community 113 - "Public API"
Cohesion: 0.25
Nodes (8): `create_ic_particle_spray_chen2025`, `create_ic_particle_spray_fardal2015`, `create_particle_spray_stream`, Dynamical friction, `nbody_streams.fast_sims` — Fast Stream Generation, Perturber potential, Public API, `run_restricted_nbody`

### Community 114 - "vec<3,float>"
Cohesion: 0.22
Nodes (9): `center_acceleration(center_splines, rotation, cosmo, t_range=None, n_samples=1201, gpu=False)`, `center_acceleration_table(...) -> ndarray (n_samples, 4)`, Comoving host frame, End-to-end, Gotchas: units and end knots, `read_center_splines(file_pattern) -> list[BSpline]`, `read_rotation(sim_dir, nsnap=600, spl=True, subdir="potential/10kpc") -> ndarray`, `write_center_acceleration(path, center_splines, rotation, cosmo, t_range=None, n_samples=1201, ini=True) -> str` (+1 more)

### Community 115 - "_multipole_potential_kernel.cu"
Cohesion: 0.36
Nodes (9): multipole_density_kernel(), multipole_eval_device(), multipole_force_kernel(), multipole_force_kernel_f32(), multipole_hess_kernel(), multipole_potential_kernel(), multipole_potential_kernel_f32(), quintic_eval() (+1 more)

### Community 116 - "_potential.py"
Cohesion: 0.07
Nodes (17): DehnenSphericalPotentialGPU, DiskAnsatzPotentialGPU, IsochronePotentialGPU, require_cupy(), _build_dehnen_gpu(), _build_disk_gpu(), _build_king_gpu(), _build_spheroid_gpu() (+9 more)

### Community 117 - "fit_double_spheroid_profile"
Cohesion: 0.27
Nodes (7): double_power_law_density(), _base(), _integrand(), rho(), fit_double_spheroid_profile(), objective(), test_fit_double_spheroid_profile()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 122 - "compute_nbody_forces_gpu"
Cohesion: 0.40
Nodes (5): compute_nbody_forces_gpu, Example, Parameters, Raises, Returns

### Community 124 - "run_nbody_gpu"
Cohesion: 0.18
Nodes (11): Constants, Contents, Example: direct method with specific kernel, Example: tree method, make_plummer_sphere, Method selection guidance, `nbody_streams.run`, Parameters (+3 more)

### Community 125 - "os"
Cohesion: 0.05
Nodes (24): child(), poll(), sample(), used(), main(), device_info(), main(), make_call() (+16 more)

### Community 126 - "_fire.py"
Cohesion: 0.10
Nodes (11): _add_negative_m(), create_fire_evolving_ini(), load_fire_pot(), _prepare_cylspl(), _prepare_mult(), read_center_splines(), read_snapshot_times(), create_evolving_ini() (+3 more)

### Community 129 - "nbody_streams — Documentation"
Cohesion: 0.67
Nodes (3): Building docs (future), Module reference, nbody_streams — Documentation

### Community 131 - "PotentialGPU"
Cohesion: 0.19
Nodes (5): create_snapshot_dict(), fit_potential(), _require_agama(), _sample_disk(), _sample_spherical()

### Community 145 - "`nbody_streams.fields`"
Cohesion: 0.10
Nodes (20): compute_nbody_forces_cpu, compute_nbody_potential_cpu, compute_nbody_potential_gpu, Contents, Example, Example, Example, get_gpu_info (+12 more)

### Community 146 - "`nbody_streams.nbody_io` — HDF5 Snapshot I/O"
Cohesion: 0.20
Nodes (10): `extract_orbits`, HDF5 snapshot format, Internal I/O functions, `_load_restart`, `nbody_streams.nbody_io` — HDF5 Snapshot I/O, `ParticleReader`, `read_snapshot`, `_save_restart` (+2 more)

### Community 178 - "TestAgamaOrbitCompat"
Cohesion: 0.13
Nodes (4): pot_host(), TestAgamaOrbitCompat, orbit(), run()

### Community 270 - "_common.py"
Cohesion: 0.15
Nodes (8): _agama_orbit(), _compute_vel_disp_from_Potential(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles(), _get_prog_GalaxyModel(), _integrate_orbit_with_dynamical_friction(), equations_of_motion()

### Community 289 - ".dark"
Cohesion: 0.11
Nodes (9): _save_snapshot(), _validate_species(), _save_snap_now(), _random_xv(), TestParticleReaderMultiSpecies, TestRunSimulationValidation, TestSmartSnapshotIO, TestSplitBySpecies (+1 more)

### Community 290 - "Reading API"
Cohesion: 0.67
Nodes (3): `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`, `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`, Reading API

### Community 291 - "[2.3.0] - 2026-05-12"
Cohesion: 0.20
Nodes (10): Example: basic self-gravity, Example: resume from crash, Example: with external potential, GPU memory management, Integration scheme, Parameters, Raises, Returns (+2 more)

### Community 293 - "timing_sweep.py"
Cohesion: 0.29
Nodes (6): Colours (theme-proof), Construction, Coordinates, Files, History, nbody_streams logo spec

### Community 296 - "_analytic_potentials.py"
Cohesion: 0.09
Nodes (8): AnalyticPotentialGPU(), HernquistPotentialGPU, LogHaloPotentialGPU, _make_kernels(), MiyamotoNagaiPotentialGPU, PlummerPotentialGPU, _precision_dtype(), Analytic — `_analytic_potentials.py`

### Community 299 - "test_cylspline_precision.py"
Cohesion: 0.31
Nodes (7): pots(), _pts(), _rel(), test_hessian_and_density_stay_float64(), test_pointwise(), test_routing(), test_tidal_difference()

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.06
Nodes (31): Backend dispatch table, Backend-specific kwargs, Contents, Definition, Dynamical friction kwargs, Example, Example: GPU tree backend, Example: multi-species dark matter + stars (+23 more)

## Knowledge Gaps
- **235 isolated node(s):** `allocated`, `free_blocks`, `hR`, `hz`, `ihR` (+230 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1459 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **130 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.162) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `allocated`, `free_blocks`, `hR` to the rest of the system?**
  _235 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.06349206349206349 - nodes in this community are weakly interconnected._
- **Why does `generate_stream_coords()` connect `generate_stream_coords` to `_find_cudart`, `test_coords.py`, `__init__.py`?**
  _High betweenness centrality (0.073) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `tree_gravity_gpu()` (e.g. with `.close()` and `.theta()`) actually correct?**
  _`tree_gravity_gpu()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `sph_kernels.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10317460317460317 - nodes in this community are weakly interconnected._