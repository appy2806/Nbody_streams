# Graph Report - Nbody_streams  (2026-12-01)

## Corpus Check
- 145 files · ~245,605 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 26 file(s) not represented in the graph (top: .ipynb 8, (none) 6, .ini 4)

## Summary
- 3265 nodes · 6893 edges · 251 communities (118 shown, 133 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 384 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `8d0a0de9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- _AnalyticBase
- sph_kernels.py
- _load.py
- _nfw_potential
- numpy
- fields.py
- `nbody_streams.viz` — Visualization
- convert_coords
- create_particle_spray_stream
- PotentialGPU
- _build_single
- run_simulation
- generate_stream_coords
- _AnalyticBase
- tree_gravity_gpu
- CylSplineCoefs dataclass
- tempfile
- test_phase2_analytic.py
- os
- test_analytic_precision.py
- CellData
- test_newtons_third_law.py
- ParticleReader
- .radial_power
- test_phase2_analytic.py
- `nbody_streams.utils` — Analysis Utilities
- fit_dehnen_profile
- nbody_io.py
- load_agama_evolving_potential
- create_evolving_ini
- Treecode.h
- Treecode
- kpc km/s Msun unit system
- create_snapshot_dict
- .dark
- test_coords.py
- _coefs.py
- nbody_io.py
- run_nbody_gpu
- `nbody_streams.agama_helper`
- Changelog
- test_multi_species.py
- Species
- run.py
- _spheroid.py
- test_restart_files.py
- _random_xv
- MultipolePotentialGPU
- r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I
- Particle4
- UniformAccelerationGPU
- treewalk_warp
- treeGPU_interface.cu
- Ellipsoidal radius and particle selection (numba-accelerated).      Computes the
- _save_restart
- host_mem
- Generate num_pts points on a sphere using the Fibonacci spiral.      Points are
- Implementation internals
- load_agama_potential
- computeMultipoles.cu
- TreeGPU
- test_chandrasekhar.py
- Particle4
- run_simulation
- _find_cudart
- .alloc
- make_df_force_extra
- test_viz.py
- computeMultipoles.cu
- EvolvingPotentialGPU
- ScaledPotentialGPU
- transforms.py
- test_chandrasekhar.py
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
- agama_helper/__init__.py
- TestBoundCenterPhi
- TreeGPU
- read_coefs
- Quadrupole
- vector3
- Loading Agama potentials
- test_phase1_multipole.py
- nbody_streams/__init__.py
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
- cuda_mem
- plot_stream_evolution
- read_snapshot_times
- get_smoothing_lengths
- _AgamaTimeSpline
- Public API
- vec<3,float>
- _multipole_potential_kernel.cu
- _potential.py
- double_power_law_density
- GroupData
- TestConservationMultiSpecies
- .test_fallback_gives_reasonable_sigma
- Chandrasekhar dynamical friction
- cutil.h
- test_tree.py
- run_nbody_gpu
- timing_sweep.py
- .zeroed
- Chandrasekhar dynamical friction
- _IOClock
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
- plummer_v_circ
- _make_kernels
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
- run_restricted_nbody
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
- BuildCounters
- test_cylspline_precision.py
- __init__.py
- _is_uniform
- CylSplinePotentialGPU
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
9. `load_agama_evolving_potential()` - 37 edges
10. `CylSplinePotentialGPU` - 37 edges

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

## Communities (251 total, 133 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.06
Nodes (14): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationGPU (+6 more)

### Community 1 - "_AnalyticBase"
Cohesion: 0.22
Nodes (4): _AnalyticBase, AnalyticPotentialGPU(), _prep_xyz(), _squeeze()

### Community 2 - "sph_kernels.py"
Cohesion: 0.10
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 5 - "numpy"
Cohesion: 0.12
Nodes (10): test_materialize_potential_series_scaling_cylsp(), test_materialize_potential_series_scaling_mult(), test_materialize_potential_timeless_mult(), print_timings(), test_linkage_smoke(), test_find_center_with_velocity(), test_iterative_unbinding(), test_make_uneven_grid() (+2 more)

### Community 6 - "fields.py"
Cohesion: 0.05
Nodes (32): _compute_forces_cpu(), compute_nbody_forces_cpu(), compute_nbody_forces_gpu(), compute_nbody_potential_cpu(), compute_nbody_potential_gpu(), _compute_potential_cpu(), _fused(), _get_force_kernel() (+24 more)

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "create_particle_spray_stream"
Cohesion: 0.09
Nodes (8): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), create_particle_spray_stream(), _get_jacobi_rad_vel_mtx(), pot_host(), run(), TestCreateParticleSprayStream, TestICGenerators

### Community 10 - "PotentialGPU"
Cohesion: 0.12
Nodes (3): _has_time_table(), PotentialGPU(), TestMultiSectionINI

### Community 11 - "_build_single"
Cohesion: 0.23
Nodes (3): _build_single(), _rotate_sym6(), _RotatedBase

### Community 12 - "run_simulation"
Cohesion: 0.14
Nodes (5): _clamped_left_cubic_deriv_batch(), CompositePotentialGPU, _natural_cubic_deriv_batch(), _regularize_deriv(), _setup_cubic2d_nodes()

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "_AnalyticBase"
Cohesion: 0.16
Nodes (7): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_package_imports_without_cupy()

### Community 15 - "tree_gravity_gpu"
Cohesion: 0.10
Nodes (19): _apply_modifiers(), euler_matrix(), _rot_z(), RotatingPotentialGPU, TiltedPotentialGPU, Modifiers, _pair(), _pts() (+11 more)

### Community 17 - "tempfile"
Cohesion: 0.19
Nodes (5): _plummer_ic(), _read_schedule(), _run_both(), test_snapshot_steps_schedule_is_shared_formula(), test_tree_matches_direct_snapshot_schedule()

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.09
Nodes (21): _build_spheroid_direct(), SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot() (+13 more)

### Community 19 - "os"
Cohesion: 0.15
Nodes (6): build_py_with_tree, _build_tree_library(), setup_dummy_data(), test_cpu_integration(), test_environment_summary(), test_gpu_integration()

### Community 20 - "test_analytic_precision.py"
Cohesion: 0.12
Nodes (12): NFWPotentialGPU, _nfw_exact(), _rel(), test_dehnen_and_isochrone_large_radius(), test_disk_near_midplane(), test_float32_close_to_float64(), test_force_and_deriv_signs(), test_invalid_precision() (+4 more)

### Community 21 - "CellData"
Cohesion: 0.08
Nodes (19): buildOctant(), buildOctantBatch(), compute_level_begIdx(), computeBoundingBox(), computeGridAndBlockSize(), extract_eps(), minmax_block(), PendingWork (+11 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 24 - ".radial_power"
Cohesion: 0.05
Nodes (49): CylSplineCoefs, stack_coefs(), cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base(), cylsp_series(), cylsp_snaps() (+41 more)

### Community 25 - "test_phase2_analytic.py"
Cohesion: 0.15
Nodes (9): DehnenSphericalPotentialGPU, _frel(), GPUTimer, _hess_fd_check(), _pts(), _pts_king(), _rel(), run_comprehensive_benchmark() (+1 more)

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.07
Nodes (30): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles (+22 more)

### Community 28 - "nbody_io.py"
Cohesion: 0.12
Nodes (4): _compact_per_particle(), _make_times_ns(), _worker_write_shared(), _worker_write_shared_multi()

### Community 31 - "Treecode.h"
Cohesion: 0.12
Nodes (7): Treecode<real_t>::computeForces(), Treecode<real_t>::computeMultipoles(), groupByBeg, __device__, Treecode<real_t>::makeGroups(), rtc(), kernelSuccess()

### Community 32 - "Treecode"
Cohesion: 0.03
Nodes (53): Treecode, build_max_work, BUILD_PENDING_WORK_BYTES, cell_max, d_build_octCounter, d_build_octCounterN, d_build_workCount, d_build_workQueue (+45 more)

### Community 35 - ".dark"
Cohesion: 0.13
Nodes (4): _plummer_like(), TestDebugEnergy, TestOldAPIBackwardCompat, TestRunSimulationCPU

### Community 36 - "test_coords.py"
Cohesion: 0.12
Nodes (7): convert_to_vel_los(), _mock_stream(), test_optimizer_reduces_phi2_objective(), test_progenitor_pinned_for_multiple_streams(), test_progenitor_pinned_to_frame_origin(), test_stream_frame_rotation_is_orthonormal(), TestConvertToVelLos

### Community 37 - "_coefs.py"
Cohesion: 0.05
Nodes (18): _check_presence(), _check_stackable(), _check_unique_names(), _CoefTimeAxisMixin, _describe_grid_mismatch(), MultipoleCoefs, _stack_cylspl(), _stack_mult() (+10 more)

### Community 38 - "nbody_io.py"
Cohesion: 0.18
Nodes (18): _coerce_eps(), tree_gravity_gpu(), _self_gravity(), check_nan_inf(), direct_sum_max_eps(), generate_plummer(), hdr(), rel_err_stats() (+10 more)

### Community 39 - "run_nbody_gpu"
Cohesion: 0.18
Nodes (7): _direct_forces_gpu_soa(), _is_gpu_potential(), run_nbody_gpu(), _accelerations(), _cluster(), test_run_nbody_gpu_precisions_agree(), test_soa_hot_path_matches_public()

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "test_multi_species.py"
Cohesion: 0.07
Nodes (27): center_acceleration(), center_acceleration_table(), create_fire_evolving_ini(), read_center_splines(), read_rotation(), _spline_block(), write_center_acceleration(), write_center_splines() (+19 more)

### Community 43 - "Species"
Cohesion: 0.12
Nodes (7): run_simulation(), _build_particle_arrays(), Species, _split_by_species(), TestBuildParticleArrays, TestSpeciesDataclass, TestSplitBySpecies

### Community 44 - "run.py"
Cohesion: 0.20
Nodes (4): _compute_accelerations_cpu(), _compute_accelerations_tree(), place_on_orbit(), run_nbody_cpu()

### Community 45 - "_spheroid.py"
Cohesion: 0.18
Nodes (7): _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 46 - "test_restart_files.py"
Cohesion: 0.23
Nodes (10): make_plummer_sphere(), _ic(), _run(), test_continue_run_matches_straight_run(), test_restart_mass_softening_compaction(), test_restart_off(), test_restart_on(), test_run_nbody_cpu_defaults() (+2 more)

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 48 - "MultipolePotentialGPU"
Cohesion: 0.09
Nodes (6): MultipolePotentialGPU, make_axisym(), make_halo(), test_correctness(), test_speedup(), timeit()

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (32): countAtRootNode(), Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct() (+24 more)

### Community 50 - "Particle4"
Cohesion: 0.14
Nodes (11): direct_source(), _choose_split(), _get_kernel(), _split_launch_info(), _eval(), _system(), test_auto_split_large_n_is_unsplit(), test_auto_split_rule() (+3 more)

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
Cohesion: 0.08
Nodes (12): cuda_alive(), _find_cudart(), get_memory_fraction(), _gpu_ptr(), _ResInteractions, set_memory_fraction(), generate_plummer(), time_helper_api() (+4 more)

### Community 55 - "_save_restart"
Cohesion: 0.16
Nodes (7): _expand_per_particle(), _load_restart(), _save_restart(), _update_snapshot_times(), _save_restart_now(), f(), TestRestartFileSpecies

### Community 56 - "host_mem"
Cohesion: 0.23
Nodes (5): ~cuda_mem(), host_mem, ~host_mem(), n, ptr

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.08
Nodes (20): test_hubble_term_scales_with_a_h(), test_table_matches_the_closed_form(), _aH(), comoving_to_physical(), FlatLCDM, physical_to_comoving(), test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced() (+12 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "load_agama_potential"
Cohesion: 0.06
Nodes (18): load_agama_potential(), `load_agama_potential` / `load_agama_evolving_potential` with `gpu=True`, _pts(), _rel_force(), _rel_phi(), TestDiskGPUAccuracy, TestKingGPUAccuracy, TestLoadEvolvingGPU (+10 more)

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.17
Nodes (12): buildOctreeHost(), collect_leaves(), get_cell_levels(), shuffle_cells(), Treecode<real_t>::buildTree(), nodeMultipoles(), cellGroups(), emit() (+4 more)

### Community 61 - "TreeGPU"
Cohesion: 0.09
Nodes (15): read_cylspl_coefs(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises(), test_phi_is_not_dphi_dz(), test_phi_matches_the_phi_section_of_the_raw_file(), test_single_section_file_is_unchanged(), test_single_section_round_trip_is_byte_identical() (+7 more)

### Community 62 - "test_chandrasekhar.py"
Cohesion: 0.19
Nodes (5): _force_extra(), _sigma_scalar(), _get_sigma(), _shrinking_sphere_com(), TestShrinkingSphereCom

### Community 63 - "Particle4"
Cohesion: 0.12
Nodes (8): finalizeParticles(), addMonopole(), addQuadrupole(), leafMultipoles(), storeCell(), Particle4, __device__, packed_data

### Community 64 - "run_simulation"
Cohesion: 0.17
Nodes (12): Backend-specific kwargs, Dynamical friction kwargs, Example: GPU tree backend, Example: multi-species dark matter + stars, Example: single species, Example: with Chandrasekhar dynamical friction, Example: with external Agama potential, Parameters (+4 more)

### Community 65 - "_find_cudart"
Cohesion: 0.13
Nodes (15): clusters(), fmt(), galaxy(), galaxy_svg(), mark(), path_points(), rdp(), rdp_closed() (+7 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.12
Nodes (4): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra, TestSigmaLocalCircular

### Community 68 - "test_viz.py"
Cohesion: 0.21
Nodes (3): _close_figures(), orbit_data(), random_particles()

### Community 69 - "computeMultipoles.cu"
Cohesion: 0.11
Nodes (19): _cpu_build(), _cpu_build_obj(), _build_cylspline_data(), _build_multipole_data(), _determine_asympt_cylspline(), _sph_harm_agama_vect(), Known gotchas, _extra_terms() (+11 more)

### Community 70 - "EvolvingPotentialGPU"
Cohesion: 0.11
Nodes (13): EvolvingPotentialGPU, _lerp(), Accuracy, AGAMA_GPU, API, Composite types, CylSpl BFE - `CylSplinePotentialGPU`, File layout (+5 more)

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 73 - "test_chandrasekhar.py"
Cohesion: 0.07
Nodes (9): compute_sigma_r(), _is_gpu_potential(), _jeans_sigma_r(), _sigma_local_circular(), _to_numpy(), _isothermal_potential(), TestComputeSigmaR, TestOrbitDecay (+1 more)

### Community 74 - "_spheroid.py"
Cohesion: 0.21
Nodes (15): _as_agama_scale(), _pts(), _rel(), _scale_ampl_table(), _scale_table(), test_center_hermite_seven_column(), test_center_regression_not_a_knot_would_fail(), test_center_spline_matches_agama_spline() (+7 more)

### Community 75 - "main.py"
Cohesion: 0.05
Nodes (36): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), compute_iterative_boundness(), _compute_weighted_structure_tensor(), _density_peak_center(), empirical_circular_velocity_profile(), empirical_density_profile(), empirical_velocity_anisotropy_profile() (+28 more)

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "test_recentre.py"
Cohesion: 0.11
Nodes (14): _coerce(), _is_potential_ini(), _load_potential_ini(), _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64() (+6 more)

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
Nodes (15): buildOctantBody(), addBoxSize(), atomicAdd_double(), __forceinline__(), inclusive_scan_warp(), inclusive_segscan_warp(), inclusive_segscan_warp_step(), lanemask_le() (+7 more)

### Community 87 - "Quick-start workflow"
Cohesion: 0.40
Nodes (5): 1 — Fit and save coefficient files, 2 — Pack text files into HDF5, 3 — Inspect and modify coefficients, 4 — Load Agama potential, Quick-start workflow

### Community 88 - "test_recentre.py"
Cohesion: 0.15
Nodes (11): estimate_centre(), _gpu_centre(), _gpu_sub_cast(), _gpu_sub_cast_soa(), to_float32_relative(), to_float32_relative_soa(), _cluster(), _p99() (+3 more)

### Community 89 - "agama_helper/__init__.py"
Cohesion: 0.05
Nodes (37): _add_negative_m(), _as_existing_path(), _as_times(), _detect_expansion_type(), generate_lmax_pairs(), _is_source_sequence(), _read_auto_snapshot(), _read_cylspl_snapshot() (+29 more)

### Community 91 - "TreeGPU"
Cohesion: 0.09
Nodes (10): _max_n(), TreeGPU, _free(), _positions(), test_guard_model_covers_measured_footprint(), test_guard_rejects_too_many_particles(), test_memory_fraction(), test_realistic_trees_fit_initial_capacity() (+2 more)

### Community 92 - "read_coefs"
Cohesion: 0.10
Nodes (18): read_coefs(), Requirements, test_read_coefs_dispatches_to_the_section_aware_parser(), test_cylsp_three_section_series_h5_round_trip(), test_evolving_ini_round_trip_times_come_from_file(), test_group_name_accepts_any_ordered_container(), test_h5_explicit_group_name_ordering(), test_h5_explicit_group_name_pairs_stored_times_correctly() (+10 more)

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

### Community 97 - "nbody_streams/__init__.py"
Cohesion: 0.09
Nodes (7): Benchmarks, get_gpu_info(), PerformanceWarning, run_nbody_gpu_tree(), _ext_acc(), _is_gpu_potential(), test_integrator_galilean_invariance()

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

### Community 108 - "cuda_mem"
Cohesion: 0.20
Nodes (3): cuda_mem, n, ptr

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
Nodes (16): require_cupy(), _build_dehnen_gpu(), _build_disk_gpu(), _build_spheroid_gpu(), _compute_invPhi0(), _compute_outer_extrap(), _get_cylspl_kernel(), _get_cylspl_module() (+8 more)

### Community 117 - "double_power_law_density"
Cohesion: 0.47
Nodes (5): double_power_law_density(), _base(), _integrand(), rho(), objective()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 122 - "cutil.h"
Cohesion: 0.33
Nodes (3): CUTBoolean, CUTFalse, CUTTrue

### Community 123 - "test_tree.py"
Cohesion: 0.29
Nodes (5): error_report(), generate_plummer(), test_accuracy(), test_performance(), test_sanity()

### Community 124 - "run_nbody_gpu"
Cohesion: 0.18
Nodes (11): Constants, Contents, Example: direct method with specific kernel, Example: tree method, make_plummer_sphere, Method selection guidance, `nbody_streams.run`, Parameters (+3 more)

### Community 125 - "timing_sweep.py"
Cohesion: 0.07
Nodes (20): child(), poll(), sample(), used(), main(), crossover(), load(), main() (+12 more)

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

### Community 270 - "run_restricted_nbody"
Cohesion: 0.10
Nodes (10): _agama_orbit(), _compute_vel_disp_from_Potential(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles(), _get_prog_GalaxyModel(), _integrate_orbit_with_dynamical_friction(), equations_of_motion() (+2 more)

### Community 289 - ".dark"
Cohesion: 0.10
Nodes (8): _save_snapshot(), _validate_species(), _save_snap_now(), _random_xv(), TestParticleReaderMultiSpecies, TestRunSimulationValidation, TestSmartSnapshotIO, TestValidateSpecies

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
Nodes (10): DiskAnsatzPotentialGPU, HernquistPotentialGPU, IsochronePotentialGPU, LogHaloPotentialGPU, MiyamotoNagaiPotentialGPU, PlummerPotentialGPU, _precision_dtype(), _build_king_gpu() (+2 more)

### Community 297 - "BuildCounters"
Cohesion: 0.29
Nodes (7): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow

### Community 299 - "test_cylspline_precision.py"
Cohesion: 0.27
Nodes (8): pots(), _pts(), _rel(), test_hessian_and_density_stay_float64(), test_invalid_precision(), test_pointwise(), test_routing(), test_tidal_difference()

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.11
Nodes (19): Backend dispatch table, Contents, Definition, Example, make_plummer_sphere, Named constructors, `nbody_streams` — main package, Parameters (+11 more)

## Knowledge Gaps
- **235 isolated node(s):** `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PYTHONDONTWRITEBYTECODE` (+230 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1456 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **133 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.198) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR` to the rest of the system?**
  _235 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.06349206349206349 - nodes in this community are weakly interconnected._
- **Why does `generate_stream_coords()` connect `generate_stream_coords` to `test_coords.py`, `numpy`, `__init__.py`?**
  _High betweenness centrality (0.094) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `tree_gravity_gpu()` (e.g. with `.close()` and `.theta()`) actually correct?**
  _`tree_gravity_gpu()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `sph_kernels.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09852216748768473 - nodes in this community are weakly interconnected._