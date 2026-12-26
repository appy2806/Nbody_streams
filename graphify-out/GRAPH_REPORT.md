# Graph Report - Nbody_streams  (2026-12-26)

## Corpus Check
- 185 files · ~378,056 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 28 file(s) not represented in the graph (top: .ipynb 11, (none) 6, .ini 4)

## Summary
- 4236 nodes · 9353 edges · 286 communities (146 shown, 140 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 458 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `26b577e0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- .dark
- sph_kernels.py
- CompositePotentialGPU
- _nfw_potential
- test_multi_species.py
- _CPUBackend
- `nbody_streams.viz` — Visualization
- convert_coords
- numpy
- numpy
- time
- .scale_factor
- generate_stream_coords
- test_orbit_host.py
- test_rotation_modifiers.py
- CylSplineCoefs dataclass
- test_precision_edges.py
- test_phase2_analytic.py
- test_recentre.py
- _AnalyticBase
- buildTree.cu
- test_newtons_third_law.py
- pathlib
- test_comprehensive.py
- test_fit_multipole.py
- `nbody_streams.utils` — Analysis Utilities
- fit_dehnen_profile
- jzfmm_vs_tree.py
- load_agama_evolving_potential
- create_evolving_ini
- Treecode.h
- Treecode
- kpc km/s Msun unit system
- create_snapshot_dict
- _dx
- test_coords.py
- _isothermal_potential
- pytest
- ShiftedPotentialGPU
- `nbody_streams.agama_helper`
- Changelog
- _fire.py
- run_restricted_nbody
- AGAMA_GPU
- read_cylspl_coefs
- test_advanced.py
- _random_xv
- test_multipole_nonuniform.py
- r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I
- test_fast_sims_gpu.py
- test_multipole_edges.py
- treewalk_warp
- treeGPU_interface.cu
- run_nbody_gpu_tree
- run.py
- cuda_mem
- Generate num_pts points on a sphere using the Fibonacci spiral.      Points are
- Implementation internals
- _coefs.py
- computeMultipoles.cu
- PotentialGPU
- test_external_force.py
- Particle4
- xyz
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
- test_nan_guard.py
- vec<4,float>
- plot_density
- math
- test_no_cupy.py
- Writers and materialization
- _dpsi_table
- _orbit_kernel.cu
- GPU potential evaluation (PotentialGPU)
- FIRE helpers
- Dynamical friction
- cuda_primitives.h
- Quick-start workflow
- _orbit_host.py
- run_nbody_gpu
- TestBoundCenterPhi
- _stack_cylspl
- ThrustCachingAllocator
- Quadrupole
- vector3
- Loading Agama potentials
- OrbDesc
- compute_nbody_forces_gpu
- index.md
- plots.py
- Quick start
- TestPerturberWindowBoundaries
- OrbDPRKN8
- convert_vectors
- render_surface_density
- _cylspl_potential_kernel.cu
- nbody_streams/__init__.py
- test_phase3_cylspline.py
- _dwarf
- plot_stream_evolution
- create_particle_spray_stream
- get_smoothing_lengths
- mfit_angular
- Public API
- vec<3,float>
- _multipole_potential_kernel.cu
- _backend.py
- parametrize
- GroupData
- _MissingKernel
- read_rotation
- Chandrasekhar dynamical friction
- _orbit.py
- _fit_cylspline.py
- run_nbody_gpu
- test_multi_species.py
- run_simulation
- Chandrasekhar dynamical friction
- BuildCounters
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
- _build_multipole_data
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
- TestAgamaOrbitCompat
- _GPUBackend
- fit_cylspline_gpu
- os
- ._write_old_format
- OrbSys
- _find_asymptote
- test_small_n.py
- OrbDOP853
- _LogDensityFit
- load_fire_pot
- _shrinking_sphere_com
- test_multipole_precision.py
- Empirical radial profiles
- _Basis
- OrbFrame
- _StepWatchdog
- cpu_launches
- .test_fallback_gives_reasonable_sigma
- test_fit_cylspline.py
- nbody_io.py
- _cylspline_fit_kernel.cu
- _CoefTimeAxisMixin
- .static
- numpy
- test_particle_sums_match_numpy
- CylSplineCoefs
- double_power_law_density
- test_cylspline_precision.py
- test_newtons_third_law.py
- test_basic.py
- _Tables
- splines
- test_empirical_density_profile
- workdir
- test_agama_mass_unit
- plummer_v_circ
- test_green_function_is_not_finite_on_the_ring
- _parallel_h5.py
- test_fit_potential_gpu_does_not_need_agama
- AGAMA_GPU — Development Notes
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
- _parse_symmetry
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
- Reading API
- timing_sweep.py
- _agama_nodes
- _potential.py
- __init__.py
- Species dataclass

## God Nodes (most connected - your core abstractions)
1. `PotentialGPU()` - 129 edges
2. `tree_gravity_gpu()` - 81 edges
3. `Treecode` - 78 edges
4. `MultipolePotentialGPU` - 63 edges
5. `read_coefs()` - 60 edges
6. `Species` - 58 edges
7. `run_nbody_gpu_tree()` - 43 edges
8. `fit_cylspline_gpu()` - 41 edges
9. `load_agama_potential()` - 41 edges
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

## Communities (286 total, 140 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.06
Nodes (15): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationGPU (+7 more)

### Community 1 - ".dark"
Cohesion: 0.12
Nodes (4): _plummer_like(), TestDebugEnergy, TestOldAPIBackwardCompat, TestRunSimulationCPU

### Community 2 - "sph_kernels.py"
Cohesion: 0.10
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 3 - "CompositePotentialGPU"
Cohesion: 0.08
Nodes (10): _build_single(), _coerce(), CompositePotentialGPU, _GPUPotBase, _is_potential_ini(), _load_potential_ini(), _normalize_params(), _pop_ci() (+2 more)

### Community 5 - "test_multi_species.py"
Cohesion: 0.12
Nodes (5): _build_particle_arrays(), _emit_performance_warnings(), PerformanceWarning, TestBuildParticleArrays, TestPerformanceWarnings

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "numpy"
Cohesion: 0.05
Nodes (40): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), compute_iterative_boundness(), _compute_weighted_structure_tensor(), _density_peak_center(), empirical_circular_velocity_profile(), empirical_density_profile(), empirical_velocity_anisotropy_profile() (+32 more)

### Community 10 - "numpy"
Cohesion: 0.09
Nodes (42): _agama(), _agama_sampled(), _analytic_snapshots(), _dx(), _evolving_files(), _host_pair(), _ics(), _piecewise() (+34 more)

### Community 11 - "time"
Cohesion: 0.07
Nodes (16): load(), main(), _coerce_eps(), cuda_alive(), _find_cudart(), get_memory_fraction(), _gpu_ptr(), _ResInteractions (+8 more)

### Community 12 - ".scale_factor"
Cohesion: 0.12
Nodes (9): test_hubble_term_scales_with_a_h(), test_table_matches_the_closed_form(), FlatLCDM, test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced(), test_hubble_parameter_is_adot_over_a(), test_present_day_age_is_sensible(), test_redshift_matches_scale_factor() (+1 more)

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "test_orbit_host.py"
Cohesion: 0.12
Nodes (15): _evolving(), _both(), _check_fields(), _check_orbits(), fresh(), test_host_composite_of_many(), test_host_copies_follow_their_arrays(), test_host_evolving() (+7 more)

### Community 15 - "test_rotation_modifiers.py"
Cohesion: 0.08
Nodes (20): euler_matrix(), _rot_z(), _rotate_sym6(), _RotatedBase, RotatingPotentialGPU, TiltedPotentialGPU, Modifiers, _pair() (+12 more)

### Community 17 - "test_precision_edges.py"
Cohesion: 0.10
Nodes (23): _agama_fields(), analytic(), _comoving_host(), cyl(), _fd_deriv(), _fields(), multipoles(), _points() (+15 more)

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.09
Nodes (20): SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot(), test_hessian_matches_finite_difference() (+12 more)

### Community 19 - "test_recentre.py"
Cohesion: 0.15
Nodes (11): estimate_centre(), _gpu_centre(), _gpu_sub_cast(), _gpu_sub_cast_soa(), to_float32_relative(), to_float32_relative_soa(), _cluster(), _p99() (+3 more)

### Community 20 - "_AnalyticBase"
Cohesion: 0.22
Nodes (4): _AnalyticBase, AnalyticPotentialGPU(), _prep_xyz(), _squeeze()

### Community 21 - "buildTree.cu"
Cohesion: 0.07
Nodes (22): buildOctant(), buildOctantBatch(), compute_level_begIdx(), computeBoundingBox(), computeGridAndBlockSize(), countAtRootNode(), extract_eps(), finalizeParticles() (+14 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 23 - "pathlib"
Cohesion: 0.12
Nodes (9): test_integrator_galilean_invariance(), _cluster(), test_run_nbody_gpu_precisions_agree(), test_soa_hot_path_matches_public(), _plummer_ic(), _read_schedule(), _run_both(), test_snapshot_steps_schedule_is_shared_formula() (+1 more)

### Community 24 - "test_comprehensive.py"
Cohesion: 0.26
Nodes (15): check_nan_inf(), direct_sum_max_eps(), generate_plummer(), hdr(), rel_err_stats(), subhdr(), test_edge_cases(), test_multi_species() (+7 more)

### Community 25 - "test_fit_multipole.py"
Cohesion: 0.11
Nodes (30): fit_multipole_gpu(), _agama_lambdas(), _bad_inputs(), _directions(), _errors(), _fit(), _force_error(), _halo() (+22 more)

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.08
Nodes (24): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `fibonacci_sphere_grid`, `find_center`, `find_center_position` (deprecated) (+16 more)

### Community 28 - "jzfmm_vs_tree.py"
Cohesion: 0.20
Nodes (10): grow_ilist(), hernquist(), jz_config(), ref_acc(), ref_grad(), rel_err(), run_forces(), f() (+2 more)

### Community 31 - "Treecode.h"
Cohesion: 0.12
Nodes (7): Treecode<real_t>::computeForces(), Treecode<real_t>::computeMultipoles(), groupByBeg, __device__, Treecode<real_t>::makeGroups(), rtc(), kernelSuccess()

### Community 32 - "Treecode"
Cohesion: 0.03
Nodes (54): Treecode, build_max_work, BUILD_PENDING_WORK_BYTES, cell_max, cellEpsMode, d_build_octCounter, d_build_octCounterN, d_build_workCount (+46 more)

### Community 35 - "_dx"
Cohesion: 0.17
Nodes (12): _dx(), _spray(), test_backend_follows_the_host(), test_custom_stripping_times(), test_float32_host(), test_gpu_backend_without_agama_objects(), test_rnb_with_progenitor_on_cpu_or_gpu(), test_seed_and_convergence() (+4 more)

### Community 36 - "test_coords.py"
Cohesion: 0.12
Nodes (7): convert_to_vel_los(), _mock_stream(), test_optimizer_reduces_phi2_objective(), test_progenitor_pinned_for_multiple_streams(), test_progenitor_pinned_to_frame_origin(), test_stream_frame_rotation_is_orthonormal(), TestConvertToVelLos

### Community 37 - "_isothermal_potential"
Cohesion: 0.09
Nodes (5): compute_sigma_r(), _jeans_sigma_r(), _isothermal_potential(), TestComputeSigmaR, TestOrbitDecay

### Community 38 - "pytest"
Cohesion: 0.05
Nodes (55): read_coefs(), stack_coefs(), test_read_coefs_dispatches_to_the_section_aware_parser(), mult_series(), mult_snaps(), _scale_mult(), test_column_missing_pair_raises_keyerror(), test_copy_is_deep_cylsp() (+47 more)

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "_fire.py"
Cohesion: 0.10
Nodes (18): center_acceleration(), center_acceleration_table(), read_center_splines(), _spline_block(), write_center_acceleration(), write_center_splines(), test_center_acceleration_force_matches_the_table(), test_center_spline_text_round_trip_is_exact() (+10 more)

### Community 43 - "run_restricted_nbody"
Cohesion: 0.11
Nodes (7): _is_gpu_potential(), _select_backend(), _history_at(), _particle_masses(), run_restricted_nbody(), _to_host(), TestRunRestrictedNbody

### Community 44 - "AGAMA_GPU"
Cohesion: 0.06
Nodes (28): MultipoleCoefs, read_mult_coefs(), _filter_fn(), Accuracy, AGAMA_GPU, API, Coefficient objects — one snapshot or a whole time series, Composite types (+20 more)

### Community 45 - "read_cylspl_coefs"
Cohesion: 0.13
Nodes (13): read_cylspl_coefs(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises(), test_phi_is_not_dphi_dz(), test_phi_matches_the_phi_section_of_the_raw_file(), test_single_section_file_is_unchanged(), test_single_section_round_trip_is_byte_identical() (+5 more)

### Community 46 - "test_advanced.py"
Cohesion: 0.14
Nodes (6): build_py_with_tree, _build_tree_library(), setup_dummy_data(), test_cpu_integration(), test_environment_summary(), test_gpu_integration()

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 48 - "test_multipole_nonuniform.py"
Cohesion: 0.08
Nodes (13): _get_kernel(), MultipolePotentialGPU, _grid(), _king(), _points(), test_float32_on_a_resampled_grid(), test_irregular_grid_with_harmonics(), test_king_inside_the_first_node() (+5 more)

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (31): Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct(), __forceinline__ int Particle4<double>::set_idx() (+23 more)

### Community 50 - "test_fast_sims_gpu.py"
Cohesion: 0.15
Nodes (13): _dwarf(), _radii(), _rnb(), test_jacobi_radius_matches(), test_rnb_dynamical_friction_orbit(), test_rnb_given_particles(), test_rnb_matches_cpu_statistically(), test_rnb_other_profiles() (+5 more)

### Community 51 - "test_multipole_edges.py"
Cohesion: 0.13
Nodes (16): _asymptotes(), _central_coefs(), _power_law_coefs(), built(), _direct_sum(), _points(), _regions(), test_central_fit_of_a_cored_and_a_cusped_profile() (+8 more)

### Community 52 - "treewalk_warp"
Cohesion: 0.20
Nodes (10): approxAcc(), directAcc(), __forceinline__ typename vec<4,real_t>::type add_acc(), ringAddr(), split_node_grav_impbh(), treewalk(), treewalk_warp(), GroupData (+2 more)

### Community 53 - "treeGPU_interface.cu"
Cohesion: 0.12
Nodes (27): check_particle4(), k_extract_unsorted(), k_load_pos_mass(), k_load_pos_mass_eps(), real_t, Res, w, x (+19 more)

### Community 54 - "run_nbody_gpu_tree"
Cohesion: 0.06
Nodes (36): child(), poll(), sample(), used(), _cell_softening_mode(), _max_n(), tree_gravity_gpu(), TreeGPU (+28 more)

### Community 55 - "run.py"
Cohesion: 0.05
Nodes (27): Benchmarks, _expand_per_particle(), _IOClock, _load_restart(), _save_restart(), _update_snapshot_times(), _check_finite(), _compute_accelerations_cpu() (+19 more)

### Community 56 - "cuda_mem"
Cohesion: 0.08
Nodes (11): cuda_mem, ~cuda_mem(), n, ptr, host_mem, ~host_mem(), n, ptr (+3 more)

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.15
Nodes (9): _aH(), comoving_to_physical(), physical_to_comoving(), test_fit_recovers_parameters(), test_fit_rejects_bad_input(), test_hubble_flow_sign(), test_static_transforms_are_the_identity(), test_transform_round_trip() (+1 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "_coefs.py"
Cohesion: 0.04
Nodes (29): _as_existing_path(), _check_unique_names(), _CoefTimeAxisMixin, _detect_expansion_type(), generate_lmax_pairs(), _is_source_sequence(), _read_auto_snapshot(), _read_cylspl_snapshot() (+21 more)

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.20
Nodes (11): buildOctreeHost(), collect_leaves(), shuffle_cells(), sortLeafParticles(), Treecode<real_t>::buildTree(), nodeMultipoles(), cellGroups(), CellData (+3 more)

### Community 61 - "PotentialGPU"
Cohesion: 0.04
Nodes (19): read_coef_string(), _resolve_coef_string(), write_coef_to_h5(), write_snapshot_coefs_to_h5(), load_agama_potential(), _pts(), _rel_force(), _rel_phi() (+11 more)

### Community 62 - "test_external_force.py"
Cohesion: 0.09
Nodes (16): ExternalPotential, _HostForce, _is_gpu_potential(), _takes_time(), Host, _in_place(), _run(), Static (+8 more)

### Community 63 - "Particle4"
Cohesion: 0.12
Nodes (7): addMonopole(), addQuadrupole(), leafMultipoles(), storeCell(), Particle4, __device__, packed_data

### Community 65 - "_find_cudart"
Cohesion: 0.10
Nodes (18): clusters(), fmt(), galaxy(), galaxy_svg(), mark(), path_points(), rdp(), rdp_closed() (+10 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.14
Nodes (3): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra

### Community 68 - "ScaledPotentialGPU"
Cohesion: 0.17
Nodes (6): crossover(), load(), main(), _close_figures(), orbit_data(), random_particles()

### Community 69 - "CylSplinePotentialGPU"
Cohesion: 0.06
Nodes (23): _asympt_geometry(), _clamped_left_cubic_deriv_batch(), CylSplinePotentialGPU, _determine_asympt_cylspline(), _get_cylspl_kernel(), _natural_cubic_deriv_batch(), _prep_xyz(), _regularize_deriv() (+15 more)

### Community 70 - "test_cylspline_agama.py"
Cohesion: 0.14
Nodes (15): _build_cylspline_data(), _sph_harm_agama_vect(), _extra_terms(), pots(), _region(), _rel(), test_axis_is_limit_along_x(), test_density_vs_agama() (+7 more)

### Community 71 - "warnings"
Cohesion: 0.13
Nodes (8): _is_gpu_potential(), _force_extra(), _sigma_scalar(), _get_sigma(), _sigma_local_circular(), _to_numpy(), TestSigmaLocalCircular, TestToNumpy

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 74 - "agama"
Cohesion: 0.09
Nodes (28): ScaledPotentialGPU, _make_from_agama(), _make_from_coef_file(), _pts(), _rel_force(), _rel_phi(), _rel_scalar(), run_precomputed_benchmark() (+20 more)

### Community 75 - "test_nan_guard.py"
Cohesion: 0.27
Nodes (6): run_simulation(), test_nonfinite_initial_conditions_raise(), test_particles_going_nonfinite_raise(), bad_force(), force(), _xv()

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "math"
Cohesion: 0.18
Nodes (9): _exp(), _fcmp(), _nonuniform_grid(), spacing(), Agreement with Agama, and what limits it, Deliberate differences from Agama, `fit_cylspline_gpu` (CylSpline fit from particles), float32 (+1 more)

### Community 79 - "test_no_cupy.py"
Cohesion: 0.15
Nodes (8): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_multipole_fit_raises_clear_import_error_without_cupy(), test_package_imports_without_cupy()

### Community 80 - "Writers and materialization"
Cohesion: 0.29
Nodes (7): `materialize_potential(*, center=None, interp_linear=True, gpu=False)`, `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`, `to_coef_string(t=None) -> str`, `to_coef_strings() -> list[str]`, `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`, `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`, Writers and materialization

### Community 81 - "_dpsi_table"
Cohesion: 0.12
Nodes (8): _AgamaTimeSpline, _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 82 - "_orbit_kernel.cu"
Cohesion: 0.35
Nodes (9): orb_bound(), orb_finite(), orb_knot(), orb_rotate(), orb_run(), orb_store(), orb_tfind(), orbit_dop853() (+1 more)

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

### Community 88 - "_orbit_host.py"
Cohesion: 0.13
Nodes (8): _build(), _cache_dir(), _flags(), launch(), library(), orbit(), _sha(), _kernel_source()

### Community 89 - "run_nbody_gpu"
Cohesion: 0.20
Nodes (10): Example: basic self-gravity, Example: resume from crash, Example: with external potential, GPU memory management, Integration scheme, Parameters, Raises, Returns (+2 more)

### Community 91 - "_stack_cylspl"
Cohesion: 0.28
Nodes (5): _check_presence(), _check_stackable(), _describe_grid_mismatch(), _stack_cylspl(), _stack_mult()

### Community 92 - "ThrustCachingAllocator"
Cohesion: 0.25
Nodes (3): ThrustCachingAllocator, allocated, free_blocks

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

### Community 97 - "compute_nbody_forces_gpu"
Cohesion: 0.08
Nodes (17): compute_nbody_forces_gpu(), generate_plummer(), rel_err_stats(), test_accuracy_vs_n(), test_angular_momentum_conservation(), test_forces_inward(), test_momentum_conservation(), test_offset_invariance() (+9 more)

### Community 98 - "index.md"
Cohesion: 0.23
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

### Community 106 - "nbody_streams/__init__.py"
Cohesion: 0.06
Nodes (26): direct_source(), _choose_split(), _compute_forces_cpu(), compute_nbody_forces_cpu(), compute_nbody_potential_cpu(), compute_nbody_potential_gpu(), _compute_potential_cpu(), _direct_forces_gpu_soa() (+18 more)

### Community 107 - "test_phase3_cylspline.py"
Cohesion: 0.07
Nodes (27): _read_accel_table(), UniformAccelerationGPU, _build_spheroid_direct(), _has_time_table(), PotentialGPU(), test_uniform_acceleration_float32(), _acc_table(), _acc_table_jumpy() (+19 more)

### Community 110 - "create_particle_spray_stream"
Cohesion: 0.09
Nodes (8): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), create_particle_spray_stream(), _get_jacobi_rad_vel_mtx(), pot_host(), run(), TestCreateParticleSprayStream, TestICGenerators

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

### Community 116 - "_backend.py"
Cohesion: 0.12
Nodes (10): _agama_orbit(), _compute_vel_disp_from_Potential(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles(), _get_prog_GalaxyModel(), _integrate_orbit_with_dynamical_friction(), equations_of_motion() (+2 more)

### Community 117 - "parametrize"
Cohesion: 0.22
Nodes (5): test_force_derivatives(), test_perturbed_stream_matches_cpu(), test_perturber_potential(), test_progenitor_potential(), test_single_orbits_fall_back_to_the_gpu()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 119 - "_MissingKernel"
Cohesion: 0.15
Nodes (4): _error(), _MissingCuPy, _deferred(), _MissingKernel

### Community 120 - "read_rotation"
Cohesion: 0.29
Nodes (5): read_rotation(), test_read_rotation_ignores_the_optional_comment(), test_read_rotation_rejects_a_short_file(), test_read_rotation_spl_flag_picks_the_other_file(), _write_coords()

### Community 122 - "_orbit.py"
Cohesion: 0.16
Nodes (8): require_cupy(), _launch(), _n_threads(), orbit(), _orbit_impl(), _probe(), _get_cylspl_module(), _get_module()

### Community 123 - "_fit_cylspline.py"
Cohesion: 0.10
Nodes (15): _deflate(), _harmonic_weights_reference(), _hypergeom_m(), _hypergeom_single(), _legendre_q(), _legendre_tables(), _mirror_grid(), _node_sums_gpu() (+7 more)

### Community 124 - "run_nbody_gpu"
Cohesion: 0.18
Nodes (11): Constants, Contents, Example: direct method with specific kernel, Example: tree method, make_plummer_sphere, Method selection guidance, `nbody_streams.run`, Parameters (+3 more)

### Community 125 - "test_multi_species.py"
Cohesion: 0.08
Nodes (11): _save_snapshot(), Species, _split_by_species(), _validate_species(), _random_xv(), TestParticleReaderMultiSpecies, TestRunSimulationValidation, TestSmartSnapshotIO (+3 more)

### Community 126 - "run_simulation"
Cohesion: 0.30
Nodes (6): _cluster(), _host(), _internal(), _run(), test_direct_precision_and_host_precision(), test_tree_ignores_precision_and_takes_a_float32_host()

### Community 128 - "BuildCounters"
Cohesion: 0.29
Nodes (7): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow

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

### Community 178 - "_build_multipole_data"
Cohesion: 0.25
Nodes (5): _resample_quintic(), _resample_size(), _solve_quintic_d2(), Non-uniform grid resampling, test_resampling_reproduces_the_spline()

### Community 197 - "fit_cylspline_gpu"
Cohesion: 0.13
Nodes (11): _azimuthal_indices(), fit_cylspline_gpu(), radius_of_rank(), run_classify(), _get_fit_module(), _grid_extent(), _output_symmetry(), _has() (+3 more)

### Community 198 - "os"
Cohesion: 0.05
Nodes (39): _agama(), cache_dir(), control(), describe(), eps_array(), exact(), sample_system(), tree_rules_available() (+31 more)

### Community 200 - "OrbSys"
Cohesion: 0.23
Nodes (9): orb_acc(), orb_eval6(), orb_init_step(), OrbSys, C, naf, neval, noise (+1 more)

### Community 201 - "_find_asymptote"
Cohesion: 0.15
Nodes (4): _find_asymptote(), _find_root(), _potential_from_density(), _SplineApproxFit

### Community 203 - "OrbDOP853"
Cohesion: 0.17
Nodes (10): OrbDOP853, accRel, h, k1, nbad, next, prev, preverr (+2 more)

### Community 205 - "load_fire_pot"
Cohesion: 0.12
Nodes (8): _add_negative_m(), create_fire_evolving_ini(), load_fire_pot(), _prepare_cylspl(), _prepare_mult(), read_snapshot_times(), test_zeroed_does_not_share_times_with_parent(), test_zeroed_mult_with_time_axis_zeroes_every_time()

### Community 207 - "test_multipole_precision.py"
Cohesion: 0.16
Nodes (11): _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64(), test_ini_components_get_precision(), test_invalid_precision(), test_load_agama_potential_precision() (+3 more)

### Community 208 - "Empirical radial profiles"
Cohesion: 0.33
Nodes (6): `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles, `empirical_velocity_anisotropy_profile`, `empirical_velocity_dispersion_profile`, `empirical_velocity_rms_profile`

### Community 209 - "_Basis"
Cohesion: 0.19
Nodes (3): _Basis, _basis_for(), _gl()

### Community 210 - "OrbFrame"
Cohesion: 0.25
Nodes (8): OrbFrame, alpha, cur, end, first, M, w, x

### Community 212 - "cpu_launches"
Cohesion: 0.33
Nodes (3): cpu_launches(), host_cpu(), host_gpu()

### Community 215 - "test_fit_cylspline.py"
Cohesion: 0.11
Nodes (26): _agama_fit(), _bad_inputs(), _bar(), _disk(), _gpu_fit(), _node_error(), _report(), _sample() (+18 more)

### Community 216 - "nbody_io.py"
Cohesion: 0.09
Nodes (7): _compact_per_particle(), _is_uniform(), _make_times_ns(), ParticleReader, _worker_write_shared(), _worker_write_shared_multi(), TestIsUniform

### Community 217 - "_cylspline_fit_kernel.cu"
Cohesion: 0.48
Nodes (5): cfit_hypergeom(), cfit_hypergeom_f(), cfit_nodes(), cfit_pack(), real

### Community 218 - "_CoefTimeAxisMixin"
Cohesion: 0.08
Nodes (11): _as_times(), test_cylsp_getitem_matches_snapshot(), test_cylsp_snapshot_reproduces_input_exactly(), test_cylsp_string_round_trip_per_snapshot_of_series(), test_cylsp_string_round_trip_timeless(), test_radial_power_missing_l_no_time_axis(), test_radial_power_missing_l_with_time_axis(), test_radial_power_shape_no_time_axis() (+3 more)

### Community 219 - ".static"
Cohesion: 0.33
Nodes (3): test_unit_conversion_divides_by_k_squared(), test_repr_round_trips(), test_static_background_is_degenerate()

### Community 220 - "numpy"
Cohesion: 0.08
Nodes (16): _agama_mass_unit(), _bspl_derivs(), _bspl_values(), _choose_grid_radii(), _denom(), _find_min(), _fold_natural(), _get_fit_module() (+8 more)

### Community 221 - "test_particle_sums_match_numpy"
Cohesion: 0.33
Nodes (3): _reference_basis(), _reference_harmonics(), test_particle_sums_match_numpy()

### Community 222 - "CylSplineCoefs"
Cohesion: 0.18
Nodes (10): CylSplineCoefs, cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base(), cylsp_series(), cylsp_snaps(), _scale_cylsp() (+2 more)

### Community 223 - "double_power_law_density"
Cohesion: 0.47
Nodes (5): double_power_law_density(), _base(), _integrand(), rho(), objective()

### Community 224 - "test_cylspline_precision.py"
Cohesion: 0.43
Nodes (6): _pts(), _rel(), test_hessian_and_density_stay_float64(), test_pointwise(), test_routing(), test_tidal_difference()

### Community 227 - "_Tables"
Cohesion: 0.15
Nodes (4): _analytic_classes(), _analytic_source(), host_array(), _Tables

### Community 236 - "_parallel_h5.py"
Cohesion: 0.04
Nodes (14): _Dataset, _default_workers(), _File, gizmo_parallel_read(), _Group, _H5py, _Pool, read_hdf5_parallel() (+6 more)

### Community 241 - "AGAMA_GPU — Development Notes"
Cohesion: 0.29
Nodes (6): AGAMA_GPU — Development Notes, Architecture decisions, File layout, Numerical precision, Performance, Project overview

### Community 273 - "_parse_symmetry"
Cohesion: 0.40
Nodes (3): _parse_symmetry(), _reference(), test_azimuthal_indices()

### Community 290 - "Reading API"
Cohesion: 0.67
Nodes (3): `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`, `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`, Reading API

### Community 293 - "timing_sweep.py"
Cohesion: 0.29
Nodes (6): Colours (theme-proof), Construction, Coordinates, Files, History, nbody_streams logo spec

### Community 294 - "_agama_nodes"
Cohesion: 0.16
Nodes (8): _agama_nodes(), _assert_same_fit(), _inner(), test_default_parameters_are_agamas(), test_float32_is_double_when_there_are_no_harmonics(), test_massless_particles_are_ignored(), test_one_particle_with_an_explicit_grid(), test_particles_outside_the_grid_are_ignored()

### Community 296 - "_potential.py"
Cohesion: 0.04
Nodes (35): DehnenSphericalPotentialGPU, DiskAnsatzPotentialGPU, HernquistPotentialGPU, IsochronePotentialGPU, LogHaloPotentialGPU, _make_kernels(), MiyamotoNagaiPotentialGPU, NFWPotentialGPU (+27 more)

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.06
Nodes (31): Backend dispatch table, Backend-specific kwargs, Contents, Definition, Dynamical friction kwargs, Example, Example: GPU tree backend, Example: multi-species dark matter + stars (+23 more)

## Knowledge Gaps
- **290 isolated node(s):** `accRel`, `d4`, `d5`, `h`, `j1` (+285 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1843 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **140 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.122) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `accRel`, `d4`, `d5` to the rest of the system?**
  _290 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.060764587525150904 - nodes in this community are weakly interconnected._
- **Why does `get_observed_stream_coords()` connect `__init__.py` to `numpy`, `plots.py`, `generate_stream_coords`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `tree_gravity_gpu()` (e.g. with `tree_rules_available()` and `.cell_softening()`) actually correct?**
  _`tree_gravity_gpu()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `.dark` be split into smaller, more focused modules?**
  _Cohesion score 0.12 - nodes in this community are weakly interconnected._