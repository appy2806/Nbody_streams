# Graph Report - Nbody_streams  (2026-12-21)

## Corpus Check
- 170 files · ~328,266 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 28 file(s) not represented in the graph (top: .ipynb 11, (none) 6, .ini 4)

## Summary
- 4140 nodes · 9073 edges · 284 communities (141 shown, 143 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 452 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5fe2fa69`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _make_ic
- .dark
- sph_kernels.py
- _potential.py
- _nfw_potential
- run_nbody_cpu
- _CPUBackend
- `nbody_streams.viz` — Visualization
- convert_coords
- numpy
- numpy
- _find_cudart
- .scale_factor
- generate_stream_coords
- test_orbit_host.py
- tree_gravity_gpu
- CylSplineCoefs dataclass
- test_precision_edges.py
- test_phase2_analytic.py
- _build_single
- _AnalyticBase
- buildTree.cu
- test_newtons_third_law.py
- run_nbody_gpu_tree
- test_zero_pruning.py
- test_fit_multipole.py
- `nbody_streams.utils` — Analysis Utilities
- fit_dehnen_profile
- ndarray
- load_agama_evolving_potential
- create_evolving_ini
- Treecode.h
- Treecode
- kpc km/s Msun unit system
- create_snapshot_dict
- test_direct_split.py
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
- subprocess
- _random_xv
- test_multipole_nonuniform.py
- r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I
- test_fast_sims_gpu.py
- test_multipole_edges.py
- treewalk_warp
- treeGPU_interface.cu
- run_nbody_gpu_tree
- Species
- cuda_mem
- Generate num_pts points on a sphere using the Fibonacci spiral.      Points are
- Implementation internals
- _coefs.py
- computeMultipoles.cu
- PotentialGPU
- test_external_force.py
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
- test_nan_guard.py
- vec<4,float>
- plot_density
- math
- test_no_cupy.py
- Writers and materialization
- _dpsi_table
- test_phase1_multipole.py
- GPU potential evaluation (PotentialGPU)
- FIRE helpers
- Dynamical friction
- cuda_primitives.h
- Quick-start workflow
- _orbit_host.py
- load_agama_potential
- TestBoundCenterPhi
- .G
- UniformAccelerationGPU
- Quadrupole
- vector3
- Loading Agama potentials
- OrbDesc
- tree_gravity_gpu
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
- RotatingPotentialGPU
- GroupData
- _MissingKernel
- _isothermal_potential
- Chandrasekhar dynamical friction
- _orbit.py
- _fit_cylspline.py
- run_nbody_gpu
- test_multi_species.py
- run_simulation
- Chandrasekhar dynamical friction
- run_simulation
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
- subprocess
- ._write_old_format
- OrbSys
- _SplineApproxFit
- ScaledPotentialGPU
- OrbDOP853
- _LogDensityFit
- read_snapshot_times
- _shrinking_sphere_com
- test_multipole_precision.py
- TestLoadPotentialGPU
- _Basis
- OrbFrame
- _StepWatchdog
- CylCell
- .test_fallback_gives_reasonable_sigma
- _GPUPotBase
- test_fit_cylspline.py
- ParticleReader
- _cylspline_fit_kernel.cu
- _CoefTimeAxisMixin
- _AgamaTimeSpline
- numpy
- .snapshot
- .zeroed
- .extract_orbits
- test_cylspline_precision.py
- test_phase2_analytic.py
- fresh
- _Tables
- splines
- _shared_tables
- workdir
- test_agama_mass_unit
- built
- test_parallel_h5.py
- _parallel_h5.py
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
- test_fit_cylspline.py
- _analytic_potentials.py
- __init__.py
- Species dataclass

## God Nodes (most connected - your core abstractions)
1. `PotentialGPU()` - 129 edges
2. `Treecode` - 77 edges
3. `MultipolePotentialGPU` - 63 edges
4. `tree_gravity_gpu()` - 61 edges
5. `read_coefs()` - 60 edges
6. `Species` - 58 edges
7. `fit_cylspline_gpu()` - 41 edges
8. `load_agama_potential()` - 41 edges
9. `run_nbody_gpu_tree()` - 41 edges
10. `SpheroidPotentialGPU` - 39 edges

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

## Communities (284 total, 143 thin omitted)

### Community 0 - "_make_ic"
Cohesion: 0.08
Nodes (13): _com(), _ke(), _make_ic(), _pe(), _run_new_api(), _run_old_api(), _spline_pe(), TestConservationNewAPI (+5 more)

### Community 1 - ".dark"
Cohesion: 0.12
Nodes (4): _plummer_like(), TestDebugEnergy, TestOldAPIBackwardCompat, TestRunSimulationCPU

### Community 2 - "sph_kernels.py"
Cohesion: 0.11
Nodes (11): _argsort_morton_2d(), _cubic_spline_2d_gpu(), _cubic_spline_2d_scalar(), _get_smoothing_lengths_cpu(), _get_smoothing_lengths_gpu(), render_cpu(), render_gpu(), _sph_splat_cpu_kernel() (+3 more)

### Community 3 - "_potential.py"
Cohesion: 0.08
Nodes (17): _build_dehnen_gpu(), _build_disk_gpu(), _build_king_gpu(), _build_spheroid_gpu(), _coerce(), _get_analytic_map(), _get_cylspl_kernel(), _get_cylspl_module() (+9 more)

### Community 5 - "run_nbody_cpu"
Cohesion: 0.12
Nodes (14): _compute_accelerations_cpu(), _compute_accelerations_tree(), make_plummer_sphere(), place_on_orbit(), run_nbody_cpu(), _ic(), _run(), test_continue_run_matches_straight_run() (+6 more)

### Community 7 - "`nbody_streams.viz` — Visualization"
Cohesion: 0.22
Nodes (9): `get_smoothing_lengths`, Morton Z-curve sort note, `nbody_streams.viz` — Visualization, `plot_density`, `plot_mollweide`, `plot_stream_evolution`, `plot_stream_sky`, `render_cpu` and `render_gpu` (+1 more)

### Community 8 - "convert_coords"
Cohesion: 0.17
Nodes (3): convert_coords(), _random_positions(), TestConvertCoords

### Community 9 - "numpy"
Cohesion: 0.04
Nodes (49): _calculate_particle_distances_sq(), _calculate_Rsphall_and_extract(), compute_iterative_boundness(), _compute_weighted_structure_tensor(), _density_peak_center(), double_power_law_density(), _base(), _integrand() (+41 more)

### Community 10 - "numpy"
Cohesion: 0.09
Nodes (38): _agama(), _agama_sampled(), _analytic_snapshots(), _dx(), _evolving_files(), _host_pair(), _ics(), _piecewise() (+30 more)

### Community 12 - ".scale_factor"
Cohesion: 0.14
Nodes (6): test_hubble_term_scales_with_a_h(), test_table_matches_the_closed_form(), test_a_double_dot_matches_finite_difference(), test_exactly_one_argument_is_enforced(), test_hubble_parameter_is_adot_over_a(), test_redshift_matches_scale_factor()

### Community 13 - "generate_stream_coords"
Cohesion: 0.26
Nodes (4): generate_stream_coords(), _build_R_s(), _cost(), TestGenerateStreamCoords

### Community 14 - "test_orbit_host.py"
Cohesion: 0.14
Nodes (15): _evolving(), _both(), _check_fields(), _check_orbits(), test_host_composite_of_many(), test_host_copies_follow_their_arrays(), test_host_evolving(), test_host_expansions() (+7 more)

### Community 15 - "tree_gravity_gpu"
Cohesion: 0.18
Nodes (13): euler_matrix(), _pair(), _pts(), _rel(), test_all_modifiers_one_call_vs_agama(), test_dict_component(), test_euler_matrix_matches_agama(), test_forcederiv_vs_agama() (+5 more)

### Community 17 - "test_precision_edges.py"
Cohesion: 0.10
Nodes (23): _agama_fields(), analytic(), _comoving_host(), cyl(), _fd_deriv(), _fields(), multipoles(), _points() (+15 more)

### Community 18 - "test_phase2_analytic.py"
Cohesion: 0.09
Nodes (21): _build_spheroid_direct(), SpheroidPotentialGPU, _rel(), test_composes_with_rotation(), test_density_norm_table(), test_float32_close_to_float64(), test_float32_via_potentialgpu(), test_force_is_smooth_through_a_knot() (+13 more)

### Community 19 - "_build_single"
Cohesion: 0.23
Nodes (3): _build_single(), _rotate_sym6(), _RotatedBase

### Community 20 - "_AnalyticBase"
Cohesion: 0.20
Nodes (4): _AnalyticBase, AnalyticPotentialGPU(), _prep_xyz(), _squeeze()

### Community 21 - "buildTree.cu"
Cohesion: 0.08
Nodes (16): BuildCounters, nbodies_leaf, ncells, nleaves, nlevels, nnodes, overflow, compute_level_begIdx() (+8 more)

### Community 22 - "test_newtons_third_law.py"
Cohesion: 0.13
Nodes (19): refine_times(), spline_resample_coefs(), test_agama_spline_matches_scipy_natural_not_the_scipy_default(), test_cylsp_phi_only_resample_keeps_derivatives_none(), test_cylsp_resample_preserves_nodes_exactly(), test_mult_resample_preserves_nodes_exactly(), test_refine_times_factor(), test_refine_times_handles_uneven_spacing() (+11 more)

### Community 23 - "run_nbody_gpu_tree"
Cohesion: 0.08
Nodes (10): Benchmarks, get_memory_fraction(), set_memory_fraction(), run_nbody_gpu_tree(), test_integrator_galilean_invariance(), _plummer_ic(), _read_schedule(), _run_both() (+2 more)

### Community 24 - "test_zero_pruning.py"
Cohesion: 0.36
Nodes (5): make_axisym(), make_halo(), test_correctness(), test_speedup(), timeit()

### Community 25 - "test_fit_multipole.py"
Cohesion: 0.09
Nodes (33): fit_multipole_gpu(), _agama_lambdas(), _bad_inputs(), _directions(), _errors(), _fit(), _force_error(), _halo() (+25 more)

### Community 26 - "`nbody_streams.utils` — Analysis Utilities"
Cohesion: 0.07
Nodes (30): Centre finding, `comoving_to_physical` / `physical_to_comoving`, `compute_iterative_boundness` (deprecated), Cosmology and the comoving frame, Density-profile fitting, `empirical_circular_velocity_profile`, `empirical_density_profile`, Empirical radial profiles (+22 more)

### Community 28 - "ndarray"
Cohesion: 0.08
Nodes (14): _clamped_left_cubic_deriv_batch(), CompositePotentialGPU, _natural_cubic_deriv_batch(), _regularize_deriv(), _rot_z(), _setup_cubic2d_nodes(), _setup_cubic2d_nodes_batch(), along_R() (+6 more)

### Community 31 - "Treecode.h"
Cohesion: 0.08
Nodes (10): Treecode<real_t>::computeForces(), Treecode<real_t>::computeMultipoles(), groupByBeg, __device__, Treecode<real_t>::makeGroups(), rtc(), kernelSuccess(), ThrustCachingAllocator (+2 more)

### Community 32 - "Treecode"
Cohesion: 0.03
Nodes (53): Treecode, build_max_work, BUILD_PENDING_WORK_BYTES, cell_max, d_build_octCounter, d_build_octCounterN, d_build_workCount, d_build_workQueue (+45 more)

### Community 35 - "test_direct_split.py"
Cohesion: 0.17
Nodes (11): direct_source(), _choose_split(), _get_kernel(), _split_launch_info(), _eval(), _system(), test_auto_split_large_n_is_unsplit(), test_auto_split_rule() (+3 more)

### Community 36 - "test_coords.py"
Cohesion: 0.12
Nodes (7): convert_to_vel_los(), _mock_stream(), test_optimizer_reduces_phi2_objective(), test_progenitor_pinned_for_multiple_streams(), test_progenitor_pinned_to_frame_origin(), test_stream_frame_rotation_is_orthonormal(), TestConvertToVelLos

### Community 37 - "_isothermal_potential"
Cohesion: 0.14
Nodes (3): compute_sigma_r(), _jeans_sigma_r(), TestComputeSigmaR

### Community 38 - "pytest"
Cohesion: 0.05
Nodes (64): CylSplineCoefs, read_coefs(), stack_coefs(), test_read_coefs_dispatches_to_the_section_aware_parser(), cylsp3_base(), cylsp3_series(), cylsp3_snaps(), cylsp_base() (+56 more)

### Community 40 - "`nbody_streams.agama_helper`"
Cohesion: 0.14
Nodes (14): Center parameter, Contents, `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`, `fit_potential(snap, nsnap, *, sym="n", lmax=4, rmax_sel=300.0, rmax_exp=None, file_ext="", save_dir="potential/", halo=None, kind="both", center=None, rotation=None, verbose=True, subsample_factor=1, cold_temp_log10_thresh=4.5) -> dict[str, list[str]]`, Full example: MW potential pipeline, Gotchas, HDF5 I/O, `nbody_streams.agama_helper` (+6 more)

### Community 41 - "Changelog"
Cohesion: 0.04
Nodes (45): [1.0.0] - 2025-XX-XX, [1.1.0] - 2026-02-08, [1.2.0] - 2026-02-14, [1.3.0] - 2026-02-24, [2.0.0] - 2026-02-28, [2.1.0] - 2026-03-07, [2.2.0] - 2026-03-24, [2.3.0] - 2026-05-12 (+37 more)

### Community 42 - "_fire.py"
Cohesion: 0.08
Nodes (24): center_acceleration(), center_acceleration_table(), read_center_splines(), read_rotation(), _spline_block(), write_center_acceleration(), write_center_splines(), test_center_acceleration_force_matches_the_table() (+16 more)

### Community 43 - "run_restricted_nbody"
Cohesion: 0.15
Nodes (4): _history_at(), run_restricted_nbody(), _to_host(), TestRunRestrictedNbody

### Community 44 - "AGAMA_GPU"
Cohesion: 0.09
Nodes (14): MultipoleCoefs, read_mult_coefs(), _filter_fn(), Coefficient objects — one snapshot or a whole time series, Fitting a Multipole on the GPU - `fit_multipole_gpu`, Known gotchas, Manipulating, Materialising and writing (+6 more)

### Community 45 - "read_cylspl_coefs"
Cohesion: 0.08
Nodes (19): _add_negative_m(), read_cylspl_coefs(), load_fire_pot(), _prepare_cylspl(), _prepare_mult(), test_agama_reload_matches_the_source_file(), test_derivative_sections_are_omitted_when_absent(), test_mismatched_derivative_section_raises() (+11 more)

### Community 46 - "subprocess"
Cohesion: 0.10
Nodes (8): test_fit_potential_gpu_does_not_need_agama(), main(), overflow_results(), _run_child(), test_overflow_note_when_verbose(), small_n_results(), build_py_with_tree, _build_tree_library()

### Community 47 - "_random_xv"
Cohesion: 0.10
Nodes (24): accumulate(), direct_sum(), reduce_split(), ReduceAcc, ReduceAcc<float, true>, Tile, Tile<float, true>, __forceinline__ (+16 more)

### Community 48 - "test_multipole_nonuniform.py"
Cohesion: 0.08
Nodes (13): _get_kernel(), MultipolePotentialGPU, _grid(), _king(), _points(), test_float32_on_a_resampled_grid(), test_irregular_grid_with_harmonics(), test_king_inside_the_first_node() (+5 more)

### Community 49 - "r"""Fit a spheroid (Zhao / generalised double-power-law) density profile.      I"
Cohesion: 0.06
Nodes (32): countAtRootNode(), Box, centre, __device__, hsize, __forceinline__ Box<T> ChildBox(), __forceinline__ int Particle4<double>::get_idx(), __forceinline__ int Particle4<double>::get_oct() (+24 more)

### Community 50 - "test_fast_sims_gpu.py"
Cohesion: 0.07
Nodes (33): cpu_launches(), _dwarf(), _dx(), host_cpu(), host_gpu(), _radii(), _rnb(), _spray() (+25 more)

### Community 51 - "test_multipole_edges.py"
Cohesion: 0.15
Nodes (15): _asymptotes(), _central_coefs(), _power_law_coefs(), _direct_sum(), _points(), _regions(), test_central_fit_of_a_cored_and_a_cusped_profile(), test_float32_keeps_its_accuracy_in_every_region() (+7 more)

### Community 52 - "treewalk_warp"
Cohesion: 0.20
Nodes (10): approxAcc(), directAcc(), __forceinline__ typename vec<4,real_t>::type add_acc(), ringAddr(), split_node_grav_impbh(), treewalk(), treewalk_warp(), GroupData (+2 more)

### Community 53 - "treeGPU_interface.cu"
Cohesion: 0.13
Nodes (25): check_particle4(), k_extract_unsorted(), k_load_pos_mass(), k_load_pos_mass_eps(), real_t, Res, w, x (+17 more)

### Community 54 - "run_nbody_gpu_tree"
Cohesion: 0.07
Nodes (19): _max_n(), TreeGPU, _self_gravity(), _hernquist(), _rel_err(), test_coincident_particles(), test_massless_tracers_finite_and_accurate(), test_nonpositive_softening_raises() (+11 more)

### Community 55 - "Species"
Cohesion: 0.03
Nodes (28): _particle_masses(), _compact_per_particle(), _expand_per_particle(), _IOClock, _is_uniform(), _load_restart(), _save_restart(), _save_snapshot() (+20 more)

### Community 56 - "cuda_mem"
Cohesion: 0.08
Nodes (11): cuda_mem, ~cuda_mem(), n, ptr, host_mem, ~host_mem(), n, ptr (+3 more)

### Community 57 - "Generate num_pts points on a sphere using the Fibonacci spiral.      Points are"
Cohesion: 0.11
Nodes (14): _aH(), comoving_to_physical(), FlatLCDM, physical_to_comoving(), test_fit_recovers_parameters(), test_fit_rejects_bad_input(), test_hubble_flow_sign(), test_present_day_age_is_sensible() (+6 more)

### Community 58 - "Implementation internals"
Cohesion: 0.08
Nodes (25): Availability flag, Build system details, Building the shared library, ctypes interface (`_force.py`), `cuda_alive`, Data structures, `G_DEFAULT`, GPU memory layout (+17 more)

### Community 59 - "_coefs.py"
Cohesion: 0.08
Nodes (19): _as_existing_path(), _check_presence(), _check_stackable(), _describe_grid_mismatch(), generate_lmax_pairs(), _is_source_sequence(), _read_auto_snapshot(), _read_cylspl_snapshot() (+11 more)

### Community 60 - "computeMultipoles.cu"
Cohesion: 0.20
Nodes (11): buildOctreeHost(), collect_leaves(), shuffle_cells(), sortLeafParticles(), Treecode<real_t>::buildTree(), nodeMultipoles(), cellGroups(), CellData (+3 more)

### Community 61 - "PotentialGPU"
Cohesion: 0.06
Nodes (11): _has_time_table(), PotentialGPU(), _pts(), _rel_force(), _rel_phi(), TestDiskGPUAccuracy, TestKingGPUAccuracy, TestMultiSectionINI (+3 more)

### Community 62 - "test_external_force.py"
Cohesion: 0.08
Nodes (16): ExternalPotential, _HostForce, _is_gpu_potential(), _takes_time(), Host, _in_place(), _run(), Static (+8 more)

### Community 63 - "Particle4"
Cohesion: 0.11
Nodes (8): finalizeParticles(), addMonopole(), addQuadrupole(), leafMultipoles(), storeCell(), Particle4, __device__, packed_data

### Community 64 - "test_analytic_precision.py"
Cohesion: 0.12
Nodes (12): NFWPotentialGPU, _nfw_exact(), _rel(), test_dehnen_and_isochrone_large_radius(), test_disk_near_midplane(), test_float32_close_to_float64(), test_force_and_deriv_signs(), test_invalid_precision() (+4 more)

### Community 65 - "_find_cudart"
Cohesion: 0.10
Nodes (18): clusters(), fmt(), galaxy(), galaxy_svg(), mark(), path_points(), rdp(), rdp_closed() (+10 more)

### Community 66 - ".alloc"
Cohesion: 0.18
Nodes (11): Coefficient time axis, `column(l, m) -> int`  (Multipole only), `copy() -> MultipoleCoefs \| CylSplineCoefs`, Introspection properties, Methods (both classes unless noted), Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`, `radial_power` / `total_power` with a time axis, `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`) (+3 more)

### Community 67 - "make_df_force_extra"
Cohesion: 0.15
Nodes (3): make_df_force_extra(), _nfw_potential(), TestMakeDfForceExtra

### Community 68 - "ScaledPotentialGPU"
Cohesion: 0.17
Nodes (6): crossover(), load(), main(), _close_figures(), orbit_data(), random_particles()

### Community 69 - "CylSplinePotentialGPU"
Cohesion: 0.12
Nodes (10): CylSplinePotentialGPU, _prep_xyz(), _pts(), _rel_deriv(), _rel_force(), _rel_phi(), test_accuracy(), test_mmax_sweep() (+2 more)

### Community 70 - "test_cylspline_agama.py"
Cohesion: 0.13
Nodes (16): _asympt_geometry(), _build_cylspline_data(), _determine_asympt_cylspline(), _sph_harm_agama_vect(), _extra_terms(), _region(), _rel(), test_axis_is_limit_along_x() (+8 more)

### Community 71 - "warnings"
Cohesion: 0.18
Nodes (7): _is_gpu_potential(), _force_extra(), _sigma_scalar(), _get_sigma(), _sigma_local_circular(), _to_numpy(), TestToNumpy

### Community 72 - "transforms.py"
Cohesion: 0.17
Nodes (10): _as_3vec(), _cart_to_cyl(), _cart_to_sph(), _cyl_to_cart(), _cyl_to_sph(), _propagate_nans(), _rotation_cart_to_cyl(), _rotation_cart_to_sph() (+2 more)

### Community 74 - "agama"
Cohesion: 0.21
Nodes (15): _as_agama_scale(), _pts(), _rel(), _scale_ampl_table(), _scale_table(), test_center_hermite_seven_column(), test_center_regression_not_a_knot_would_fail(), test_center_spline_matches_agama_spline() (+7 more)

### Community 75 - "test_nan_guard.py"
Cohesion: 0.43
Nodes (5): test_nonfinite_initial_conditions_raise(), test_particles_going_nonfinite_raise(), bad_force(), force(), _xv()

### Community 76 - "vec<4,float>"
Cohesion: 0.22
Nodes (9): Coefficient dataclasses, `CylSplineCoefs`, `MultipoleCoefs`, `radial_power(l, use_quadrature=True) -> ndarray`, `to_coef_string() -> str`, `to_coef_string() -> str`, `total_power(l, use_quadrature=True) -> float`, `zeroed(keep_lm) -> MultipoleCoefs` (+1 more)

### Community 77 - "plot_density"
Cohesion: 0.14
Nodes (3): plot_density(), __init__(), TestPlotDensity

### Community 78 - "math"
Cohesion: 0.18
Nodes (10): _exp(), _fcmp(), _nonuniform_grid(), spacing(), _find_root(), Agreement with Agama, and what limits it, Deliberate differences from Agama, `fit_cylspline_gpu` (CylSpline fit from particles) (+2 more)

### Community 79 - "test_no_cupy.py"
Cohesion: 0.15
Nodes (8): _check(), _run_without_cupy(), test_analytic_potentials_module_imports_without_cupy(), test_cpu_only_helpers_still_work_without_cupy(), test_cupy_flag_matches_reality(), test_gpu_paths_raise_clear_import_error_without_cupy(), test_multipole_fit_raises_clear_import_error_without_cupy(), test_package_imports_without_cupy()

### Community 80 - "Writers and materialization"
Cohesion: 0.29
Nodes (7): `materialize_potential(*, center=None, interp_linear=True, gpu=False)`, `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`, `to_coef_string(t=None) -> str`, `to_coef_strings() -> list[str]`, `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`, `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`, Writers and materialization

### Community 81 - "_dpsi_table"
Cohesion: 0.15
Nodes (7): _dpsi_table(), _gl_nodes(), _int_slope(), _ln_grid_integral(), _mass_integral(), _profile_np(), _time_param()

### Community 82 - "test_phase1_multipole.py"
Cohesion: 0.29
Nodes (11): _make_from_agama(), _make_from_coef_file(), _pts(), _rel_force(), _rel_phi(), _rel_scalar(), run_precomputed_benchmark(), run_speedup_benchmark() (+3 more)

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

### Community 88 - "_orbit_host.py"
Cohesion: 0.16
Nodes (6): _build(), _cache_dir(), _flags(), library(), orbit(), _sha()

### Community 89 - "load_agama_potential"
Cohesion: 0.07
Nodes (26): _detect_expansion_type(), _cleanup_tmp_file(), _extract_int_from_group(), _get_fast_tmp_dir(), read_coef_string(), _resolve_center(), _resolve_coef_string(), write_coef_to_h5() (+18 more)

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
Cohesion: 0.14
Nodes (27): orb_bound(), orb_finite(), orb_knot(), orb_leaf(), orb_pot_eval(), orb_rotate(), orb_run(), orb_spheroid() (+19 more)

### Community 97 - "tree_gravity_gpu"
Cohesion: 0.05
Nodes (43): _coerce_eps(), cuda_alive(), _gpu_ptr(), _ResInteractions, tree_gravity_gpu(), generate_plummer(), rel_err_stats(), test_accuracy_vs_n() (+35 more)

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
Cohesion: 0.23
Nodes (17): bicubic_patch(), binSearch_device(), cyl_hess_to_cart(), cylspl_eval_device(), cylspl_eval_pf(), cylspl_force_kernel(), cylspl_force_kernel_f32(), cylspl_hess_kernel() (+9 more)

### Community 106 - "nbody_streams/__init__.py"
Cohesion: 0.06
Nodes (29): _compute_forces_cpu(), compute_nbody_forces_cpu(), compute_nbody_forces_gpu(), compute_nbody_potential_cpu(), compute_nbody_potential_gpu(), _compute_potential_cpu(), _direct_forces_gpu_soa(), _fused() (+21 more)

### Community 107 - "test_phase3_cylspline.py"
Cohesion: 0.12
Nodes (21): _read_accel_table(), _acc_table(), _acc_table_jumpy(), _pts(), _rel(), test_agama_object_conversion_rejected(), test_bad_shape_rejected(), test_composite_with_nfw() (+13 more)

### Community 110 - "create_particle_spray_stream"
Cohesion: 0.11
Nodes (6): create_ic_particle_spray_chen2025(), create_ic_particle_spray_fardal2015(), create_particle_spray_stream(), _get_jacobi_rad_vel_mtx(), TestCreateParticleSprayStream, TestICGenerators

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
Cohesion: 0.19
Nodes (19): multipole_asym_term(), multipole_density_kernel(), multipole_eval_beyond(), multipole_eval_device(), multipole_eval_impl(), multipole_force_kernel(), multipole_force_kernel_f32(), multipole_hess_kernel() (+11 more)

### Community 116 - "_backend.py"
Cohesion: 0.10
Nodes (10): _is_gpu_potential(), _select_backend(), _agama_orbit(), _create_perturber_potential(), _dynamical_friction_acceleration(), _find_prog_pot_Nparticles(), _get_prog_GalaxyModel(), _integrate_orbit_with_dynamical_friction() (+2 more)

### Community 117 - "RotatingPotentialGPU"
Cohesion: 0.18
Nodes (5): _apply_modifiers(), RotatingPotentialGPU, TiltedPotentialGPU, Modifiers, test_bad_inputs()

### Community 118 - "GroupData"
Cohesion: 0.22
Nodes (8): CUPY_CACHE_DIR, MPLCONFIGDIR, NUMBA_CACHE_DIR, PYTHONDONTWRITEBYTECODE, PYTHONPATH, tillicum_job.sh script, TMPDIR, XDG_CACHE_HOME

### Community 119 - "_MissingKernel"
Cohesion: 0.15
Nodes (4): _error(), _MissingCuPy, _deferred(), _MissingKernel

### Community 120 - "_isothermal_potential"
Cohesion: 0.14
Nodes (3): _isothermal_potential(), TestOrbitDecay, TestSigmaLocalCircular

### Community 122 - "_orbit.py"
Cohesion: 0.12
Nodes (11): require_cupy(), _analytic_classes(), _analytic_source(), _get_module(), launch(), _kernel_source(), _launch(), _n_threads() (+3 more)

### Community 123 - "_fit_cylspline.py"
Cohesion: 0.11
Nodes (14): _deflate(), _harmonic_weights_reference(), _hypergeom_m(), _hypergeom_single(), _legendre_q(), _legendre_tables(), _mirror_grid(), _node_sums_reference() (+6 more)

### Community 124 - "run_nbody_gpu"
Cohesion: 0.10
Nodes (21): Constants, Contents, Example: basic self-gravity, Example: direct method with specific kernel, Example: resume from crash, Example: tree method, Example: with external potential, GPU memory management (+13 more)

### Community 125 - "test_multi_species.py"
Cohesion: 0.13
Nodes (6): _validate_species(), _random_xv(), TestParticleReaderMultiSpecies, TestRunSimulationValidation, TestSmartSnapshotIO, TestValidateSpecies

### Community 126 - "run_simulation"
Cohesion: 0.30
Nodes (6): _cluster(), _host(), _internal(), _run(), test_direct_precision_and_host_precision(), test_tree_ignores_precision_and_takes_a_float32_host()

### Community 128 - "run_simulation"
Cohesion: 0.17
Nodes (12): Backend-specific kwargs, Dynamical friction kwargs, Example: GPU tree backend, Example: multi-species dark matter + stars, Example: single species, Example: with Chandrasekhar dynamical friction, Example: with external Agama potential, Parameters (+4 more)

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
Cohesion: 0.20
Nodes (7): _cpu_build_obj(), _build_multipole_data(), _resample_quintic(), _resample_size(), _solve_quintic_d2(), Non-uniform grid resampling, test_resampling_reproduces_the_spline()

### Community 195 - "TestAgamaOrbitCompat"
Cohesion: 0.12
Nodes (5): equations_of_motion(), pot_host(), TestAgamaOrbitCompat, orbit(), run()

### Community 197 - "fit_cylspline_gpu"
Cohesion: 0.15
Nodes (11): _azimuthal_indices(), fit_cylspline_gpu(), radius_of_rank(), run_classify(), _get_fit_module(), _grid_extent(), _node_sums_gpu(), _output_symmetry() (+3 more)

### Community 198 - "subprocess"
Cohesion: 0.08
Nodes (17): child(), poll(), sample(), used(), main(), device_info(), main(), make_call() (+9 more)

### Community 200 - "OrbSys"
Cohesion: 0.23
Nodes (9): orb_acc(), orb_eval6(), orb_init_step(), OrbSys, C, naf, neval, noise (+1 more)

### Community 203 - "OrbDOP853"
Cohesion: 0.17
Nodes (10): OrbDOP853, accRel, h, k1, nbad, next, prev, preverr (+2 more)

### Community 207 - "test_multipole_precision.py"
Cohesion: 0.23
Nodes (8): _dirs(), pots(), _rel(), test_force_on_axis(), test_hessian_and_density_stay_float64(), test_invalid_precision(), test_pointwise(), test_tidal_difference()

### Community 209 - "_Basis"
Cohesion: 0.13
Nodes (5): _Basis, _basis_for(), _find_asymptote(), _gl(), _potential_from_density()

### Community 210 - "OrbFrame"
Cohesion: 0.25
Nodes (8): OrbFrame, alpha, cur, end, first, M, w, x

### Community 212 - "CylCell"
Cohesion: 0.22
Nodes (9): CylCell, hR, hz, ihR, ihz, tR, tTR, tTz (+1 more)

### Community 213 - ".test_fallback_gives_reasonable_sigma"
Cohesion: 0.20
Nodes (3): _compute_vel_disp_from_Potential(), TestCommonJeansFallback, _bad_df()

### Community 215 - "test_fit_cylspline.py"
Cohesion: 0.13
Nodes (20): _agama_fit(), _agama_nodes(), _gpu_fit(), _inner(), _node_error(), _report(), _sample(), test_default_parameters_are_agamas() (+12 more)

### Community 217 - "_cylspline_fit_kernel.cu"
Cohesion: 0.48
Nodes (5): cfit_hypergeom(), cfit_hypergeom_f(), cfit_nodes(), cfit_pack(), real

### Community 218 - "_CoefTimeAxisMixin"
Cohesion: 0.07
Nodes (11): _as_times(), _check_unique_names(), _CoefTimeAxisMixin, test_cylsp_string_round_trip_per_snapshot_of_series(), test_cylsp_string_round_trip_timeless(), test_radial_power_missing_l_no_time_axis(), test_radial_power_missing_l_with_time_axis(), test_radial_power_shape_no_time_axis() (+3 more)

### Community 220 - "numpy"
Cohesion: 0.07
Nodes (16): _agama_mass_unit(), _bspl_derivs(), _bspl_values(), _choose_grid_radii(), _denom(), _find_min(), _fold_natural(), _get_fit_module() (+8 more)

### Community 224 - "test_cylspline_precision.py"
Cohesion: 0.19
Nodes (9): pots(), pots(), _pts(), _rel(), test_hessian_and_density_stay_float64(), test_invalid_precision(), test_pointwise(), test_routing() (+1 more)

### Community 225 - "test_phase2_analytic.py"
Cohesion: 0.22
Nodes (8): _frel(), GPUTimer, _hess_fd_check(), _pts(), _pts_king(), _rel(), run_comprehensive_benchmark(), test_accuracy()

### Community 229 - "_shared_tables"
Cohesion: 0.50
Nodes (3): _shared_tables(), _track(), _tree_cases()

### Community 233 - "test_parallel_h5.py"
Cohesion: 0.24
Nodes (4): blocks(), plain(), test_identical_to_h5py(), test_names_only_and_single_file()

### Community 236 - "_parallel_h5.py"
Cohesion: 0.06
Nodes (10): _Dataset, _default_workers(), _File, gizmo_parallel_read(), _Group, _H5py, _Pool, read_hdf5_parallel() (+2 more)

### Community 241 - "AGAMA_GPU — Development Notes"
Cohesion: 0.40
Nodes (4): AGAMA_GPU — Development Notes, File layout, Numerical precision, Project overview

### Community 273 - "_parse_symmetry"
Cohesion: 0.40
Nodes (3): _parse_symmetry(), _reference(), test_azimuthal_indices()

### Community 290 - "Reading API"
Cohesion: 0.67
Nodes (3): `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`, `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`, Reading API

### Community 293 - "timing_sweep.py"
Cohesion: 0.29
Nodes (6): Colours (theme-proof), Construction, Coordinates, Files, History, nbody_streams logo spec

### Community 294 - "test_fit_cylspline.py"
Cohesion: 0.10
Nodes (16): _assert_same_fit(), _bad_inputs(), _bar(), _disk(), test_derivatives_against_finite_differences(), test_errors(), test_fit_potential_gpu(), test_float32_is_double_when_there_are_no_harmonics() (+8 more)

### Community 296 - "_analytic_potentials.py"
Cohesion: 0.07
Nodes (10): DehnenSphericalPotentialGPU, DiskAnsatzPotentialGPU, HernquistPotentialGPU, IsochronePotentialGPU, LogHaloPotentialGPU, _make_kernels(), MiyamotoNagaiPotentialGPU, PlummerPotentialGPU (+2 more)

### Community 302 - "__init__.py"
Cohesion: 0.16
Nodes (9): `convert_coords`, `convert_to_vel_los`, Coordinate conventions, `generate_stream_coords`, `get_observed_stream_coords`, `nbody_streams.coords` — Coordinate Transforms, `to_stream_coords`, get_observed_stream_coords() (+1 more)

### Community 308 - "Species dataclass"
Cohesion: 0.11
Nodes (19): Backend dispatch table, Contents, Definition, Example, make_plummer_sphere, Named constructors, `nbody_streams` — main package, Parameters (+11 more)

## Knowledge Gaps
- **289 isolated node(s):** `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PYTHONDONTWRITEBYTECODE` (+284 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1809 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **143 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does ``nbody_streams.coords` — Coordinate Transforms` connect `__init__.py` to `index.md`, `generate_stream_coords`, `convert_vectors`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `PotentialGPU()` (e.g. with `Overview` and `Unified factory  — `PotentialGPU``) actually correct?**
  _`PotentialGPU()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `CUPY_CACHE_DIR`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR` to the rest of the system?**
  _289 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `_make_ic` be split into smaller, more focused modules?**
  _Cohesion score 0.07918552036199095 - nodes in this community are weakly interconnected._
- **Why does `PotentialGPU()` connect `PotentialGPU` to `_potential.py`, `numpy`, `test_orbit_host.py`, `tree_gravity_gpu`, `test_precision_edges.py`, `test_phase2_analytic.py`, `_build_single`, `test_newtons_third_law.py`, `ndarray`, `_fire.py`, `test_multipole_nonuniform.py`, `test_fast_sims_gpu.py`, `test_multipole_edges.py`, `test_external_force.py`, `test_analytic_precision.py`, `_GPUBackend`, `CylSplinePotentialGPU`, `agama`, `ScaledPotentialGPU`, `math`, `test_multipole_precision.py`, `load_agama_potential`, `test_cylspline_precision.py`, `test_phase2_analytic.py`, `_shared_tables`, `nbody_streams/__init__.py`, `test_phase3_cylspline.py`, `_backend.py`, `RotatingPotentialGPU`, `run_simulation`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `MultipolePotentialGPU` (e.g. with `load_agama_evolving_potential()` and `Multipole BFE — `MultipolePotentialGPU``) actually correct?**
  _`MultipolePotentialGPU` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Should `.dark` be split into smaller, more focused modules?**
  _Cohesion score 0.12 - nodes in this community are weakly interconnected._