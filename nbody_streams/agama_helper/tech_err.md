# AGAMA_GPU — Development Notes

## Project overview
GPU-accelerated Agama multipole BFE potential evaluation.
- `gpu_potential.py` — Python wrapper + kernel compiler + factory `PotentialGPU`
- `_multipole_potential_kernel.cu` — CUDA kernels (potential, force, density, hessian)
- `_analytic_potentials.py` — fused CuPy kernels for analytic types

## Numerical precision

Comparing GPU to Agama CPU at the same points:
- **lmax <= 2** (Agama sums the harmonics too, `MultipoleInterp1d`): potential ~1e-12, force ~1e-10, on the grid, inside the first node and beyond the last.
- **lmax > 2, on the grid**: potential 4e-9 typical (6e-6 at most), force 1e-6 typical (3e-5 typical and 2e-4 at most in the first radial segment of the m12i halo). Agama interpolates `sum_l Phi_lm(r) P_lm(theta)` in (ln r, theta) with 2-D quintic splines there (`MultipoleInterp2d`); the GPU sums the harmonics. At the radial nodes the GPU equals the plain harmonic sum to 1e-13 and Agama differs from it by 1e-7 typical, 7e-6 at most (force).
- **lmax > 2, beyond the grid**: force ~1e-15, ~1e-12 inside the first node (both are `PowerLawMultipole`).

An earlier version of this note put the l>0 difference down to cancellation in the log-scaled derivative. That was wrong: see the list of fixed defects under "Accuracy" in docs/agama_helper.md (asymptote fit, harmonics dropped beyond the grid, the constant 2 sqrt(2 pi)).

**Hessian**: self-consistent with GPU's own force to ~1e-8 (FD truncation limited).

**Disk composite** (DiskAnsatz + Multipole lmax=32): phi 6e-9 typical / 1e-6 max, force 1e-6 typical / 2e-5 max vs Agama CPU (re-measured 2026-12 at 0.1-150 kpc; the Multipole part is lmax > 2, so the two interpolate differently on the grid).

---

## Architecture decisions

### Kernel design
- **On-the-fly `pfact_cur` recurrence** (replaces `NORM_LM[289]` table): `pfact_cur *= sqrt((2l+1)/(2l-1)*(l-m)/(l+m))` per l-step, starting from `PREFACT[absm]`. Eliminates 2.3 KB constant memory.
- **Rolling trig state** (replaces `cos_mf[33]/sin_mf[33]`): `(cm, sm)` pair advanced per m-group. Eliminates stack arrays; needed for lmax>16 support.
- **lmax limit**: 32 (PREFACT/COEF tables have 33 entries; Python raises ValueError if exceeded).
- **lm sort order**: lm pairs sorted by `(|m|, l, cos-before-sin)` in Python before upload. Kernels assume this order for the on-the-fly recurrence.
- **d2Plm** (hessian kernel): computed from Legendre ODE: `d²P/dθ² = -cot(θ)·dP/dθ - [l(l+1) - m²/sin²(θ)]·P`. Near-pole guard: `sin_theta < 1e-10 → d2Plm = 0`.
- **Hessian near the z axis**: the Cartesian Hessian assembled from (ln r, θ, φ) derivatives loses digits as `eps / sin²θ` and has no limit on the axis from that formula (until 2026-12 the guard above gave 15-20 % errors on the axis, and next to it the error was 5e-4 at 1e-7 rad and a factor 4 at 1e-9 rad). `multipole_hess_kernel` is now a wrapper around `multipole_hess_point` (not inlined): for `R < MULT_POLE * r` (`MULT_POLE = 3e-5`) it evaluates the Hessian at `(±d, 0, z)` and `(0, ±d, z)`, `d = MULT_POLE * r`, and returns their mean plus the linear correction `x/(2d) (H(+d,0) - H(-d,0)) + y/(2d) (H(0,+d) - H(0,-d))`. `MULT_POLE` trades the rounding of the chain rule at that angle against the O(MULT_POLE²) truncation of the linear correction. Measured against central differences of the GPU force: ~2e-9 at every offset from 0 to 1e-2 r, on the grid, inside the first node and beyond the last. Potential and force at such points come from the point itself. The density kernel never used this route.

### Beyond the grid
Inside the first node and outside the last, every harmonic continues as  
`Phi_lm(r) = U (r/r0)^s + W (r/r0)^v` (`+ Q (r/r0)^2` for l=0 inside), `v = l` inside, `v = -l-1` outside, `r0` the edge node:  
Agama's `PowerLawMultipole`.  `_asymptotes()` in `_potential.py` fits `(s, U, W)` per harmonic (and `Q`) from the two nodes next to each edge, as `computeExtrapolationCoefs` does; the kernels read them from the `asym` array (`multipole_asym_term`).  
The same fit gives `invPhi0 = 1/Phi(0)`, the constant of the l=0 log-scaling.  
In the force/potential kernels the power-law case is a separate, not inlined instance (`multipole_eval_beyond`) so the spline loop is unchanged by it.

### Non-uniform grid resampling
Only triggered when max log-r spacing error > 0.1% (Agama's King export: nodes a factor 2-4 apart in the core, 1% apart at the truncation radius). FIRE files skip this path.  
The kernels need a log-uniform grid (O(1) interval lookup), so the spline is tabulated on one, in this order:
scale (`log(invPhi0 - 1/Phi_0)`, harmonics over `Phi_0`) and solve Agama's quintic spline (`_solve_quintic_d2`, which takes any spacing) **on the original grid**, then evaluate that spline and its first two derivatives at `_resample_size(nR)` equally spaced `log r` (`_resample_quintic`): 128 per original node, at least 1000, at most 8192 (but never fewer than 4 per node).  
A fine interval inside one original interval reproduces Agama's quintic to rounding; one that contains an original node differs by `(h/H)^4` in the value, `^3` in the force, `^2` in the force derivative.  Measured against Agama for King W0 = 1-9, trunc = 0.5-2: force 1e-8 or less (the largest values are inside the first node), potential 1e-11, force derivative 2e-7 or less.  
Until 2026-12 this step interpolated the *unscaled* Phi with a cubic Hermite spline through the original nodes before the quintic was built: force errors of 1e-3 to 1e-2 inside the King scale radius (`tests/test_multipole_nonuniform.py`).

### Performance
No radius sorting (`_SORT_THRESHOLD = 999_999_999`): L40 96 MB L2 holds any realistic poly array; argsort+scatter costs more than it saves.  
No shared memory for lm_l/lm_m: L1-broadcast-cached, __syncthreads() overhead net-negative.

---

## File layout
```
agama_helper/
  _potential.py                     ← PotentialGPU factory + all GPU classes
  _multipole_potential_kernel.cu    ← CUDA kernels (potential, force, density, hessian)
  _cylspl_potential_kernel.cu       ← CUDA kernels for CylSpline (potential, force, density, hessian)
  _analytic_potentials.py           ← analytic GPU potentials (NFW, Plummer, Disk, etc.)
  _load.py                          ← load_agama_potential / load_agama_evolving_potential (cpu + gpu= flag)
  tests/
    test_phase1_multipole.py        ← MultipolePotentialGPU accuracy vs Agama CPU + benchmarks
    test_phase2_analytic.py         ← analytic GPU potential correctness
    test_phase3_cylspline.py        ← CylSplinePotentialGPU accuracy + mmax sweep + benchmarks
    test_zero_pruning.py            ← zero-coefficient pruning correctness + speedup
```

## INI loading (multi-section, case-insensitive)

`_load_potential_ini` and `_build_single` support:
- Arbitrary `[Potential xxx]` section headers (regex `^\s*\[Potential` is case-insensitive)
- Case-insensitive `type=` key detection (looks for any key whose lowercase == "type")
- `_normalize_params` maps mixed-case INI keys to canonical camelCase before dispatching to GPU constructors
- `_pop_ci` helper for case-insensitive key extraction (center, scale, ampl, type)

---

## `fit_cylspline_gpu` (CylSpline fit from particles)

`_fit_cylspline.py` + `_cylspline_fit_kernel.cu`: a port of `CylSpline::create(particles, ...)` (`potential_cylspline.cpp`) and of what it calls: `chooseGridRadii`, `createNonuniformGrid`, `mirrorGrid`, `getIndicesAzimuthal`, `computeAzimuthalHarmonicsFromParticles`, `computePotentialCoefsFromParticles`, `math::legendreQ`. The fit is a direct sum, `Phi_m(R0, z0) = -G sum_i w_im Q_{|m|-1/2}(u_i) / (pi sqrt(R_i R0))`: no smoothing, no solver, no free parameter. What Agama does with the node values afterwards (log-scaling of m = 0, asinh-scaled 2d splines, `determineAsympt`) belongs to the consumer of the coefficients and is not part of the fit: Agama repeats it when it loads the file, `CylSplinePotentialGPU` when it is given the `CylSplineCoefs`.

### Agreement with Agama, and what limits it
Measured by `tests/test_fit_cylspline.py` (25 combinations of symmetry, mmax, grid and particle set, 6000 particles) and, at 1e5 particles on the default 25 x 25 grid, by the numbers in docs/agama_helper.md:
- **Node values, full precision** (Agama's potential evaluated at the grid nodes and Fourier-analysed in azimuth): 3e-15 to 2e-13 of the m = 0 term at the same node. That is rounding: the order in which the particles are added (Agama: one after another at every node; here: strided lanes, then the lanes), the order in which the prefactors are multiplied, and Agama's conversion of the input to its internal units and back.
- **Exported file** against `to_coef_string()`: 3e-13 to 5e-13 of the m = 0 term, single coefficients up to 5e-11 of their own value. The export is the floor: Agama prints 13 significant digits after a round trip through its scaled splines, and both writers print a fixed number of digits, so a coefficient 1e-3 of the m = 0 term has three digits fewer.
- **Forces** at random points, this fit loaded into Agama (through the text format) against Agama's own fit: <= 7e-12, median 1e-13. The same through `PotentialGPU`: <= 7e-12, median 2e-14.
- **Grid**: `_nonuniform_grid` gives the nodes of the C++ `createNonuniformGrid` bit for bit (checked against a standalone build of Agama's `findRoot` and `GridSpacingFinder` with Agama's compiler flags, 300 random grids, with and without FMA contraction). `agama.nonuniformGrid` is NOT that routine: it is a Python reimplementation (`py/pygama.py`) whose spacing parameter A stops up to 1e-11 away, so its nodes differ by up to 4e-11 (100 nodes). Compare grids with those of an Agama CylSpline potential, not with `agama.nonuniformGrid`.
- **The Green's function** is not a difference but a shared floor: Agama's approximation to `Q_{m-1/2}` (continued fractions and a logarithmic series, `|m| <= 12`) is off from the exact Legendre function by 1.5e-8 (m = 0) to 8e-6 (m = 12), ten times more in the derivative. Both fits carry that error.
- **A particle on a node**: `u = 1` gives `0 * inf = NaN` in the logarithmic series and the term is dropped, in both codes; there is no softening. `u` rounds to 1 within a relative distance of ~1e-8 of the node's ring. Inside that zone the two codes could decide differently (they round differently); exactly on the ring they agree (tested: on a node, on a node at another azimuth, on the last R node, on the z axis between nodes).

### Deliberate differences from Agama
- **`mmax <= 12`.** Beyond that Agama evaluates `Q` with GSL's hypergeometric series; not ported, `ValueError`.
- **Non-finite input is an error.** Agama silently drops a particle with a NaN mass or an infinite position (it lands outside the grid) and fails on a NaN position with an interpolator error. Here: `ValueError` for a non-finite mass, and for a non-finite position of a massive particle.
- **Massless particles are ignored everywhere.** Agama skips them when it chooses the grid but still adds their (zero) terms, so a massless particle at the origin or on an axis node makes it fail (`0 * inf`).
- **A massive particle exactly on a grid node of the z axis** makes the node value infinite; Agama fails in its interpolator ("fvalues must be finite"), here it is a `ValueError` that says so.
- **A grid of 3 nodes** fails in Agama ("findRoot: endpoints must be finite", the upper bracket is `log(ratio) / (n - 2)`); `ValueError` here. 2 nodes work in both.
- **`useDerivs`** exists (Agama's C++ routine has it, its Python interface never asks for it with particles): `dPhi/dR`, `dPhi/dz` at the nodes, written as two more file sections. Checked against the NumPy transcription (1e-12), finite differences, and the forces Agama returns at the nodes of the three-section file (4e-14).
- **`precision="float32"`** (below).
- No conversion to internal units, a different order of multiplication and of summation: rounding only.

### float32
With `precision="float32"` the geometry (`u`, `x = 1/u^2`, `y = 1 - x`, the choice of branch) and the whole m = 0 term stay in double; `F_m` for m >= 1 and the products with the weights are single, added in single over 64 particles and in double beyond. Weights are stored in units of the largest |mass|, so nothing depends on the unit of mass.

The continued fractions of `hypergeom_m` cannot be evaluated level by level in single precision: their levels cancel, and for m >= 4 up to five of the seven digits are lost (single values of `F_8` wrong by 7e-3; the m = 8 terms of a fit by 1e-4 of their size). They are rational functions of degree 4/4, so the host expands them into `N(y) / D(y)` in exact rational arithmetic (`_rational_form`) and the kernel evaluates two Horner polynomials and one division. Three of the fractions (m = 4, 9, 10, branch 0) contain a zero and a pole that nearly coincide just outside the interval (m = 10: at y = 1.0149, 1.3e-7 apart); expanded polynomials would lose what the pair cancels, so the pair is divided out of N and D and kept as the factor `(y - r + delta) / (y - r)`. Result: `F_m` in single agrees with double to <= 1e-6 (rms 1e-7) for every order and branch, its derivative to <= 3e-6. Fitted m != 0 terms change by 6e-8 to 6e-7 of their own size, 2e-9 to 5e-9 of the m = 0 term; m = 0 is bit-identical.

In double precision the fractions are evaluated exactly as Agama does (four divisions), to stay within rounding of it. That order is not the accurate one: against the exact value of the same fraction (mpmath, 40 digits) the level-by-level evaluation in double is off by up to 2e-14 at m = 4, 2e-11 at m = 8 and 2e-12 at m = 9 to 12 (first branch), where the rational form is good to 6e-16 at every order. So the rational form in double would be more accurate and faster (one division per order instead of four), but its Green's function values would differ from Agama's by up to 2e-11 at m >= 8, instead of agreeing to rounding. Not done: the goal of the double path is to reproduce Agama. Both numbers are far below the 1e-8 to 8e-6 error of the approximation itself.

### Kernel design
One thread per (node, lane); lane l adds the particles l, l + lanes, ...; the threads of a warp read consecutive particles and work on the same node (same branch of `F_m` more often than not). Per-lane sums are added on the device afterwards: no atomics, results do not depend on scheduling. `lanes` is chosen so that there are ~1.3e5 threads; the work is split into launches of at most 4e9 (particle, image, order) terms so that no single launch runs long. Per-particle data are (R, z, mass) and the weights `mass * {2 cos(m phi), 2 sin(m phi)}` from Agama's `trigMultiAngle` recurrence. The z = 0 nodes of a z-symmetric fit are evaluated once and doubled.
