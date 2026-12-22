# `nbody_streams.fast_sims` — Fast Stream Generation

Lightweight alternatives to full N-body integration for generating stellar
streams: particle spray and restricted N-body.  Both methods run either on
the CPU, with [Agama](https://github.com/GalacticDynamics-Oxford/Agama) for
the host potential and orbit integration, or on the GPU, with a
[`PotentialGPU`](agama_helper.md) host and
[`nbody_streams.orbit`](agama_helper.md#orbit-integration-orbit).  The host
potential you pass selects which (see
[CPU and GPU backends](#cpu-and-gpu-backends)).

Required dependency: **agama**.  Both functions raise `ImportError` with
install instructions if Agama is not available.  The GPU backend also needs
CuPy.

```python
from nbody_streams import fast_sims
```

---

## Public API

### `create_particle_spray_stream`

```python
create_particle_spray_stream(
    pot_host,
    initmass,
    sat_cen_present,
    scaleradius,
    num_particles=10000,
    prog_pot_kind="King",
    dissolve_progenitor=False,
    time_total=3.0,
    time_end=13.78,
    time_stripping=None,
    save_rate=1,
    gala_modified=True,
    add_perturber=None,
    create_ic_method=create_ic_particle_spray_chen2025,
    verbose=False,
    accuracy_integ=1e-7,
    eigenvalue_method=True,
    backend="auto",
    **kwargs,   # e.g. seed=..., W0=..., trunc=...
)
```

Create a stellar stream using the particle-spray method.

The progenitor orbit is **rewound** from its present-day phase-space
(`sat_cen_present`) by `time_total` Gyr, then particles are progressively
released at the tidal radius as the satellite evolves forward to `time_end`.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `pot_host` | `agama.Potential` or `PotentialGPU` | Host gravitational potential. Its kind selects the backend. |
| `initmass` | float | Initial satellite mass (M_sun, must be > 0). |
| `sat_cen_present` | array_like, shape `(6,)` | Present-day satellite `[x, y, z, vx, vy, vz]` (kpc, km/s). |
| `scaleradius` | float | Satellite scale radius (kpc, must be > 0). |
| `num_particles` | int | Number of stream particles. Default 10000. |
| `prog_pot_kind` | str | Progenitor potential profile: `'King'`, `'Plummer'`, or `'Plummer_withRcut'`. |
| `time_total` | float | Look-back time to rewind the orbit (Gyr, >= 0). Default 3.0. |
| `time_end` | float | Present-day epoch (Gyr). Default 13.78. |
| `time_stripping` | ndarray `(N,)` or None | Custom particle-release times. `N = num_particles // 2 + 1`. Values must lie in `[time_end - time_total, time_end]`. If None, uniform stripping along the orbit. |
| `save_rate` | int | Number of output snapshots (1 = final only). |
| `gala_modified` | bool | Use Gala-modified dispersion parameters (Fardal method only). Default True. |
| `add_perturber` | dict or None | Perturber properties. Required keys: `'mass'` (M_sun), `'scaleRadius'` (kpc), `'w_subhalo_impact'` (shape `(6,)`), `'time_impact'` (Gyr). Optional keys: `'time_window'` (Gyr, full width of mass-on window centred on `time_impact` — default: mass on for entire integration), `'trunc_nfw'` (bool, default True). Set to None to disable. |
| `create_ic_method` | Callable | IC generator function. Defaults to `create_ic_particle_spray_chen2025`. Can be replaced with `create_ic_particle_spray_fardal2015`. |
| `dissolve_progenitor` | bool | If True, linearly scale the progenitor mass from `initmass` at `time_end - time_total` to zero at `time_end`, modelling progressive tidal dissolution of the satellite. Default False. |
| `verbose` | bool | Print progress messages. Default False. |
| `accuracy_integ` | float | Orbit integrator accuracy. Default 1e-7. |
| `eigenvalue_method` | bool | Use tidal-tensor eigenvalues for Jacobi radius (more accurate). Default True. |
| `backend` | str | `'auto'` (default) follows `pot_host`; `'cpu'` or `'gpu'` insist on one and raise `TypeError` for a host of the other kind. See [CPU and GPU backends](#cpu-and-gpu-backends). |
| `**kwargs` | | `seed` (see below), plus extra arguments for the progenitor potential (e.g. `W0`, `trunc` for King profiles). |

**Reproducibility (`seed`)**

`seed` is accepted as a keyword argument and forwarded to `create_ic_method`
rather than to the progenitor potential:

```python
result = fast_sims.create_particle_spray_stream(
    pot_host, initmass=5e8, sat_cen_present=[20, 0, 5, -30, 200, 10],
    scaleradius=0.3, seed=42,      # reproducible spray offsets
)
```

- `seed=<int>` — deterministic ICs.
- `seed=None` — fresh entropy on every call (non-deterministic ICs).
- Omitted — the IC method's own default is used, which is `0` for both
  `create_ic_particle_spray_chen2025` and `create_ic_particle_spray_fardal2015`.
  **Streams are therefore reproducible by default.**

The argument is silently ignored if a custom `create_ic_method` does not
declare a `seed` parameter.

**Returns**

`dict` with keys:

| Key | Shape | Description |
|-----|-------|-------------|
| `'times'` | `(Nsaves,)` | Save times (Gyr). |
| `'prog_xv'` | `(Nsaves, 6)` | Progenitor phase-space at each save time. |
| `'part_xv'` | `(Nparticles, Nsaves, 6)` or `(Nparticles, 6)` if `save_rate=1` | Stream particle states. Contains NaN where particles were not yet released. |

**Example**

```python
import agama
import numpy as np
from nbody_streams import fast_sims

agama.setUnits(mass=1, length=1, velocity=1)
pot_host = agama.Potential(type="NFW", mass=1e12, scaleRadius=20)

result = fast_sims.create_particle_spray_stream(
    pot_host,
    initmass=5e8,
    sat_cen_present=[20, 0, 5, -30, 200, 10],
    scaleradius=0.3,
    num_particles=2000,
    time_total=5.0,
    time_end=13.78,
)

stream_pos = result["part_xv"][:, :3]   # save_rate=1, so shape (N, 6)
```

---

### `create_ic_particle_spray_chen2025`

```python
create_ic_particle_spray_chen2025(
    orbit_sat,
    mass_sat,
    rj,
    R,
    G=None,
    seed=0,
)
```

Create spray initial conditions using the Chen+2025 correlated phase-space
model.  Covariance matrix and mean offsets are calibrated from N-body
simulations.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `orbit_sat` | ndarray `(N, 6)` | Satellite orbit (kpc, km/s). |
| `mass_sat` | float | Satellite mass (M_sun). |
| `rj` | ndarray `(N,)` | Jacobi radii (kpc). |
| `R` | ndarray `(N, 3, 3)` | Rotation matrices to the satellite frame (rows: radial, azimuthal, angular-momentum). |
| `G` | float or None | Gravitational constant. Defaults to `agama.G`. |
| `seed` | int or None | Seed for the offset RNG. Default 0 (reproducible); None draws fresh entropy. |

**Returns**

`ndarray, shape (2N, 6)` — initial conditions for leading and trailing stream particles.

---

### `create_ic_particle_spray_fardal2015`

```python
create_ic_particle_spray_fardal2015(
    orbit_sat,
    rj,
    vj,
    R,
    gala_modified=True,
    seed=0,
)
```

Create spray initial conditions using the Fardal+2015 method.
Generates asymmetric Gaussian offsets in position and velocity from
the satellite Lagrange points.

Reference: Fardal, M. A., et al. 2015, MNRAS, 452, 301.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `orbit_sat` | ndarray `(N, 6)` | Satellite orbit (kpc, km/s). |
| `rj` | ndarray `(N,)` | Jacobi radii (kpc). |
| `vj` | ndarray `(N,)` | Velocity scales (km/s). |
| `R` | ndarray `(N, 3, 3)` | Rotation matrices to the satellite frame. |
| `gala_modified` | bool | Use Gala's modified dispersion parameters. Default True. |
| `seed` | int or None | Seed for the offset RNG. Default 0 (reproducible); None draws fresh entropy. |

**Returns**

`ndarray, shape (2N, 6)` — initial conditions for leading/trailing stream particles.

---

### `run_restricted_nbody`

```python
run_restricted_nbody(
    pot_host,
    initmass,
    sat_cen_present,
    scaleradius=None,
    num_particles=10000,
    prog_pot_kind="King",
    xv_init=None,
    dynFric=False,
    pot_for_dynFric_sigma=None,
    time_total=3.0,
    time_end=0.0,
    step_size=10,
    save_rate=300,
    trajsize_each_step=10,
    add_perturber=None,
    verbose=False,
    accuracy_integ=1e-7,
    masses=None,
    species=None,
    backend="auto",
    **kwargs,
)
```

Run a restricted (collisionless) N-body simulation.

Test particles representing the satellite move in the combined potential of
the host galaxy and the evolving satellite.  The satellite potential is
rebuilt from the particles (a spherical, l = 0 Multipole around the
progenitor centre) every `step_size` integration steps of the progenitor
orbit.

The satellite may consist of several species, for example dark matter and
stars (see [Several species](#several-species)): the potential is rebuilt
from all particles that have mass, and particles of zero mass are tracers
that only follow it.

By default the progenitor orbit is **rewound** from `sat_cen_present` by
`time_total`; particles are sampled from the chosen profile and integrated
forward.  When `xv_init` is provided the given particles are integrated
forward directly (no rewinding or sampling).

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `pot_host` | `agama.Potential` or `PotentialGPU` | Host gravitational potential. Its kind selects the backend. |
| `initmass` | float or None | Initial satellite mass (M_sun, must be > 0). May be None when `masses` or `species` is given (their total is used); if given as well it must agree with that total to 0.1%. |
| `sat_cen_present` | array_like, shape `(6,)` | Present-day satellite `[x, y, z, vx, vy, vz]` (kpc, km/s). When `xv_init` is provided this is taken as the progenitor COM. |
| `scaleradius` | float or None | Satellite scale radius (kpc). Ignored when `xv_init` is given. |
| `num_particles` | int | Number of test particles. Default 10000. |
| `prog_pot_kind` | str | Progenitor potential profile: `'King'`, `'Plummer'`, or `'Plummer_withRcut'`. |
| `xv_init` | ndarray `(N, 6)` or None | Pre-existing particle phase-space (NumPy or CuPy). When provided, integrates forward directly without rewinding or sampling. The particles have equal masses `initmass / N` unless `masses` or `species` says otherwise. |
| `dynFric` | bool | Enable dynamical friction on the progenitor orbit. Default False. |
| `pot_for_dynFric_sigma` | `agama.Potential` or None | Potential for velocity-dispersion computation (DF friction). |
| `time_total` | float | Look-back time / integration duration (Gyr, >= 0). Default 3.0. |
| `time_end` | float | Present-day epoch (Gyr). Default 0.0. |
| `step_size` | int | Number of ODE steps of the progenitor orbit grouped per potential-update iteration. Default 10. On the GPU the same number of updates is spread evenly over the progenitor's orbital phase. See [Convergence in `step_size`](#convergence-in-step_size). |
| `save_rate` | int | Number of output snapshots (1 = final only). Default 300. |
| `trajsize_each_step` | int | Trajectory points saved per potential-update iteration, from which the snapshots are interpolated (CPU). Default 10. Not used on the GPU, where the snapshots come from the integrator's own dense output. |
| `add_perturber` | dict or None | Perturber properties (same format as `create_particle_spray_stream`). |
| `verbose` | bool | Print progress messages. Default False. |
| `accuracy_integ` | float | Orbit integrator accuracy. Default 1e-7. |
| `masses` | ndarray `(N,)` or None | Mass of each particle of `xv_init` (M_sun, >= 0). Zero-mass particles are tracers. |
| `species` | list of `Species` or None | The species the rows of `xv_init` belong to, in order. Give `masses` or `species`, not both. |
| `backend` | str | `'auto'` (default) follows `pot_host`; `'cpu'` or `'gpu'` insist on one and raise `TypeError` for a host of the other kind. See [CPU and GPU backends](#cpu-and-gpu-backends). |
| `**kwargs` | | Extra arguments for the progenitor potential (e.g. `W0`, `trunc` for King). `seed` (int) is consumed here: it seeds Agama's random-number generator before the particles are sampled, for a reproducible run. |

**Returns**

`dict` with keys:

| Key | Shape | Description |
|-----|-------|-------------|
| `'times'` | `(Nsaves,)` | Saved snapshot times (Gyr). |
| `'prog_xv'` | `(Nsaves, 6)` | Progenitor phase-space at saved times. |
| `'part_xv'` | `(N, Nsaves, 6)` | Particle phase-space at saved times. |
| `'bound_mass'` | `(Nsaves,)` | Bound mass at each saved time (M_sun). |

With `species`, in addition:

| Key | Type | Description |
|-----|------|-------------|
| `'species'` | `{name: (start, stop)}` | Rows of `'part_xv'` that belong to each species. |
| `'bound_mass_species'` | `{name: (Nsaves,)}` | Bound mass of each species at saved times (M_sun; zero for tracers). |
| `'bound_fraction_species'` | `{name: (Nsaves,)}` | Fraction of the particles of each species that are bound, at saved times. |

All arrays are NumPy arrays on both backends.  A particle is bound when its
energy in the frame of the progenitor, `Phi_sat(x) + v^2 / 2`, is negative;
the bound mass at the start is taken to be the whole satellite.  With
`save_rate=1`, `'bound_mass'` is the bound mass at `time_end` (one value).

**Example**

```python
from nbody_streams import fast_sims

result = fast_sims.run_restricted_nbody(
    pot_host,
    initmass=5e8,
    sat_cen_present=[20, 0, 5, -30, 200, 10],
    scaleradius=0.3,
    num_particles=5000,
    time_total=5.0,
    save_rate=100,
)

# Access final snapshot particle positions
final_pos = result["part_xv"][:, -1, :3]
```

#### Several species

`xv_init` may hold more than one kind of particle.  Describe them with
`species`, a list of [`Species`](main.md) in the order of the rows of
`xv_init`, exactly as for `run_simulation` (the softening is not used), or
with one mass per particle in `masses`.  The satellite potential is refitted
from every particle that has mass; particles of zero mass (`mass=0.0`, for
example stars treated as tracers of a dark-matter satellite) move in it
without contributing.

```python
from nbody_streams import Species, fast_sims

# xv_dm (N_dm, 6) and xv_st (N_st, 6): a dwarf in equilibrium, placed on its
# orbit at time_end - time_total (see the IC helpers in main.md)
xv = np.vstack([xv_dm, xv_st])
dm = Species.dark(N=len(xv_dm), mass=1e9 / len(xv_dm))
st = Species.star(N=len(xv_st), mass=1e7 / len(xv_st))    # mass=0.0: tracers

result = fast_sims.run_restricted_nbody(
    pot_host, None, sat_cen_start, xv_init=xv, species=[dm, st],
    time_total=3.0, time_end=3.0,
)

a, b = result["species"]["star"]
stars = result["part_xv"][a:b]                        # (N_st, Nsaves, 6)
f_dm = result["bound_fraction_species"]["dark"]       # (Nsaves,)
m_st = result["bound_mass_species"]["star"]           # (Nsaves,), M_sun
```

Here `sat_cen_start` is the centre of the satellite at the start of the run
(with `xv_init` nothing is rewound), and `initmass=None` takes the total mass
from the species.  The satellite potential stays spherical and is centred on
the progenitor orbit, which is integrated in the host (with dynamical
friction if `dynFric=True`), not followed from the particles.

#### Convergence in `step_size`

The satellite potential is frozen between updates, so the mass-loss history
depends on how often it is updated.  The default `step_size=10` is not
converged for a satellite that loses most of its mass: in a test run
(Plummer sphere of 1e8 M_sun and 0.5 kpc, pericentre near 12 kpc, 3 time
units) the final bound fraction is 0.17, 0.10, 0.06 and 0.04-0.06 for
`step_size` = 20, 10, 5 and 2, on both backends.  Check the quantity you
care about against a run with a smaller `step_size` (the cost grows as
`1 / step_size`).

---

## CPU and GPU backends

Both functions take the host potential either as an `agama.Potential` or as
a [`PotentialGPU`](agama_helper.md), and run where the host lives:

```python
import agama
from nbody_streams import fast_sims
from nbody_streams.agama_helper import PotentialGPU

params = [dict(type="NFW", mass=1e12, scaleRadius=20),
          dict(type="MiyamotoNagai", mass=5e10, scaleRadius=3, scaleHeight=0.3)]

pot_cpu = agama.Potential(*params)
pot_gpu = PotentialGPU(**params[0]) + PotentialGPU(**params[1])

kw = dict(initmass=2e4, sat_cen_present=[12, 3, 8, -40, 180, 60],
          scaleradius=0.01, prog_pot_kind="Plummer", num_particles=100_000,
          time_total=3.0, time_end=3.0)

stream_cpu = fast_sims.create_particle_spray_stream(pot_cpu, **kw)   # Agama, CPU
stream_gpu = fast_sims.create_particle_spray_stream(pot_gpu, **kw)   # GPU
```

`backend='auto'` (the default) follows the host.  `backend='cpu'` and
`backend='gpu'` state the intent and raise a `TypeError` if the host is of
the other kind; a host is never converted from one kind to the other.  Any
`PotentialGPU` works as a host: analytic models, Multipole and CylSpline
expansions, `Evolving` series (for example from
`load_agama_evolving_potential(..., gpu=True)`), composites and modifiers,
in `float64` or `precision='float32'`.

The arguments, defaults and returned dictionaries are the same on both
backends, and the returned arrays are NumPy arrays.  What differs on the GPU:

- The progenitor, the perturber and all particles are integrated by the
  kernel of [`nbody_streams.orbit`](agama_helper.md#orbit-integration-orbit)
  with `'dprkn8'` (the particles at `accuracy_integ`).  Snapshots
  (`save_rate > 1`) are read from the integrator's dense output at the save
  times (`output_times`), not interpolated afterwards.
- The particles are integrated on the GPU, one thread each.  The progenitor
  and the perturber are one orbit each, and for one orbit a GPU thread is
  the slow way (seconds in a host like m12i below, against tens of ms on a
  CPU core): these orbits run on one CPU thread, through the same kernel
  source compiled for the host, in the same `PotentialGPU`.  See
  [Single orbits on the CPU](#single-orbits-on-the-cpu).
- The tidal tensor at the release points of the spray (for the Jacobi radius)
  is a 4th-order central finite difference of the force, with step 1e-4 r in
  float64 and 1e-3 r in float32.  It agrees with Agama's analytic derivatives
  to a relative 1e-9 (median; 1e-6 at worst) in float64 and 1e-3 (median) in
  float32, which changes Jacobi radii by the same relative amount.
- In `run_restricted_nbody` the particles stay on the GPU for the whole run:
  the satellite is refitted by `fit_multipole_gpu(lmax=0)` and the bound
  mass is summed there.  The number of potential updates is counted as on
  the CPU (steps of a `'dop853'` integration of the progenitor orbit, divided
  by `step_size`; that integration is used for its step count only, the
  progenitor's trajectory is a `'dprkn8'` orbit like every other orbit of
  this backend) and the updates are spread evenly over the progenitor's
  orbital phase; the CPU path groups the steps of Agama's integrator, which
  amounts to nearly the same in a static host (see [Timing](#timing) for an
  `Evolving` host).
- The progenitor and perturber potentials are the GPU counterparts of the
  Agama ones (King is Agama's King model as a GPU Multipole); their forces
  agree with Agama's to better than 1e-5.

### Single orbits on the CPU

Nothing to set up: the first stream in a `PotentialGPU` host compiles the
orbit kernel for the CPU as well (about 3 s, once) and later calls load the
result.

- **Compiler.** `$CXX` if set, else `g++`.  The library is kept in
  `$NBODY_STREAMS_CACHE` if set, else `$XDG_CACHE_HOME/nbody_streams`, else
  `~/.cache/nbody_streams`, and is rebuilt when the kernel source, the
  compiler or its flags change.  It is built with `-O2` (and `-mfma` where
  the CPU has it), not for the CPU of the node at hand, so a cache in a home
  directory shared by different nodes is safe; a node without a compiler
  loads what a node with one has built.
- **Without one.** If the library cannot be built, a `RuntimeWarning` says
  why, once, and these orbits run on a GPU thread: the same results to
  within the integration error, and the times of the "GPU thread" columns
  under [Timing](#timing).  `NBODY_STREAMS_CPU_ORBITS=0` in the environment
  asks for that path.
- **Memory.** The CPU reads the potential from host copies of its tables.
  They are made the first time a potential is used and kept as long as it
  lives: nothing for analytic models, and for the m12i host below 230 MB in
  0.25 s (345 MB in 0.4 s with `precision='float32'`, which stores both
  precisions).  Later streams in the same host pay 8 ms to describe it.
- **Results.** The two builds of the kernel evaluate the same force to
  rounding (4e-16 in m12i; 3e-7 for `precision='float32'` analytic models,
  where the GPU's fast single-precision arithmetic differs).  In a smooth
  host they take the same steps, and the progenitor is the same to 5e-9 kpc.
  In a host with snapshots or time tables a rounding difference can change a
  step; the two orbits are then different solutions of the same accuracy,
  and differ by the integration error at `accuracy=1e-8`.  For the
  progenitor of the m12i stream below that is up to 2e-3 kpc over its 5.1
  time units (each of the two is 1e-3 kpc from the converged orbit; two CPU
  builds that round differently are 1e-4 kpc apart), and the particles
  follow it: a median 1.5e-4 kpc between the two streams (90th percentile
  3e-3 kpc; 2.5e-4 and 5e-3 kpc with float32 expansions).  That is less than
  the difference between the GPU and Agama there (see
  [Agreement](#agreement)).
- In `run_restricted_nbody` the progenitor is integrated twice on the CPU
  (the `'dprkn8'` trajectory and the `'dop853'` step count that sets the
  number of updates).  Where the orbit has to run on a GPU thread it is
  integrated once, with `'dop853'`, for both.
- The orbit with dynamical friction (`dynFric=True`) is integrated by SciPy
  with one force and one density evaluation of the `PotentialGPU` per
  right-hand side, as before.

### Agreement

Particle spray, same `seed`: the release points and random offsets are the
same, and the particles end within the integration error of each other.  In
the analytic host above the median distance between the two backends'
particles is 3e-5 kpc (99th percentile 5e-4 kpc) after 3 time units.  In a
host built from expansions the two codes do not evaluate quite the same
potential (Agama interpolates a Multipole in angle for lmax > 2, the GPU
sums the harmonics; forces differ by about 1e-5), so converged orbits
differ: 1.6e-3 kpc after 5 time units for one orbit in the m12i host below,
and a median 5e-4 kpc between the two streams.

Restricted N-body agrees statistically, not particle by particle: the update
times are not identical and orbits inside the satellite are chaotic.  Over 8
seeds at 3000 particles the final bound fractions of the two backends differ
by -0.004 on average (largest difference 0.036), within the scatter between
seeds (0.01-0.03), and both converge on the same value as `step_size`
decreases.

### Timing

RTX 3080 Laptop GPU against Agama on 16 CPU threads; wall time of one call
in seconds, after the first call (which compiles the orbit kernel for the
GPU, about 10 s, and for the CPU, about 3 s; both are then cached on disk).
"GPU f32" is the host built with `precision='float32'`.  The GPU columns
have the single orbits on a CPU thread.

**Particle spray** (`save_rate=1`, Plummer progenitor of 2e4 M_sun).
Analytic host: NFW + Miyamoto-Nagai, `time_total=3`.  m12i host: a FIRE
galaxy as 301 snapshots of a Multipole halo (lmax = 8) and a CylSpline disc,
with the acceleration of its centre, `time_total=5.1`.

| Host | Particles | Agama (CPU) | GPU | GPU f32 |
|---|---|---|---|---|
| analytic | 1e3 | 0.044 | 0.046 | 0.035 |
| analytic | 1e4 | 0.40 | 0.086 | 0.071 |
| analytic | 1e5 | 4.2 | 0.53 | 0.45 |
| m12i | 1e3 | 16.5 | 3.0 | 1.3 |
| m12i | 1e4 | 115 | 5.6 | 1.6 |
| m12i | 1e5 | 1200 (one run) | 34.6 | 10.2 |

With `save_rate=100` at 1e4 particles: 0.87 s (Agama) against 0.10 s in the
analytic host, and 5.8 s (1.6 s in float32) on the GPU in m12i.

**Restricted N-body** (Plummer satellite of 1e8 M_sun and 0.5 kpc,
`time_total=3`, `step_size=10`, `save_rate=100`).

| Host | Particles | Agama (CPU) | GPU | GPU f32 |
|---|---|---|---|---|
| analytic | 1e3 | 0.90 | 0.56 | 0.41 |
| analytic | 1e4 | 3.0 | 0.79 | 0.61 |
| analytic | 1e5 | 26.9 | 2.8 | 2.3 |
| m12i | 1e3 | 14.0 | | 3.6 |
| m12i | 1e4 | 137 | 15.2 | 5.2 |
| m12i | 1e5 | | | 17.0 |

Empty cells were not measured.  In the m12i host the GPU run makes fewer
potential updates than the CPU run at the same `step_size` (71 against 107):
`nbody_streams.orbit` ends its steps on the snapshot times of an `Evolving`
potential and needs fewer steps for the progenitor orbit than Agama does.

**The single orbits** (m12i, 1e4 particles as above).  "Stage" is the
progenitor's rewind in the spray, and the progenitor's orbit with the update
times in restricted N-body.  The GPU-thread columns are what a machine
without a C++ compiler gets (`NBODY_STREAMS_CPU_ORBITS=0`).  Best of 3 calls;
the ranges are over processes that alternated the two.

| Run | Host | Stage, GPU thread | Stage, CPU thread | Total, GPU thread | Total, CPU thread |
|---|---|---|---|---|---|
| Spray | float64 | 2.8 | 0.027 | 8.1 - 9.2 | 5.2 - 6.5 |
| Spray | float32 | 0.98 | 0.026 | 2.5 - 2.6 | 1.5 - 1.6 |
| Restricted N-body | float64 | 5.4 | 0.052 | 19.4 - 20.9 | 14.4 - 15.2 |
| Restricted N-body | float32 | 1.65 | 0.047 | 6.3 - 7.5 | 4.8 - 5.2 |

The stage on the CPU is 8 ms to describe the host to the kernel and one
orbit (17 ms for 5.1 time units with `'dprkn8'`) or two (restricted N-body:
11 ms, and 30 ms for the `'dop853'` step count).  The first stream in a
process also loads the library and copies the host's tables (0.3 to 0.4 s
for m12i).  Everything else in a call is the particles on the GPU, whose
time varies by 10 to 20% from run to run on this laptop.

How to read these numbers:

- The GPU integrates each particle's orbit on one GPU thread, and a call
  lasts as long as its slowest orbit.  One thread is slow (about 0.4 ms per
  force evaluation in the m12i host in float64, 0.1 ms with float32
  expansions), and that, not the number of particles, is what is left of the
  m12i times above: the particles cost little on top of it until the GPU is
  full.
- In a cheap analytic host the two backends are level at 1e3 spray
  particles, and the GPU wins above.
- Loading the potential is not included: for the m12i series 2.4 s on the
  GPU and 3 s in Agama.
- This card runs float64 at 1/64 of its float32 rate.  GPUs with full-rate
  float64 have not been measured.
- The absolute times depend on the state of the laptop (power limit,
  temperature): a repeat of some rows later the same day ran 1.4 times
  slower on both the CPU and the GPU, with the same ratios (1e5 spray
  particles in the analytic host: 5.9 s against 0.96 s).

### Stream campaigns: backend and precision

Measured December 2026 on the 40 m12i GCs with the most subhalo encounters
(44-80 moving NFW perturbers each, evolving Multipole + CylSpline host with
its centre's acceleration, King progenitor, 1e4 particles, `time_total=5.1`,
same seed on both backends so particles pair one to one):

- **Use the GPU backend.** A stream took 3-5 s on the RTX 3080 Laptop GPU
  against ~200 s for Agama on 16 threads (and 234 s with 100 perturbers).
  Agama threads each stream over all cores, so even perfect scaling to a
  128-core node (~25 s per stream) stays several times slower than one
  laptop GPU. The 40 streams took 138 s (float32) / 207 s (float64) in
  total; all ~5000 streams of the catalogue would be ~4-7 GPU-hours.
- **The GPU matches Agama.** Median particle offset 1.1e-3 kpc (99th
  percentile 0.024 kpc), widths to ~4e-4, density along the stream to ~1%,
  no NaN particles.
- **Build the host and perturbers in float32** (`precision='float32'`)
  for stream campaigns on GPUs with slow float64 (consumer and most
  workstation cards). The integrator state stays float64, so only the force
  evaluation changes. float32 against float64: forces equal to Agama to the
  same digits everywhere (centre, z axis, near subhalos); particle offsets
  3e-4 kpc, below the GPU-vs-Agama difference; length, width and velocity
  dispersion to 4 significant figures; Wasserstein disturbance metrics
  within 1-4%, the size of a CPU rerun. Speed-up 1.5x per stream at 1e4
  particles and 3.5x at 1e5. On GPUs with full-rate float64 (H100, H200)
  expect ~1.2-1.5x (not measured); float64 costs little there.
- **N-body runs** (`run_simulation` with a host) can use a float32 host
  too: it matched float64 at the chaos floor (clusters) or to ~1e-5
  (dwarfs). The gain there is small at ~1e5 particles (3-5%, self-gravity
  dominates the step) and larger for small-N runs and expensive hosts.
  Keep float64 for reference and validation runs.
- **The single orbits belong on the CPU thread** (the default): the
  progenitor's rewind was ~2.5% of a stream's wall time even with 80
  perturbers; the particles on the GPU are the cost.
- **Building the perturbers:** one `PotentialGPU(type='NFW', mass=1,
  scaleRadius=1, center=(t, xyz), scale=(t, M, r_s))` per perturber, added
  to the host in one flat composite (0.2 s for ~60 perturbers). The centre's
  acceleration loads from its INI or table, never from an `agama.Potential`
  (see agama_helper).
- **CuPy setup in a conda env:** if kernels fail with "Failed to find CUDA
  headers", set `CUDA_PATH` to the env's `targets/x86_64-linux`; if nvcc then
  fails with a newer conda gcc, point it at the system compiler
  (`NVCC="nvcc -ccbin /usr/bin/g++"` or `NVCC_PREPEND_FLAGS="-ccbin
  /usr/bin/g++-13"`).

---

## Perturber potential

Both `create_particle_spray_stream` and `run_restricted_nbody` accept an
`add_perturber` dict.  The perturber is always rewound from `time_impact` to
the simulation start and then integrated forward, so the **full trajectory**
is available throughout the integration.  The progenitor orbit is rewound in
the **combined** host + perturber potential, so the subhalo's gravity is
self-consistently present during rewinding and stripping.  By default a
truncated NFW profile is used (spheroid with outer cutoff at 15 scale radii).

By default the subhalo mass is **on for the entire integration**.  If
`time_window` is provided, the mass is active only within a window of that
full width centred on `time_impact`:
`[time_impact - time_window/2, time_impact + time_window/2]`.
The activation uses sharp steps via repeated spline knots to avoid
cubic-spline ringing.

Required dict keys:

```python
add_perturber = {
    "mass": 1e9,                # M_sun
    "scaleRadius": 1.0,         # kpc
    "w_subhalo_impact": [...],  # shape (6,) phase-space at impact
    "time_impact": 11.5,        # Gyr (epoch of closest approach)
}
```

Optional dict keys:

```python
add_perturber = {
    ...
    "time_window": 2.0,    # Gyr — full width of mass-on window centred at time_impact
                           # (default: mass on for entire integration)
    "trunc_nfw": True,     # use truncated NFW profile (default True)
}
```

---

## Dynamical friction

Set `dynFric=True` to apply Chandrasekhar dynamical friction to the
progenitor orbit.  The Coulomb logarithm is computed in `'variable'` mode
by default (`ln_Lambda = log(b_max / b_min)` where `b_max = r`,
`b_min = G M / v^2`).  Provide `pot_for_dynFric_sigma` if a specific
potential should be used for the velocity-dispersion profile; otherwise
a Milky Way fallback profile is used.

On the GPU backend the orbit with friction is still integrated on the CPU
(one orbit, with SciPy), with the host force and density evaluated by the
`PotentialGPU`.  `pot_for_dynFric_sigma`, if given, is an `agama.Potential`
on both backends.
