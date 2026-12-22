# `nbody_streams.agama_helper`

Secondary utilities for fitting, storing, modifying, and loading
[Agama](https://github.com/GalacticDynamics-Oxford/Agama) expansion-based
potentials — specifically Multipole (spherical harmonic BFE) and CylSpline
(azimuthal harmonic + 2-D spline BFE) expansions.

> **Units** — `agama.setUnits(mass=1, length=1, velocity=1)` is called at
> import time (no-op if agama is not installed).  All quantities are in
> **(Msol, kpc, km/s)**; time is in kpc/(km/s) ≈ 0.978 Gyr.

```python
from nbody_streams import agama_helper as ah
```

> **Example notebook** — `examples/coef_time_axis.ipynb` walks through the
> coefficient time axis end to end (reading, manipulating, writing, FIRE
> resampling) against real FIRE fixtures.
> `examples/gpu_orbit_integration.ipynb` compares `orbit` with `agama.orbit`
> for combinations of potentials, and `examples/gpu_multipole_fit.ipynb` does
> the same for `fit_multipole_gpu` and the force, tidal tensor and density of
> the fitted expansion.

---

## Contents

- [Overview](#overview)
- [Quick-start workflow](#quick-start-workflow)
- [Source types](#source-types)
- [Coefficient dataclasses](#coefficient-dataclasses)
  - [MultipoleCoefs](#multipolecoefs)
  - [CylSplineCoefs](#cylsplinecoefs)
- [Coefficient time axis](#coefficient-time-axis)
- [Writers and materialization](#writers-and-materialization)
- [Reading API](#reading-api)
- [HDF5 I/O](#hdf5-io)
- [Loading Agama potentials](#loading-agama-potentials)
- [GPU potential evaluation (PotentialGPU)](#gpu-potential-evaluation-potentialgpu)
- [Orbit integration (orbit)](#orbit-integration-orbit)
- [Center parameter](#center-parameter)
- [FIRE helpers](#fire-helpers)
- [Comoving host frame](#comoving-host-frame)
- [Potential fitting](#potential-fitting)
- [Gotchas](#gotchas)

---

## Overview

The `agama_helper` module sits on top of Agama and provides a Python-native
workflow for the two most common expansion types, plus a GPU acceleration layer:

| Expansion | Agama type | File extension | Use case |
|---|---|---|---|
| Multipole | `Multipole` | `.coef_mult` | Dark matter halos, spheroidal components |
| CylSpline | `CylSpline` | `.coef_cylsp` | Stellar discs, baryonic components |

The design separates four concerns:

```
read_*        ->  MultipoleCoefs / CylSplineCoefs   (structured in-memory data)
write_*       ->  HDF5 archives                     (compact storage)
load_*        ->  agama.Potential  (default)         (ready for CPU orbit integration)
              ->  PotentialGPU    (gpu=True)          (GPU-accelerated, drop-in replacement)
PotentialGPU  ->  GPU potential from any source      (type=, file=, dataclass, agama.Potential)
```

---

## Quick-start workflow

### 1 — Fit and save coefficient files

```python
snap = ah.create_snapshot_dict(pos_dark, mass_dark, pos_star, mass_star)
ah.fit_potential(snap, nsnap=90, rmax_sel=300.0, save_dir="potential/")
```

### 2 — Pack text files into HDF5

```python
import numpy as np

ah.write_snapshot_coefs_to_h5(
    snapshot_ids=range(90, 101),
    coef_file_patterns=[
        "potential/{snap:03d}.dark.none_8.coef_mult",
        "potential/{snap:03d}.bar.none_8.coef_cylsp",
    ],
    h5_output_paths=["MW_mult.h5", "MW_cylsp.h5"],
    times=np.linspace(6.0, 14.0, 11),   # embed for load_agama_evolving_potential
)
```

### 3 — Inspect and modify coefficients

```python
mc = ah.read_coefs("potential/090.dark.none_8.coef_mult")
print(mc.lmax, mc.l_values)       # 8  [0, 2, 4, 6, 8]
print(mc.total_power(2))          # quadrupole power

# Keep only monopole and quadrupole (all m)
mc_axi = mc.zeroed([0, 2])

# Keep specific (l, m) pairs
mc_sel = mc.zeroed([(0, 0), (2, 0), (2, 2)])
```

### 4 — Load Agama potential

```python
pot     = ah.load_agama_potential("potential/090.dark.none_8.coef_mult")
pot     = ah.load_agama_potential("MW_mult.h5", group_name="snap_090")
pot     = ah.load_agama_potential(mc_axi)                 # from dataclass
pot_ev  = ah.load_agama_evolving_potential("MW_mult.h5")  # time-evolving
pot_ev  = ah.load_agama_evolving_potential("MW_mult.ini") # native .ini
```

---

## Source types

All `read_*` and `load_*` functions transparently accept three (or four) source forms:

| Form | Example | Notes |
|---|---|---|
| Plain-text file | `"potential/090.dark.none_8.coef_mult"` | Agama's native export format |
| HDF5 archive | `"MW_mult.h5"` + `group_name="snap_090"` | Written by `write_coef_to_h5` |
| Raw string | `mc.to_coef_string()` | Result of `.to_coef_string()` or any prior read |
| Coef dataclass | `mc` (a `MultipoleCoefs`) | `load_agama_potential` only |

Detection is automatic — no need to specify the type.

---

## Coefficient dataclasses

### `MultipoleCoefs`

```python
@dataclass
class MultipoleCoefs:
    R_grid   : np.ndarray          # (nR,)      radial grid [kpc]
    lm_labels: list[tuple[int,int]]# [(l,m)...] ordered column labels
    phi      : np.ndarray          # (nR, n_lm) or (nR, n_lm, nt)  Phi_{l,m}(r)
    dphi_dr  : np.ndarray | None   # same shape as phi (None if absent)
    metadata : dict = field(default_factory=dict)   # header key/value pairs
    times    : np.ndarray | None = None             # (nt,); None = no time axis
```

`times` is the last field, defaulting to `None`, so every existing positional
construction (`MultipoleCoefs(R_grid, lm_labels, phi, dphi_dr, metadata)`)
keeps working unchanged. See [Coefficient time axis](#coefficient-time-axis).

**Properties:**

| Property | Type | Description |
|---|---|---|
| `.lmax` | `int` | Maximum l order present |
| `.l_values` | `list[int]` | Sorted unique l values |
| `.m_values` | `list[int]` | Sorted unique m values (includes negatives) |

**Methods:**

#### `radial_power(l, use_quadrature=True) -> ndarray`

Power spectrum for harmonic order *l* at each radial grid point.

```python
r_power = mc.radial_power(2)          # shape (nR,), co-indexed with mc.R_grid
```

#### `total_power(l, use_quadrature=True) -> float`

Total power for harmonic order *l* summed over all radial bins.

```python
q_power = mc.total_power(2)           # scalar
```

#### `zeroed(keep_lm) -> MultipoleCoefs`

Return a copy with all (l, m) terms **not** in `keep_lm` zeroed.
Negative-m counterparts are included automatically.

```python
# By l order (keep all m for those l)
mc_axi = mc.zeroed([0, 2, 4])

# By specific (l, m) pairs
mc_sel = mc.zeroed([(0, 0), (2, 0)])

# Mixed
mc_mix = mc.zeroed([0, (2, 0), (2, 2)])
```

Passing anything other than `int` or `(int, int)` tuples raises `TypeError`.
Passing an `l` value not present in the expansion emits a `UserWarning`.

#### `to_coef_string() -> str`

Serialise back to Agama's plain-text Multipole format.  Round-trippable:
`read_coefs(mc.to_coef_string())` returns an equivalent dataclass.

---

### `CylSplineCoefs`

```python
@dataclass
class CylSplineCoefs:
    m_values : list[int]                  # azimuthal orders present (sorted)
    R_grid   : np.ndarray                 # (nR,) cylindrical R grid [kpc]
    z_grid   : np.ndarray                 # (nz,) vertical grid [kpc]
    phi      : dict[int, ndarray]         # phi[m] shape (nR, nz) or (nR, nz, nt)
    metadata : dict = field(default_factory=dict)
    dphi_dR  : dict[int, ndarray] | None = None   # same shapes as phi; None if absent
    dphi_dz  : dict[int, ndarray] | None = None   # same shapes as phi; None if absent
    times    : np.ndarray | None = None           # (nt,); None = no time axis
```

A real `Potential.export()` carries `#Phi`, `#dPhi/dR` and `#dPhi/dz`
sections; `dphi_dR`/`dphi_dz` are populated from those and are `None` when the
source only had `#Phi` (see [Gotchas](#gotchas)). `times` is the last field,
defaulting to `None` — see [Coefficient time axis](#coefficient-time-axis).

#### `zeroed(keep_m, include_negative=True) -> CylSplineCoefs`

Return a copy with all m tables **not** in `keep_m` zeroed.

```python
cc_axi  = cc.zeroed([0])           # axisymmetric only
cc_sel  = cc.zeroed([0, 2, 4])     # keep m=0,+/-2,+/-4
cc_nopm = cc.zeroed([0, 2], include_negative=False)  # keep m=0,2 only
```

#### `to_coef_string() -> str`

Serialise back to Agama's CylSpline text format.

---

## Coefficient time axis

`MultipoleCoefs` and `CylSplineCoefs` hold **either a single snapshot or a
whole time series**, in the same class. Time, when present, is always the
**last** array axis, and is always **optional**. There is no separate series
class and no separate series reader — a single-snapshot read behaves exactly
as it always has (`times is None`), and every multi-snapshot form (see
[Reading API](#reading-api)) returns the same dataclass with a trailing time
axis attached.

| field | no time axis | with time axis |
|---|---|---|
| `MultipoleCoefs.phi` | `(nR, n_lm)` | `(nR, n_lm, nt)` |
| `MultipoleCoefs.dphi_dr` | `(nR, n_lm)` or `None` | `(nR, n_lm, nt)` or `None` |
| `CylSplineCoefs.phi[m]` | `(nR, nz)` | `(nR, nz, nt)` |
| `CylSplineCoefs.dphi_dR[m]` | `(nR, nz)` or `None` | `(nR, nz, nt)` or `None` |
| `CylSplineCoefs.dphi_dz[m]` | `(nR, nz)` or `None` | `(nR, nz, nt)` or `None` |
| `times` | `None` | `(nt,)` |

`times` is the **last** dataclass field, defaulting to `None`, so existing
positional construction of either class is unaffected.

### Introspection properties

| Property | Type | Description |
|---|---|---|
| `.has_time_axis` | `bool` | `True` iff `times is not None` |
| `.n_times` | `int \| None` | `len(times)`, or `None` without a time axis |

### Methods (both classes unless noted)

#### `copy() -> MultipoleCoefs \| CylSplineCoefs`

Deep copy — no array, list or dict is shared with the original (including
`times`).

#### `snapshot(i) -> MultipoleCoefs \| CylSplineCoefs`  (alias: `obj[i]`)

Time-less view at time index *i* (negative indices allowed). The result
**shares memory** with the parent — every returned array is a NumPy view — so
writing through it edits the parent. Call `.copy()` on the result for an
independent object. Raises if the object has no time axis.

```python
s3 = ser.snapshot(3)     # == ser[3]
s3.phi.base is ser.phi   # True -- a view, not a copy
```

#### `column(l, m) -> int`  (Multipole only)

Index of the `(l, m)` column in `phi`, `dphi_dr` and `lm_labels`. Raises
`KeyError` if the pair is absent.

```python
idx = ser.column(2, 2)
ser.phi[:, idx, :] *= 1.5     # arbitrary manual surgery on one harmonic
```

#### `validate() -> None`

Assert internal shape consistency between the grids/labels, `phi`,
`dphi_dr`/`dphi_dR`/`dphi_dz` and `times`, naming the offending field on
failure. **Direct field assignment is legal** — `validate()` is what catches
the damage afterwards, and it runs automatically at the top of every write and
materialize entry point (`to_coef_string`, `to_coef_strings`, `to_coef_files`,
`to_h5`, `to_evolving_ini`, `materialize_potential`).

```python
ser.phi = ser.phi[:, :-1]   # drop a column by hand -- now inconsistent
ser.validate()              # ValueError naming MultipoleCoefs.phi and its shape
```

#### `with_times(times, *, phi=None, dphi_dr=None) -> MultipoleCoefs`
#### `with_times(times, *, phi=None, dphi_dR=None, dphi_dz=None) -> CylSplineCoefs`

Attach or relabel the time axis. **Nothing is interpolated, smoothed or
resampled here** — compute your own time-resampled arrays (or use
[`spline_resample_coefs`](#fire-helpers)) and attach the result.

- Omitting `phi` only **relabels** an existing time axis: `len(times)` must
  equal the current `n_times`.
- Supplying `phi` **attaches or replaces** the time axis: `len(times)` may
  differ freely from the current `n_times`.
- `MultipoleCoefs.phi` must be `(nR, n_lm, nt)` — the leading two axes must
  match the existing `R_grid`/`lm_labels` exactly; grids are never
  interpolated.
- `CylSplineCoefs.phi`/`dphi_dR`/`dphi_dz` are **dicts keyed by exactly the
  existing `m_values`** (not a stacked array), each entry `(nR, nz, nt)`.
- `dphi_dr` (or `dphi_dR`/`dphi_dz`) is required alongside `phi` whenever the
  object already carries one — there is no way to silently drop a derivative
  block via `with_times`.

```python
new_phi = my_spline(mc.phi, old_times, new_times)      # your resampling code
new_dphi = my_spline(mc.dphi_dr, old_times, new_times)
ser2 = mc.with_times(new_times, phi=new_phi, dphi_dr=new_dphi)
```

### Module-level: `stack_coefs(items, times) -> MultipoleCoefs | CylSplineCoefs`

Stack time-less snapshots into one object carrying a time axis.

```python
c0 = mc.copy()
c1 = mc.copy()
c1.phi = c1.phi * 2.0
c1.dphi_dr = c1.dphi_dr * 2.0
ser = ah.stack_coefs([c0, c1], times=[0.0, 1.0])
ser.phi.shape   # (nR, n_lm, 2)
```

**Grids and labels are never interpolated or reconciled.** Stacking snapshots
whose `R_grid`, `z_grid`, `lm_labels`, `m_values` or header `metadata` differ
is a hard `ValueError`, and mixing `MultipoleCoefs` with `CylSplineCoefs` is a
hard `TypeError`. Each item must itself be time-less; stacking an
already-series object raises.

### `radial_power` / `total_power` with a time axis

The **meaning** of the quantity is unchanged — only a trailing time axis is
appended when present:

```python
mc.radial_power(2).shape    # (nR,)       -- no time axis
mc.total_power(2)           # float       -- no time axis

ser.radial_power(2).shape   # (nR, nt)    -- with a time axis
ser.total_power(2).shape    # (nt,)       -- with a time axis
```

---

## Writers and materialization

Both coefficient classes can turn themselves back into live potentials or
on-disk files, iterating over every time sample when a time axis is present.

### `materialize_potential(*, center=None, interp_linear=True, gpu=False)`

Build a live potential from the *current* (possibly hand-edited) arrays.
Without a time axis this delegates to `load_agama_potential` (see
[Loading Agama potentials](#loading-agama-potentials)); with one it delegates
to `load_agama_evolving_potential` using `times=self.times`. Either way
`validate()` runs first.

```python
pot = ser.materialize_potential()                 # agama.Potential (Evolving)
pot = ser.materialize_potential(gpu=True)          # EvolvingPotentialGPU
pot = mc.materialize_potential()                   # no time axis -> single snapshot
```

### `to_coef_string(t=None) -> str`

Serialise one snapshot. `t` is **required** when the object carries a time
axis and **rejected** (`ValueError`) when it does not.

```python
s3 = ser.to_coef_string(t=3)     # one time index
mc.to_coef_string()              # time-less object, no t=
```

### `to_coef_strings() -> list[str]`

Serialise every time sample — a one-element list when there is no time axis.

### `to_coef_files(out_dir, name_fmt="snap_{i:04d}{ext}") -> list[str]`

Write one plain-text coefficient file per time sample. `name_fmt` receives
`i` (time index) and `ext` (`.coef_mult` or `.coef_cylsp`); it must produce a
distinct name per sample or a `ValueError` is raised (a fixed name is fine for
a time-less object, since there is only one sample).

### `to_h5(path, group_fmt="snap_{i:04d}", dataset_name="coefs", overwrite=True, write_times=True) -> str`

Write every time sample into one HDF5 archive, in the layout produced by
`write_snapshot_coefs_to_h5` — round-trips through
`read_coefs(path, group_name="all")`. **Appends** to an existing archive
(groups from an earlier, longer write survive); delete the file first for a
clean archive. `group_fmt` must contain `{i}` or raises, same as `name_fmt`
above. `write_times=False` skips the root `"times"` dataset (ignored without
a time axis).

### `to_evolving_ini(ini_path, out_dir=None, interp_linear=True) -> str`

Write the per-snapshot coefficient files plus an Agama `Evolving` `.ini`.
Requires a time axis (`ValueError` otherwise — an Evolving config is a list of
`(time, file)` pairs). `out_dir` defaults to `ini_path`'s parent; file names
are prefixed with the `.ini` stem.

```python
ser.to_h5("series.h5")                 # round-trips via group_name="all"
ser.to_evolving_ini("series.ini")      # native Agama Evolving config
```

---

## Reading API

### `read_coefs(source, group_name="snap_000", dataset_name="coefs", times=None)`

Unified entry point.  Auto-detects expansion type from the file header.
`read_mult_coefs` and `read_cylspl_coefs` share this exact signature — only
the expansion type is fixed instead of auto-detected. A single-group read
returns exactly what it always has (`times is None`); any multi-snapshot form
returns the same dataclass with a trailing time axis attached.

```python
mc  = ah.read_coefs("potential/090.dark.none_8.coef_mult")
cc  = ah.read_coefs("potential/090.bar.none_8.coef_cylsp")
mc  = ah.read_coefs("MW_mult.h5",  group_name="snap_090")
cc  = ah.read_coefs("MW_cylsp.h5", group_name="snap_090")
mc  = ah.read_coefs(mc.to_coef_string())   # from raw string
```

Returns `MultipoleCoefs` or `CylSplineCoefs`.

**`group_name`** selects HDF5 groups:

| Form | Result |
|---|---|
| plain `str` (default `"snap_000"`) | **one** group; no time axis (unchanged default behaviour) |
| `"all"` | every group in the archive, numerically sorted (`"snap_0042"` sorts as 42); time axis present |
| sequence of `str` | exactly those groups, in the given order; time axis present |

**`source`** additionally accepts two more forms, for which `group_name` is
**refused** (a `ValueError`, not silently ignored) since it has no meaning:

- An Agama Evolving `.ini` path — every listed snapshot is read.
- A sequence of file paths / raw coef strings / coef objects, in the given
  order — `np.sort(glob(...))` or a generator both work.

```python
ser = ah.read_coefs("MW_mult.h5", group_name="all")                # whole archive
ser = ah.read_coefs("MW_mult.h5", group_name=["snap_090", "snap_095"],
                     times=[6.0, 6.5])
ser = ah.read_coefs("potential/MW_mult.ini")                        # times from the .ini
ser = ah.read_coefs(sorted(glob("potential/*.coef_mult")), times=t_gyr)
```

**`times`** resolves in this order: the explicit argument, then the `.h5`
root `"times"` dataset, then the `.ini` timestamps. If a time axis is
requested and none of those yield times, this **raises** — an index-based
axis is never invented. The root `"times"` dataset is co-indexed with the
archive's numerically sorted group order, so an explicit `group_name` that
subsets or reorders the archive still gets each group's own time, not the
time at its position in the request.

### `read_coef_string(source, group_name="snap_000", dataset_name="coefs") -> str`

Return the raw UTF-8 coefficient text without parsing it.  Useful when you
want to inspect the raw format or pass it to another tool.

---

## HDF5 I/O

### `write_coef_to_h5(h5_path, coef_string, group_name="snap_000", dataset_name="coefs", overwrite=False, metadata=None)`

Store a single coefficient string in an HDF5 group.

```python
ah.write_coef_to_h5(
    "MW_mult.h5",
    Path("potential/090.dark.none_8.coef_mult").read_text(),
    group_name="snap_090",
    metadata={"lmax": 8, "snap": 90},
)
```

### `write_snapshot_coefs_to_h5(snapshot_ids, coef_file_patterns, h5_output_paths, group_fmt="snap_{snap:03d}", dataset_name="coefs", overwrite=True, encoding="utf-8", times=None)`

Batch-write many snapshots.  One HDF5 file per entry in `coef_file_patterns`.

```python
ah.write_snapshot_coefs_to_h5(
    snapshot_ids=range(90, 101),
    coef_file_patterns=[
        "potential/{snap:03d}.dark.none_8.coef_mult",
        "potential/{snap:03d}.bar.none_8.coef_cylsp",
    ],
    h5_output_paths=["MW_mult.h5", "MW_cylsp.h5"],
    times=np.linspace(6.0, 14.0, 11),   # embed for load_agama_evolving_potential
)
```

When `times` is provided, a root-level `"times"` dataset is written to each
HDF5 file.  `load_agama_evolving_potential` reads this automatically when
`times` is not passed explicitly.

**HDF5 structure produced:**

```
MW_mult.h5
+-- times          (float64 array, len = n_snapshots)
+-- snap_090/
|   +-- coefs      (scalar UTF-8 string)
+-- snap_091/
|   +-- coefs
...
```

---

## Loading Agama potentials

### `load_agama_potential(source, group_name="snap_000", dataset_name="coefs", center=None, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`

Load a **single-snapshot** potential.  By default returns `agama.Potential`;
pass `gpu=True` for a GPU-accelerated drop-in replacement.

```python
# --- CPU (agama.Potential) ---
pot = ah.load_agama_potential("potential/090.dark.none_8.coef_mult")
pot = ah.load_agama_potential("MW_mult.h5", group_name="snap_090")
pot = ah.load_agama_potential(mc.zeroed([0, 2]))   # from modified dataclass

# With in-memory harmonic filtering (Multipole)
pot = ah.load_agama_potential("MW_mult.h5",
                               group_name="snap_090",
                               keep_lm_mult=[0, 2])    # all m for l=0,2
pot = ah.load_agama_potential("MW_mult.h5",
                               group_name="snap_090",
                               keep_lm_mult=[(0,0),(2,0)])  # specific pairs

# With in-memory filtering (CylSpline)
pot = ah.load_agama_potential("MW_cylsp.h5",
                               group_name="snap_090",
                               keep_m_cylspl=[0, 2])

# --- GPU (PotentialGPU) ---
pot_gpu = ah.load_agama_potential("potential/090.dark.none_8.coef_mult", gpu=True)
pot_gpu = ah.load_agama_potential("potential/090.bar.none_8.coef_cylsp", gpu=True)
pot_gpu = ah.load_agama_potential("MW_mult.h5", group_name="snap_090", gpu=True)
pot_gpu = ah.load_agama_potential(mc.zeroed([(0,0),(2,0)]), gpu=True)

# Filtering still applies before GPU construction
pot_gpu = ah.load_agama_potential("MW_mult.h5", group_name="snap_090",
                                   keep_lm_mult=[0, 2], gpu=True)

# center= wraps in ShiftedPotentialGPU (array, not file path)
pot_gpu = ah.load_agama_potential("MW_mult.h5", gpu=True,
                                   center=np.array([1.0, 0.0, 0.0]))
pot_gpu = ah.load_agama_potential("MW_mult.h5", gpu=True,
                                   center=lmc_trajectory[:, :4])  # (T,4) [t,x,y,z]
```

**Type-safety:**
- Passing `keep_lm_mult` to a CylSpline source raises `TypeError`.
- Passing `keep_m_cylspl` to a Multipole source raises `TypeError`.
- Passing an Evolving config raises `TypeError` — use `load_agama_evolving_potential`.

All temporary files are removed in a `finally` block (even on failure).

---

### `load_agama_evolving_potential(source, times=None, *, group_names=None, dataset_name="coefs", center=None, interp_linear=True, keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, gpu=False)`

Build a **time-evolving** potential from an HDF5 archive, a native Agama
Evolving `.ini` file, a coefficient object that already carries a time axis,
or a sequence of coef objects / paths / raw coef strings.

```python
# --- CPU (agama.Potential) ---
pot_ev = ah.load_agama_evolving_potential("MW_mult.h5")
pot_ev = ah.load_agama_evolving_potential("MW_mult.h5",
                                           times=np.linspace(6, 14, 11))
pot_ev = ah.load_agama_evolving_potential("potential/MW_mult.ini")
pot_ev = ah.load_agama_evolving_potential("MW_mult.h5", keep_lm_mult=[0])
pot_ev = ah.load_agama_evolving_potential("MW_cylsp.h5", keep_m_cylspl=[0, 2])

# --- From a coefficient object carrying a time axis ---
ser = ah.read_coefs("MW_mult.h5", group_name="all")
pot_ev = ah.load_agama_evolving_potential(ser)          # times taken from ser.times
pot_ev = ah.load_agama_evolving_potential(ser, times=my_times)  # overrides ser.times

# --- GPU (EvolvingPotentialGPU) ---
pot_ev = ah.load_agama_evolving_potential("MW_mult.h5", gpu=True)
pot_ev = ah.load_agama_evolving_potential("MW_mult.h5",
                                           times=np.linspace(6, 14, 11),
                                           keep_lm_mult=[0, 2], gpu=True)
pot_ev = ah.load_agama_evolving_potential(ser, gpu=True)   # skips the text round-trip
```

With `gpu=True` the function builds one `PotentialGPU` per snapshot and
returns an `EvolvingPotentialGPU` with linear time-interpolation (controlled
by `interp_linear`).  All filtering is applied before GPU construction.  When
`source` is a coefficient object, the GPU path feeds its arrays straight to
the GPU builders (`_build_multipole_data`/`_build_cylspline_data`), skipping
the text round-trip entirely — more precise than the string path (which
truncates through `%.13g`/`%.14g`), not merely faster.

A coefficient object with **no** time axis (`times is None`) raises
`TypeError` — use `load_agama_potential` for that, or attach one first with
`with_times()` / `stack_coefs()` / `read_coefs(..., group_name="all")`.

**Agama `.ini` format** (parsed automatically):

```ini
[Potential]
type = Evolving
interpLinear = True
Timestamps
6.0   /path/to/snap_090.coef_mult
6.8   /path/to/snap_091.coef_mult
...
```

Relative paths in the `.ini` are resolved relative to the `.ini` file's
directory.

---

### `create_evolving_ini(times, coef_paths, output_path, interp_linear=True) -> str`

Write an Agama Evolving `.ini` from explicit file paths.

```python
ini_path = ah.create_evolving_ini(
    times=np.linspace(6, 14, 11),
    coef_paths=[f"potential/{i:03d}.dark.none_8.coef_mult" for i in range(90, 101)],
    output_path="potential/MW_mult_evolving.ini",
)
```

---

## GPU potential evaluation (PotentialGPU)

`PotentialGPU` is a GPU-accelerated drop-in for `agama.Potential` that targets
N ≥ 50 k particles where GPU throughput gives a 5–10× speedup.  It is
importable directly or reached via `load_agama_potential(gpu=True)`.

```python
from nbody_streams.agama_helper import PotentialGPU
```

### Supported types

| Source | GPU class |
|---|---|
| Multipole `.coef_mul` / `.coef_mul_DR` | `MultipolePotentialGPU` |
| CylSpline `.coef_cylsp_DR` | `CylSplinePotentialGPU` |
| Analytic: `NFW`, `Plummer`, `Hernquist`, `Isochrone` | Direct CuPy kernel |
| Analytic: `MiyamotoNagai`, `LogHalo`/`Logarithmic` | Direct CuPy kernel |
| Analytic: `DehnenSpherical` (γ ∈ [0,2)) | Direct CuPy kernel |
| Analytic: `UniformAcceleration` (constant or time-dependent) | Direct CuPy kernel |
| `Disk` | `CompositePotentialGPU(DiskAnsatzGPU + MultipolePotentialGPU)` |
| `Spheroid`, `King` | Agama CPU export → `MultipolePotentialGPU` |
| `Spheroid`, `NFW`, `Dehnen` with a time table for `axisRatioY`/`axisRatioZ`/`mass`/`densityNorm` | `SpheroidPotentialGPU` (direct from the density) |
| Multi-component `.ini` / any text file with `[Potential]` | `CompositePotentialGPU` |
| `EvolvingPotentialGPU` | Linear lerp of snapshot GPU potentials |

### Single precision: `precision=`

Every analytic class (`NFW`, `Plummer`, `Hernquist`, `Isochrone`,
`MiyamotoNagai`, `LogHalo`, spherical `Dehnen`, `DiskAnsatz`,
`UniformAcceleration`) and `SpheroidPotentialGPU` take
`precision='float64'` (default) or `'float32'`, also through the factory:

```python
host = PotentialGPU(type='NFW', mass=1e12, scaleRadius=15, precision='float32')
host.precision            # 'float32'
```

The kernels read the float64 `(N,3)` positions, convert to the chosen type in
registers (like the tree code's `(float)(p - c)` recentring), and write
float64 results, so the interface is the same in both modes. They also return
the force and `-Hessian` directly: there is no separate cast or negation pass.

| | float64 | float32 |
|---|---|---|
| error vs float64 (Φ, force, Hessian) | — | ~1e-7 typical, ≤ 2e-6 |
| NFW force, 1e6 particles (RTX 3080 Laptop) | 0.79 ms | 0.13 ms |
| Dehnen force (`pow`-bound) | 1.4 ms | 0.12 ms |
| force + Hessian, any model | 0.4-3.3 ms | ~0.31 ms |

float32 runs at the memory-bandwidth floor (~0.12 ms per 1e6 forces) for
every model. FP64 runs at 1/64 of the FP32 rate on consumer and L40-class
GPUs, and at 1/2 on H100/H200. Every timing in this document is from the
former kind (RTX 3080 Laptop): what float32 gains on a GPU with full-rate
FP64 has not been measured.

**Accuracy.** In a host potential the float32 error is a noise floor of
~1e-7 |F_host|. Differences of the host force over a separation d (the
tidal field) carry ~1e-7 R/d relative error, but against a cluster's own
gravity at its tidal radius this is ~1e-5 for 1e4-1e5 Msun at 20-100 kpc in
m12i, far below the tree's force error. The formulas were rewritten where
float32 (and to a lesser degree float64) loses digits to cancellation:

* NFW force/Hessian at r << rs: a series in `w = s/(1+s)` below
  `s = r/rs = 1` (float32) / 0.25 (float64); the old closed form lost
  ~eps/s (2e-11 at r = 1 pc in float64).
* Cusp Hessians (NFW, Hernquist, Dehnen) as `D2 n n + B (1 - n n)`, so the
  radial component does not cancel at r << a.
* `DiskAnsatz` `H(z) = (h/2)(e^-u - 1 + u)` as a series for `u < 1` (the old
  form was 1e-2 off in float64 at |z| < 1e-3 h).
* Dehnen Φ as `expm1(-(2-γ) log1p(a/r))` at r >> a; isochrone density
  without the `r >> b` cancellation.

Float32 `exp(-r/hr)` in `DiskAnsatz` still carries ~eps r/hr, i.e. ~1e-6 at
r = 30 kpc (1e-5 at 200 kpc), where that term is negligible.

float32 also has a range. The force derivatives and the density go through
r^5 (D^3 S^5 in `MiyamotoNagai`), which leaves the floats for lengths below
~3e-8 or above ~3e7 kpc (the disk density is returned as 0 beyond ~6e4 kpc,
where it is ~1e-16 Msun/kpc^3); the potential and the force keep their ~1e-7
there. At r = 0 itself every model returns its central potential and zero
force in both precisions, as Agama does (spherical `Dehnen` with γ > 1
returned NaN there until 2026-12).

**Multipole: mixed precision.** `MultipolePotentialGPU(precision='float32')`
(also `PotentialGPU(file=..., precision='float32')`, every component of an
INI file or composite, `load_agama_potential(..., gpu=True,
precision='float32')`, and the types Agama builds as a Multipole: static
`Spheroid`, `King`, `Disk`, triaxial or γ=2 `Dehnen`) splits the work. With
Agama's log-scaling every l > 0 coefficient is stored as the ratio
Φ_lm/Φ_0, so

    Φ = C0 (MUL0 Y00 + S),           S = Σ ratio_lm Y_lm T_m
    dΦ/dln r = dC0 (MUL0 Y00 + S) + C0 S_r,   dΦ/dθ = C0 S_θ, ...

r, log r, the radial cell, the l = 0 spline and its log-scaling inverse
(which cancels), the extrapolation off the grid and the final combination
stay float64; the l > 0 sums (Legendre and cos/sin(mφ) recurrences, the
quintic splines from a float copy of the table) run in float32. The sums are
the non-spherical correction, ~7% of the force for m12i, so the error is
~1e-7 times that. Hessian and density stay float64.

m12i z = 0 DM halo, 1e6 particles at 1-200 kpc, RTX 3080 Laptop:

| | lmax = 4 | lmax = 8 |
|---|---|---|
| force, float64 | 12.1 ms | 33.5 ms |
| force, float32 (mixed) | 2.1 ms | 3.7 ms |
| force error vs float64, median / max | 1e-8 / 1e-7 | 1.4e-8 / 1.4e-7 |
| tidal ΔF over 1 pc at 40 kpc, median | 4e-4 | 7e-4 (pure float32: 4e-3) |

float32 needs |m| ≤ 28 (PREFACT[m] underflows float beyond).

**CylSpline: mixed precision.** Same idea: the m = 0 harmonic is stored as
log(-Φ_0) and the others as Φ_m/Φ_0, so Φ = Φ_0 (1 + Σ ratio_m trig_m). The
asinh coordinates, grid search, m = 0 patch and its `exp`, the outer
asymptotic region and the combination stay float64; the m ≠ 0 bicubic
patches (from a float copy of the node table) and the Fourier sums run in
float32. Both precisions now compute the cell geometry once per particle
rather than per harmonic and take cos/sin(mφ) from a recurrence started at
x/R, y/R (the old kernel called `atan2` plus `cos`/`sin` per harmonic).
Axisymmetric files (`axi_*`, m = 0 only) gain nothing from float32.

m12i z = 0 baryons, 1e6 particles at 1-200 kpc, RTX 3080 Laptop:

| | mmax = 4 | mmax = 8 | axisymmetric |
|---|---|---|---|
| force, before | 12.8 ms | 21.7 ms | 3.3 ms |
| force, float64 now | 7.9 ms | 14.6 ms | 3.2 ms |
| force, float32 (mixed) | 3.1 ms | 3.5 ms | 3.0 ms |
| force error vs float64, median / max | 2e-9 / 1e-6 | 2e-9 / 1e-6 | — |

The largest float32 errors sit within 10 pc of the centre, where the force
goes through zero: 2e-7 typical and up to 6e-5 there (sampled down to
0.1 pc).

**Agreement with Agama** (float64; m12i `none_8` and `axi_4`, pointwise, on
the grid): potential ~1e-15, force 1e-14 typical / ≤ 2e-11, Hessian 1e-13
typical / ≤ 4e-8, at nodes, between nodes and in the disk plane (also at
|z| of 1e-300 to 1e-9 kpc on either side of it). `density()` is
+trace(Hessian)/4πG and equals Agama's to 1e-7 of the largest term of the
trace; until 2026-12 it had the opposite sign. Until
2026-11-15 the force was 1e-4 to 2e-3 off (0.5% in the inner disk, up to 9%
off the grid) because the outer-asymptote fit used a broken Legendre
recurrence; that also set the wrong `Rscale` (the asinh scale of the spline
coordinates: 7.05 instead of 1.98 kpc for m12i), so it reached every point.

**Off the grid the GPU deliberately differs from Agama.** Both fit the same
PowerLaw multipole (l ≤ 8, all m) to the grid boundary, but Agama then
evaluates only its m = 0, even-l terms: `PowerLawMultipole` takes its (l, m)
set from the `U` array, which CylSpline's `determineAsympt` passes as zeros,
so the asymptote gets full symmetry (agama 1.0.160 and current GitHub).
That drops the non-axisymmetric and z-asymmetric part of the potential
beyond the grid. The GPU keeps all terms: the potential jump across the grid
edge drops from 5.6e-3 to 4.3e-4 (median; max 4.1e-2 → 7.5e-3) for m12i,
and the GPU minus those extra terms equals Agama to 1e-15. Beyond the grid
the two then differ by ~1% (up to 10% for m12i `none_8`; identical for
axisymmetric, z-symmetric files). `Rscale` still uses Agama's terms
(`Mtot` from its asymptote on the z axis at `R_max`), because the spline
interpolation, and so agreement on the grid, depends on it.

On the z axis every quantity is the limit approached along +x (the azimuth
that `atan2(0, 0)` gives): on the grid the m ≠ 0 harmonics vanish with zero
slope at R = 0 and contribute `f''` terms to Hxx, Hyy, Hxy (exact for
m = 2); off the grid the expansion is smooth and is averaged at x = ±1e-6 r.
Agama's own axis Hessian is wrong (it returns `Hxx = Hyy = Hxy`).

The CylSpline module is compiled with `-Xptxas -O0` only on compute
capability ≥ 9.0, the workaround for a Hopper ptxas miscompile; earlier
GPUs (RTX 30xx, L40) keep the optimizer, which on the 3080 is 17% (float64)
and 80% (float32) faster.

**Whole m12i host** (DM Multipole lmax = 8 + baryon CylSpline mmax = 8),
1e6 particles: 47.1 ms → 6.6 ms per force call, deviation 7e-9 (median),
4e-7 (max); a
GPU-tree step with that host goes from 75.5 to 38.0 ms.
`run_simulation`'s `precision=` sets the self-gravity only: set the host's
precision on the potential.

### Rotation modifiers: `orientation=` and `rotation=`

GPU counterparts of Agama's `orientation=` (`TiltedPotentialGPU`) and `rotation=`
(`RotatingPotentialGPU`), matching Agama to 1e-12 for potential, force and force
derivatives:

| keyword | meaning |
|---|---|
| `orientation=[a, b, g]` | static z-x-z Euler angles: `Phi(x) = Phi_in(R^T x)`, `R = Rz(a) Rx(b) Rz(g)`; `[0, b, 0]` is a rotation by `b` about x |
| `rotation=angle` | constant angle about z (Agama semantics: *not* a pattern speed) |
| `rotation=[[t, angle], ...]` | time-dependent angle; regularized natural cubic spline, linear extrapolation (as `center=`) |

Given together, modifiers nest as in Agama: scale, rotation, orientation, center
(innermost first). A **time-dependent rotation about an arbitrary axis** is a
conjugation, e.g. a tilt `theta(t)` about x:

```python
inner = PotentialGPU(halo_coefs, orientation=[0, np.pi/2, np.pi/2])
halo  = PotentialGPU(PotentialGPU(inner, rotation=t_theta_table),
                     orientation=[-np.pi/2, -np.pi/2, 0])
# == Phi_halo(R_x(theta(t))^T x); identical nesting works in agama.Potential(potential=...)
```

Stacked rotation modifiers collapse into one 3x3 matrix (`.matrix(t)`), so the
cost per call is two (N,3)x(3,3) products plus the inner evaluation.

### Time-dependent shapes: `SpheroidPotentialGPU`

A triaxial halo whose axis ratios change during the run. Agama has no such
model, so a time table for the shape is evaluated directly from the density
instead of through an Agama Multipole. **The static route is unchanged:**
`PotentialGPU(type='Spheroid', axisRatioZ=0.6, ...)` still builds the Agama
Multipole; only a *table* switches to the direct kernel.

```python
q_t = [[0.0, 0.5], [3.0, 0.7], [6.0, 0.9]]          # [t, z/x]: rounding up
halo = PotentialGPU(type='NFW', mass=1e12, scaleRadius=15,
                    axisRatioY=0.85, axisRatioZ=q_t)
halo = PotentialGPU(type='Spheroid', densityNorm=1e7, scaleRadius=15, alpha=1, beta=3,
                    gamma=1, outerCutoffRadius=300, axisRatioZ=q_t)
halo = PotentialGPU(type='Dehnen', mass=1e12, scaleRadius=15, gamma=1.5,
                    axisRatioZ=q_t, rotation=[[0, 0], [6, 1.2]])   # modifiers compose

from nbody_streams.agama_helper._spheroid import SpheroidPotentialGPU
halo = SpheroidPotentialGPU(mass=1e12, scaleRadius=15, beta=3, axisRatioZ=q_t, nodes=64)
halo.shape(t)    # (p, q) at t
halo.rho0(t)     # density normalisation at t
```

| keyword | meaning |
|---|---|
| `axisRatioY`, `axisRatioZ` | `p = y/x`, `q = z/x`: scalar, `(T,2)` `[t, value]` (regularized natural cubic spline, as `center=`), or `(T,3)` `[t, value, dvalue/dt]` (Hermite) |
| `mass` | scalar or table. `rho0(t) = mass / (4 pi a^3 p q I)`, `I` = the profile's mass integral, so **the mass inside every ellipsoid stays fixed while the shape changes**. Finite-mass profiles match Agama's `mass=`; for infinite mass (`beta <= 3`, no cutoff, where Agama raises) `I = 1`, the NFW normalisation |
| `densityNorm` | scalar or table: `rho0` itself; enclosed masses then change with `p q` |
| `scaleRadius`, `alpha`, `beta`, `gamma`, `outerCutoffRadius`, `cutoffStrength` | static, as Agama. A time-dependent size comes from `scale=` |
| `nodes` | quadrature nodes, default 32 |
| `precision` | `'float64'` (default) or `'float32'`: arithmetic inside the kernels; inputs and outputs stay float64 |

`type='NFW'` fixes `alpha, beta, gamma = 1, 3, 1`; `type='Dehnen'` fixes
`alpha, beta = 1, 4`. Multipole-only keywords (`lmax`, `gridSizeR`) raise.

**How it works.** For `rho(m)`, `m^2 = x^2 + y^2/p^2 + z^2/q^2`, the homoeoid
theorem (Chandrasekhar 1969; BT08 eq. 2.140) gives the force as a 1D integral
of the density itself. With `tau = 1/s^2 - 1`, `D_y = 1 + (p^2-1) s^2`,
`D_z = 1 + (q^2-1) s^2`, `D_x = 1`:

```
dPhi/dx_i = 4 pi G p q x_i int_0^1 rho(m(s)) s^2 / (D_i sqrt(D_y D_z)) ds
Phi       = -2 pi G p q    int_0^1 dpsi(m(s))    / sqrt(D_y D_z)      ds
m(s)^2    = s^2 (x^2 + y^2/D_y + z^2/D_z),   dpsi(m) = 2 int_m^inf rho m' dm'
```

The force needs only `rho` (closed form), so a new shape costs nothing:
`p(t), q(t)` are spline-evaluated on the CPU once per call and the per-node
factors (`1/D_y`, `1/D_z`, weights) are rebuilt only when they change. `dpsi`
depends on the radial profile alone, so it is tabulated once and only the
potential reads it. The Hessian follows by differentiating under the integral
(needs `dln rho / dln m`, also closed form). No Poisson solve, no expansion.

Quadrature is Gauss-Legendre in `v` with `s = v^2`, which removes the cusp's
`s^(2-gamma)` singularity and puts nodes where the far-field integrand lives
(plain `s`, as Galax uses with 50 nodes, loses 1e-4 to 1e-3 in the force
for a gamma = 1.5 cusp at 30-100 r_s).

**Accuracy and cost** (RTX 3080 Laptop, p = 0.8, q = 0.5, r <= 40 r_s, 32 nodes):

| profile | precision | force err | ms / 1e6 particles |
|---|---|---|---|
| NFW + cutoff, Hernquist, Jaffe (alpha=1, integer slopes: fast path) | float64 | ~1e-14 | 14 |
| general (e.g. alpha=2, beta=3.5, gamma=0.7) | float64 | ~3e-9 | 28 |
| either | **float32** | ~5e-7 | **0.4** |
| Agama Spheroid → Multipole, lmax=6 (static only) | float64 | ~1e-3 vs exact | 51 |
| spherical `NFWPotentialGPU` (reference) | float64 | — | 0.8 |

Kernels read the float64 `(N,3)` positions directly, scale by `1/a` in
float64 and convert to `T` in registers, then write float64 results: the same
pattern as the tree code's `(float)(p - c)` recentring, with no separate cast
or negation passes, so `force()` costs exactly the kernel time. Any `center=`
shift is subtracted in float64 (`ShiftedPotentialGPU`) before the kernel sees
the positions, the analogue of the tree's recentring on the density peak.

`precision='float32'` is the counterpart of the `float32` self-gravity
kernels: errors ~1e-6 (potential, Hessian) and ~5e-7 (force), 35-70x
faster on a consumer GPU (see [Single precision](#single-precision-precision)).

Force derivatives reach ~1e-7 at 32 nodes; `nodes=64` gives ~1e-12 for
both at twice the cost. Validated against Agama's exact triaxial `Dehnen`,
the closed-form spherical NFW, Agama's Multipole as lmax grows (it converges
to this kernel), finite differences and Poisson's equation
(`agama_helper/tests/test_spheroid_shape.py`).

Consumer GPUs run FP64 at 1/64 of the FP32 rate, so the cost is the count of
`pow`/`exp` per node; the fast path (alpha = 1 with integer `gamma` and
`beta - gamma`, and `cutoffStrength = 2`) replaces them with multiplications.

### Factory: `PotentialGPU(...)`

Mirrors `agama.Potential` — accepts the same argument styles:

```python
# Analytic type (case-insensitive type= and kwargs)
pot = PotentialGPU(type='NFW', mass=1e12, scaleRadius=20)
pot = PotentialGPU(type='nfw', Mass=1e12, ScaleRadius=20)   # case-insensitive

# BFE from file (auto-detects Multipole vs CylSpline by content)
pot = PotentialGPU(file='snap.coef_mul_DR')
pot = PotentialGPU(file='bar.coef_cylsp_DR')

# Multi-section INI / any text file with [Potential ...] headers
pot = PotentialGPU(file='potential.ini')        # .ini extension
pot = PotentialGPU(file='potential.dat')        # any extension: content-detected
pot = PotentialGPU(file='potential')            # no extension: also works

# Arbitrary section header names (case-insensitive, Agama-compatible)
# potential.ini:
#   [Potential halo]
#   type = NFW
#   mass = 1e12
#   scaleRadius = 20
#   [Potential disk]
#   type = MiyamotoNagai
#   mass = 5e10
#   scaleRadius = 3
#   scaleHeight = 0.3
pot = PotentialGPU(file='potential.ini')   # → CompositePotentialGPU([NFW, MN])

# From MultipoleCoefs / CylSplineCoefs dataclass
pot = PotentialGPU(mc)
pot = PotentialGPU(mc.zeroed([(0,0),(2,0)]))

# From agama.Potential (exports to BFE)
pot = PotentialGPU(agama.Potential(type='Spheroid', ...))
# Only types Agama actually exports coefficients for (Multipole, CylSpline,
# Spheroid, King, ...).  Agama analytic types store no parameters on export,
# so those raise with a message telling you to use type= instead.

# Non-inertial frame: spatially uniform, time-dependent acceleration
acc = np.loadtxt('accMW')                       # (T,4): t, ax, ay, az
pot = PotentialGPU(type='UniformAcceleration', file=acc)
pot = PotentialGPU(type='UniformAcceleration', file='accMW')      # or a path
pot = PotentialGPU(type='UniformAcceleration', ax=0.01, ay=0., az=0.)  # constant

# Composite: variadic positional args
pot = PotentialGPU(pot_halo, pot_disk, pot_lmc)

# Modifiers
pot = PotentialGPU(mc, center=[x0, y0, z0])           # static shift
pot = PotentialGPU(mc, center=lmc_traj[:, :4])        # time-varying [t,x,y,z]
pot = PotentialGPU(mc, center=lmc_traj[:, :7])        # Hermite spline [t,x,y,z,vx,vy,vz]
pot = PotentialGPU(mc, scale=2.0, ampl=0.5)           # scaled

# + operator composes into CompositePotentialGPU
pot = pot_halo + pot_disk + pot_lmc
```

### API (matches `agama.Potential`)

All methods accept CuPy or NumPy arrays of shape `(N, 3)` or `(3,)`:

```python
phi  = pot.potential(xyz, t=0.)       # (N,)   [km/s]^2
F    = pot.force(xyz, t=0.)           # (N,3)  [km/s]^2/kpc  (= -grad Phi)
rho  = pot.density(xyz, t=0.)         # (N,)   [Msol/kpc^3]
F, dF = pot.forceDeriv(xyz, t=0.)    # (N,3), (N,6)
phi, F, dF = pot.evalDeriv(xyz, t=0.)
phi  = pot.eval(xyz, pot=True)        # Agama-compatible eval
F, dF = pot.eval(xyz, acc=True, der=True)
```

`forceDeriv` returns `dF = [dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]`
matching `agama.Potential.forceDeriv` exactly.

### `UniformAcceleration` — non-inertial reference frame

Φ(**x**, t) = −**a**(t)·**x**, so the force is **a**(t) everywhere and both the
Hessian and the density are identically zero (Agama returns zero for these
too — its density is the Laplacian of a potential that is linear in **x**).

This is the term you add when integrating in the MW disc frame while the halo
is being accelerated by an infalling satellite:

```python
import numpy as np
from nbody_streams.agama_helper import PotentialGPU

accMW = np.loadtxt('accMW_McM17streams')   # (T, 4): t, ax, ay, az

pot = (PotentialGPU(file='MW_mult.coef_mul_DR')
       + PotentialGPU(coefs_lmc, center=lmc_traj[:, :4])
       + PotentialGPU(type='UniformAcceleration', file=accMW))

F = pot.force(xyz, t=-3.5)     # t is required — the acceleration varies with it
```

**Input forms** (all identical to `agama.Potential(type='UniformAcceleration', file=...)`):

| `file=` | Interpretation |
|---|---|
| `(T, 4)` array or path | `[t, ax, ay, az]` → regularized natural cubic spline |
| `(T, 7)` array or path | `[t, ax, ay, az, dax/dt, day/dt, daz/dt]` → cubic Hermite spline |
| omitted, with `ax=/ay=/az=` | constant acceleration, no time dependence |

An INI section works too:

```ini
[Potential accel]
type = UniformAcceleration
file = accMW_McM17streams      ; resolved relative to the INI file
```

**Time interpolation.**  The 4-column form uses a **natural** cubic spline with
Agama's Hyman (1983) regularization filter — matching
`agama.Spline(t, a, reg=True)` to machine precision.  This is *not*
`scipy.interpolate.CubicSpline`'s default `not-a-knot` spline; the two differ
noticeably near the endpoints and around sharp jumps.  Outside the tabulated
range the acceleration is extrapolated linearly from the endpoint value and
slope, again as Agama does.

**Cost.**  Interpolation happens once per call on the CPU (O(log T), ~1.5 µs
for a 900-row table); the CuPy kernels receive three plain floats.  A
time-dependent instance therefore costs a flat ~2–7 µs more per `force()` call
than a constant one, independent of N — under 1 % at N ≥ 10⁶.

**What is not supported.**  `UniformAccelerationGPU.from_agama()` and
`PotentialGPU(<agama UniformAcceleration object>)` both raise: Agama does not
expose the acceleration table through the Python object, so there is nothing to
read back (`agama.Potential.export()` writes only `type=UniformAcceleration`
and `#other parameters are not stored`). This is by design, not a bug: a table
re-sampled from `pot.force(0, 0, 0, t)` would only approximate Agama's spline,
because its knots and time range are hidden too. Hand `PotentialGPU` the same
input you gave Agama instead — the INI file works directly:

```python
agama.Potential("center_acceleration.ini")             # CPU
PotentialGPU(file="center_acceleration.ini")           # GPU: reads the INI, follows file= to the table
PotentialGPU(type="UniformAcceleration", file="center_acceleration.txt")  # equivalent
PotentialGPU(agama.Potential("center_acceleration.ini"))  # TypeError, by design
```

For a composite (host + reflex term), build the GPU pieces separately and add
them with `+`, or load the whole INI with `PotentialGPU(file=...)`.

### Accuracy (vs Agama CPU)

| Component | phi rel err | force rel err |
|---|---|---|
| Multipole, lmax ≤ 2 (on, inside and beyond the grid) | ~1e-12 | ~1e-10 |
| Multipole, lmax > 2, beyond the grid | ~1e-15 | ~1e-15 |
| Multipole, lmax > 2, on the grid (see below) | 4e-9 typical, ≤ 6e-6 | 1e-6 typical, ≤ 2e-4 |
| Multipole on a radial grid that is not uniform in ln r (`King`) | ~1e-14 | ~1e-13 (≤ 5e-8) |
| Disk composite (DiskAnsatz + Multipole lmax=32) | 6e-9 typical, ≤ 1e-6 | 1e-6 typical, ≤ 2e-5 |
| CylSpline (pointwise, on the grid; off it see CylSpline section) | ~1e-15 | ~1e-14 (max 2e-11) |
| Analytic (NFW, Hernquist, etc.) | ~1e-15 | ~1e-15 (float32: ~1e-7) |
| `UniformAcceleration` (constant and time-dependent) | ~1e-14 | ~1e-15 |

**Multipole: where the GPU and Agama differ, and why.** Agama has two
evaluators for a Multipole. For lmax ≤ 2 it sums the harmonics, each a quintic
spline in ln r (`MultipoleInterp1d`). For lmax > 2 it first tabulates, for
every m, the sum over l of Φ_lm(r) P_lm(θ) on a grid in (ln r, θ) and
interpolates *that* with 2-D quintic splines (`MultipoleInterp2d`), which
costs O(mmax) rather than O(lmax²) per point. The GPU always sums the
harmonics. Beyond the grid both continue every harmonic as a power law
(`PowerLawMultipole`). So:

- **lmax ≤ 2**: the same algorithm, and the same numbers: force to ~1e-10
  (≤ 1e-8) on the grid, inside the first node and beyond the last; density and
  force derivatives likewise.
- **lmax > 2, beyond the grid**: the same power laws: force to ~1e-15, and
  to ~1e-12 inside the first node.
- **lmax > 2, on the grid**: at the radial nodes, where nothing is
  interpolated in radius, the GPU equals the plain sum of the tabulated
  coefficients to 1e-13 and Agama differs from it by 1e-7 in the force
  (median; up to 7e-6: its interpolation in θ). Between nodes the two are
  different interpolants of the same nodal values: 1e-6 in the force for the
  m12i halo (lmax = 8; median), 3e-5 and up to 2e-4 in the first radial
  segment, where the coefficients of an N-body fit are noisy; a smooth
  triaxial model (lmax = 6) gives 3e-7 (up to 5e-5).
- **On and next to the z axis** the force derivatives are those of the smooth
  harmonic sum at any distance from the axis: they equal finite differences
  of the force to ~1e-9. The chain rule in (ln r, θ, φ) loses digits as
  eps / sin²θ and is undefined on the axis, so within 3e-5 rad of it the
  kernel evaluates four points at that angle and corrects for the offset
  linearly. Until 2026-12 `forceDeriv` was 15-20 % wrong on the axis (also
  for axisymmetric files) and its error next to the axis grew as 1/sin²θ
  (5e-4 at 1e-7 rad, a factor 4 at 1e-9 rad); the force, the potential and
  `density()` were not affected. Agama's lmax > 2
  evaluator is itself unusable there for second derivatives: at z = 10 kpc in
  the m12i halo its density within 1e-8 kpc of the axis is 5.8e12 where the
  model has 4.2e6 Msun/kpc³.
- **Radial grids that are not uniform in ln r** (Agama's `King` export) are
  resampled onto a uniform one from Agama's own quintic spline: force to
  5e-8 or better. Until 2026-12 this step used a cubic through the unscaled
  potential and the force was 1e-3 to 1e-2 off inside the King radius.

Until 2026-12 the Multipole differed from Agama by much more near and beyond
the ends of the grid, for three reasons, all fixed: the fit of the l = 0
power law at the centre used an outdated form and the wrong branch of the
Lambert W function, which set the constant of the log-scaling wrongly (force
off by up to 6e-3 in the first few radial segments); inside the first and
beyond the last node only the l = 0 term was continued (force wrong by order
unity inside r_min for a cusp, a 6 % step at r_max for a triaxial halo); and
the constant 2√(2π) of the m ≠ 0 terms was wrong in its 9th digit (4e-9, also
in CylSpline's asymptote).

### Requirements

Always required (CPU-only stack):

- `numpy`, `h5py`
- `scipy` (quintic spline construction; graceful fallback if absent)
- `agama` (for `Disk` / `Spheroid` / `King` types that use CPU export)

Required **only** for the `*PotentialGPU` classes:

- CUDA GPU (tested on NVIDIA L40)
- `cupy >= 10.0` (matching CUDA version) — `pip install 'nbody_streams[cuda]'`
- `nvcc` accessible on PATH

### CuPy is optional

`import nbody_streams.agama_helper` works without CuPy, and so does every part
of the subpackage that never touches the GPU: `read_coefs`, the coefficient
dataclasses, `write_*_h5`, `load_agama_potential` /
`load_agama_evolving_potential` (CPU path), and the FIRE helpers.

```python
from nbody_streams import agama_helper as ah

ah.CUPY_AVAILABLE                                       # False on CPU-only installs
mc  = ah.read_coefs("MW_mult.h5", group_name="snap_090")  # works
pot = ah.load_agama_potential("MW_mult.h5", group_name="snap_090")  # works (CPU)
```

Touching a GPU path without CuPy raises an `ImportError` naming the missing
package rather than an `AttributeError` from an undefined symbol:

```python
pot = ah.PotentialGPU(type='NFW', mass=1e12, scaleRadius=20)
# ImportError: NFWPotentialGPU requires CuPy.
# CuPy is required for the GPU potential classes of nbody_streams.agama_helper, ...
# Install with:  pip install cupy-cuda12x        (adjust to your CUDA version)
#            or:  pip install 'nbody_streams[cuda]'
```

The shim lives in `agama_helper/_cupy.py`; import it as
`from ._cupy import CUPY_AVAILABLE, cp, require_cupy` in any new GPU module
instead of importing `cupy` directly.

---

## Orbit integration (`orbit`)

`orbit` integrates orbits on the GPU in a `PotentialGPU`. It is the
counterpart of `agama.orbit` for the arguments listed below, and is also
exported as `nbody_streams.orbit`.

```python
orbit(potential, ic, time, timestart=0.0, trajsize=1, accuracy=1e-8,
      Omega=0.0, method="dprkn8", maxNumSteps=100_000_000, dtype=np.float64,
      output_times=None)
    -> times (N, trajsize), trajectories (N, trajsize, 6)
    -> times (S,), trajectories (N, S, 6)          # with output_times
```

```python
import nbody_streams as nbs
from nbody_streams.agama_helper import PotentialGPU

pot = PotentialGPU(type='NFW', mass=1e12, scaleRadius=20) \
    + PotentialGPU(type='MiyamotoNagai', mass=5e10, scaleRadius=3, scaleHeight=0.3)

# final state of every orbit
_, xv = nbs.orbit(pot, ic, time=3.0)                       # xv: (N, 1, 6)

# 200 points per orbit
times, traj = nbs.orbit(pot, ic, time=3.0, trajsize=200)   # (N, 200), (N, 200, 6)

# every orbit with its own start time, all ending at t_end (stream particles)
_, xv = nbs.orbit(pot, ic, time=t_end - t_release, timestart=t_release)

# the same orbits, all sampled at the same 50 times (NaN before release)
t_save = np.linspace(t_start, t_end, 50)
_, snaps = nbs.orbit(pot, ic, time=t_end - t_release, timestart=t_release,
                     output_times=t_save)                  # snaps: (N, 50, 6)
```

Each orbit runs on its own GPU thread, with its own start time, duration and
adaptive steps, inside one kernel launch. The potential is evaluated in that
kernel by the same device code as `.force()`, for any combination of
Multipole, CylSpline, the analytic models, Spheroid and UniformAcceleration
under `+`, `Evolving`, and the `center=` / `scale=` / `orientation=` /
`rotation=` modifiers. The kernel does not depend on the potential: it is
compiled once (about 10 s the first time, then cached by CuPy).

| Argument | Meaning | Differs from `agama.orbit` |
|---|---|---|
| `potential` | a `PotentialGPU` object | GPU objects only; no `agama.Potential` |
| `ic` | `(6,)` or `(N, 6)`, NumPy or CuPy | CuPy in gives CuPy out |
| `time` | integration time, scalar or one per orbit; negative runs backwards | |
| `timestart` | start time, scalar or one per orbit | |
| `trajsize` | points per orbit at intervals `\|time\| / (trajsize - 1)`; `1` is the final state | default is `1` (Agama: no trajectory); one value for all orbits; `0` is not available |
| `accuracy` | relative accuracy of the integrator | same meaning, same default |
| `Omega` | pattern speed of a frame rotating about z; `ic` and output are in that frame, with inertial velocities | |
| `method` | `'dprkn8'` or `'dop853'` | default is `'dprkn8'` (Agama: `'dop853'`); no `'hermite'` |
| `maxNumSteps` | limit on steps per orbit; the only limit on the duration of the kernel launch, which cannot be interrupted (lower it when trying out new potentials or initial conditions) | |
| `dtype` | `float64` or `float32` output; the integration is always double | default is `float64` (Agama: `float32`) |
| `output_times` | `(S,)` absolute times, strictly increasing, at which every orbit is sampled; see below | not in Agama (its counterpart is `dtype=object` and calling each interpolator) |

Not available: `trajsize=0` (output at every step), per-orbit `trajsize`,
`dtype=object` interpolators (use `output_times`), `der`, `lyapunov`,
`targets`.

### Output at shared times (`output_times`)

`trajsize` samples each orbit on its own grid, between its own start and end.
Orbits that start at different times (stream particles released along a
progenitor orbit, chunks of a longer run) are usually wanted at the *same*
times instead. `output_times=t` gives that: `t` is a 1-D array of absolute
times, strictly increasing, and the result is `times = t` (shape `(S,)`) and
`trajectories` of shape `(N, S, 6)`.

- Each sample is taken from the dense output of the step that contains it,
  the same interpolant `trajsize` uses, inside the kernel. Nothing
  is stored between samples, so the memory is `N * S * 6` numbers whatever
  the number of steps.
- A time outside the span of an orbit (`timestart` to `timestart + time`) is
  NaN for that orbit. The ends of the span are included (to rounding, 10
  machine epsilons of the time), so an orbit released exactly at an output
  time is there with its initial condition.
- It works for orbits integrated backwards (`time < 0`; `t` is still
  increasing) and in a rotating frame, and does not change the orbits:
  samples are read off the steps the integrator takes anyway.
- It cannot be combined with `trajsize` other than 1. An orbit that stops
  early (`maxNumSteps`) has NaN at the times it did not reach.

Against `agama.orbit(..., dtype=object)` interpolators evaluated at the same
times the samples agree to about 1e-8 kpc (the accuracy of Agama's
interpolators), and they are identical to `trajsize` output where the two
grids coincide.

### Integrators

Both methods are ports of Agama's steppers (`OdeStepperDPRKN8`,
`OdeStepperDOP853` in `math_ode.cpp`): the same coefficients, error norm,
step-size control, accuracy factor and dense output. Over the first steps of
an orbit the two codes take the same number of steps and end within ~1e-12 kpc
of each other; over many periods they differ by the integration error that
`accuracy` allows. The steps are not identical to the last digit: Agama
integrates in its internal units and `orbit` in the units of the potential, so
the step sizes the same rules produce differ slightly from the first step on.
The error norm departs from Agama's for `precision='float32'` components only
(see [Single-precision components](#single-precision-components)).

| `method` | Scheme | In practice |
|---|---|---|
| `'dprkn8'` (default) | 8th-order Runge-Kutta-Nystrom for `x'' = f(x, t)` | 8 force evaluations per step (12 for `'dop853'`); at the same `accuracy`, 3-10x smaller error for `accuracy` of 1e-8 to 1e-12 (3x larger at 1e-6) with about 35 % fewer force evaluations than `'dop853'` in smooth potentials, and less than half the evaluations at similar error in expansions |
| `'dop853'` | 8th-order Dormand-Prince Runge-Kutta | Agama's default |

### Evolving potentials: steps end on snapshot times

Linear interpolation between snapshots makes the force continuous in time but
kinked at every snapshot time. An 8th-order step that straddles a kink loses
its order: the error estimate jumps, the step is rejected and retried
shorter. `orbit` therefore never steps across a snapshot time. A step that
would cross one is shortened to end exactly on it, and the next step starts
there. A step cut short this way says nothing about the step size the accuracy
allows, so the step-size controller then keeps its earlier, longer prediction
(the one place where the controller departs from Agama's).

For `interp_linear=False` the nearest snapshot changes half-way between
snapshot times and the force *jumps* there. Steps end on those times too; all
stages of a step use the snapshot of the stretch the step lies in, and the
first stage after a jump is evaluated again rather than reused from the step
before. The orbit then converges to the piecewise orbit (static stretches
integrated one after another) as `accuracy` is tightened: 2e-6, 9e-9 and
2e-11 kpc at `accuracy` = 1e-8, 1e-10 and 1e-12 in a 5-snapshot test, with
about 25 % fewer force evaluations than stepping across the jumps.

Nothing is skipped and the orbit does not jump: it is one continuous solution
of the same equations of motion, with different step boundaries. The result
changes within the integration error, and moves towards the converged orbit.
In a 5-snapshot Multipole series at `accuracy=1e-8` the error against a
converged reference is 7e-7 kpc with snapshot stepping and 2.4e-5 kpc without
(Agama, which steps across: 2.8e-5 kpc). The number of force evaluations
stays about the same or drops: by 10-18 % in that case, and by more than half
for `'dop853'` in the 301-snapshot potential under [Performance](#performance).

Time tables of `center=`, `scale=`, `rotation=`, `UniformAcceleration` and
`Spheroid` shapes are cubic splines with a continuous first derivative at
their knots: the force has no kink there, and they need no such treatment.

### Single-precision components

Each component is evaluated in the `precision` it was built with; the
integration itself is always double. Rounding noise in a float32 force limits
the accuracy worth asking for:

| float32 component | `'dprkn8'` | `'dop853'` |
|---|---|---|
| analytic models, Spheroid | `accuracy >= 1e-8` | `accuracy >= 1e-6` |
| Multipole, CylSpline (mixed precision) | `accuracy >= 1e-8` | `accuracy >= 1e-8` |

Below these the orbits get no more accurate, because the noise sets their
error, and `orbit` raises a `RuntimeWarning`. For expansions the limit
depends on the potential, because the l = 0 (m = 0) term stays in double: the
values above are for a strongly triaxial halo, and a nearly spherical one
tolerates about two decades more.

A float32 run takes about as many force evaluations as a float64 one at any
`accuracy`, also below these limits. That needs one departure from Agama's
error norm. The steppers compare their error estimate with a tolerance that
is relative, component by component, and scaled by the accuracy factor
|E| / max(|Phi|, K). It has no lower limit: it vanishes with the component,
and where the energy of the orbit passes through zero, which happens in a
potential that changes in time. Rounding noise in the force enters the error
estimate in proportion to the step (velocities) or its square (positions),
not to its 9th power as a truncation error does, so where the tolerance is
below the noise the step has to shrink in proportion to the tolerance, and
follows it to zero. `orbit` therefore does not take the tolerance of a
component below the noise that the float32 parts of the force put into its
error estimate. Those parts are the whole force of analytic and Spheroid
components and the l > 0 (m != 0) part of the force of Multipole (CylSpline)
components, and their noise is taken as `FLT_EPSILON` of their magnitude.
With float64 components the norm is Agama's.

In a 13-snapshot triaxial Multipole halo (100 000 orbits, `accuracy=1e-8`,
`'dprkn8'`) float32 and float64 take 132 and 131 million force evaluations
and end 1.2e-7 and 2.3e-8 of the radius from the converged orbit (medians).
Tighter than the limits above, the float32 error stays where it is. The error
estimate of `'dop853'` picks up about five times more of the noise than that
of `'dprkn8'`, so its tolerance stops higher: with float32 analytic components
(NFW + Miyamoto-Nagai + Dehnen) the median error levels off at 2.6e-5 with
`'dop853'` and at 1.4e-6 with `'dprkn8'`. Prefer `'dprkn8'` with float32
components.

### Orbits that do not finish

An orbit that reaches `maxNumSteps`, or whose step size collapses (a
non-finite initial condition, for instance), is reported by a
`RuntimeWarning`. With `trajsize=1` its row of `times` is where it stopped;
otherwise the samples it did not reach, and their times, are NaN.

### Performance

Measured on an RTX 3080 Laptop GPU against `agama.orbit` on 16 CPU threads,
`accuracy=1e-8`, final state only. Each side uses its own default method
unless noted.

Static NFW + MiyamotoNagai, 3 time units (kpc / km/s), float64, `'dprkn8'`
on both sides:

| Orbits | `agama.orbit` | `orbit` | Ratio |
|---|---|---|---|
| 100 | 4 ms | 92 ms | 0.04x |
| 1 000 | 37 ms | 135 ms | 0.3x |
| 10 000 | 378 ms | 303 ms | 1.2x |
| 100 000 | 3.94 s | 1.08 s | 3.7x |

With `precision='float32'` components the last two rows are 199 ms and
0.65 s (1.9x and 6.1x).

One stream in a FIRE m12i host: 10 000 particles released over 5.1 time
units, each from its own time; evolving Multipole halo and CylSpline bar
(301 snapshots), UniformAcceleration, 10 moving NFW subhalos with
time-dependent mass and radius, and a moving Plummer progenitor:

| | Time | Force evaluations per orbit | Median error vs converged orbit |
|---|---|---|---|
| `agama.orbit` (`'dop853'`) | 48.5 s | | 9.0e-5 kpc |
| `orbit`, float64, `'dprkn8'` | 1.66 s | 1593 | 7.1e-5 kpc |
| `orbit`, float64, `'dop853'` | 3.63 s | 3610 | 6.4e-5 kpc |
| `orbit`, float32 expansions, `'dprkn8'` | 0.97 s | 1648 | 6.7e-5 kpc |
| `orbit`, float64, `'dop853'`, steps allowed across snapshot times | 8.12 s | 8660 | 9.2e-5 kpc |

The script behind this table was not kept, and the absolute times depend on
the progenitor orbit. Whole streams timed through
`create_particle_spray_stream` and `run_restricted_nbody` on both backends,
on another orbit in the same host (without the subhalos; about twice the
force evaluations per particle), are in
[fast_sims.md](fast_sims.md#timing): 115 s in Agama against 5.6 s
(float64) and 1.6 s (float32 expansions) for 10 000 particles.

What sets the time:

- **Few orbits.** One GPU thread is far slower than one CPU core, and a call
  takes as long as its longest orbit does on one thread: about 11 µs per
  force evaluation in the analytic host above, so the 100 orbits of the
  table are set by one orbit of ~10 000 evaluations. The fixed cost of a
  call (building and uploading the tables, the launch) is small next to
  that: 1 ms in the analytic host, 13 ms in the m12i host below with its
  602 expansion snapshots. Below about 10 000 orbits in a cheap potential,
  `agama.orbit` is faster; for a halo population with a few very costly
  orbits near the centre, below about 30 000 (next point).
  `orbit` always runs on the GPU. The stream generators of
  [`fast_sims`](fast_sims.md#single-orbits-on-the-cpu) need single orbits
  in a `PotentialGPU` (a progenitor, a perturber) and integrate those on one
  CPU thread instead, with the same kernel source compiled for the host
  (the private `agama_helper._orbit_host`): 17 ms against 3 s on a GPU
  thread for a 5 Gyr orbit in the m12i host.
- **About 10 000 orbits.** The GPU is not yet full, and the call takes as
  long as its longest orbit does on one thread (about 0.5 ms per force
  evaluation in the m12i host potential in float64 for a single orbit, and
  1-2 ms with 10 000 orbits in flight). 40 000 orbits there take twice as
  long as 10 000, not four times: put orbits that share a potential in one
  call. Orbits of uneven cost make this worse: in 10 000 orbits drawn from a
  halo distribution function in the analytic host of
  `examples/gpu_orbit_integration.ipynb`, the costliest needs 34 times the
  median number of force evaluations and alone takes 0.76 s of the 0.90 s
  call (Agama: 0.44 s for all of them). Without the costliest 1 % the GPU
  takes 0.26 s.
- **Many orbits.** Throughput is that of the force kernels: 380 million
  force evaluations per second in the analytic case above (730 million in
  float32).

---

## Center parameter

All `load_*` functions accept a `center=` keyword that is forwarded to
`agama.Potential` (CPU path) or `ShiftedPotentialGPU` (GPU path).
Four forms are supported:

| Form | Type | Columns | Description |
|---|---|---|---|
| Static | length-3 sequence | — | `[x, y, z]` in kpc |
| Time-varying position | (N, 4) ndarray | time, x, y, z | Written to temp file automatically |
| Time-varying pos+vel | (N, 7) ndarray | time, x, y, z, vx, vy, vz | Written to temp file automatically |
| File path | str or Path | — | Passed through to Agama as-is |

```python
# Static centre
pot = ah.load_agama_potential(source, center=[8.1, 0, 0])

# Time-varying centre from an orbit array  shape (N_times, 4)
center_orbit = np.column_stack([times_gyr, x_mw, y_mw, z_mw])
pot = ah.load_agama_potential(source, center=center_orbit)

# From a file
pot = ah.load_agama_potential(source, center="orbit_mw.txt")
```

The temporary file created for 2-D arrays is cleaned up in the same `finally`
block as the coefficient temporary.

### Time interpolation of `center=` and `scale=`

Agama reads `center=`, `scale=` and the `UniformAcceleration` table through the
same `readTimeDependentArray`, so the GPU path uses one shared interpolator for
all three:

| Input | Interpolation |
|---|---|
| values only — `center` `(T,4)`, `scale` `(T,2)`/`(T,3)` | **natural** cubic spline + Hyman (1983) regularization filter |
| values + derivatives — `center` `(T,7)` | cubic Hermite spline |
| outside the tabulated range | linear, from the endpoint value and slope |

This matches `agama.Spline(t, y, reg=True)` to machine precision. It is *not*
`scipy.interpolate.CubicSpline`'s default `not-a-knot` spline — on a 40-sample
trajectory the two differ by tens of pc, shrinking to sub-pc by ~300 samples, so
the gap matters most when a trajectory is subsampled (e.g. `traj[0::100, :4]`).

One API difference worth noting: Agama's `scale=` always carries *two* values
`A(t), S(t)` — a static value is the string `"A S"` and a time table is `(T,3)`
`[t, ampl, scale]`. The `(T,2)` `[t, scale]` form accepted by
`ScaledPotentialGPU` is a GPU-side convenience that takes `ampl` from the
separate keyword.

---

## FIRE helpers

These functions encode the FIRE simulation path conventions
(`potential/10kpc/`, `snapshot_times.txt`) used in Arora et al. 2022.

### `read_snapshot_times(sim_dir, sep=r'\s+') -> pandas.DataFrame`

Read `snapshot_times.txt` from a FIRE simulation directory.  Returns a
DataFrame with canonical columns `snap`, `scale-factor`, `redshift`,
`time[Gyr]`, `time_width[Myr]`.

```python
df = ah.read_snapshot_times("/data/m12i_res7100/")
times_gyr = df["time[Gyr]"].values
```

> **Note:** `pandas` is a lazy dependency of this function only.  If pandas
> is not installed, a clear `ImportError` is raised with an install hint.

### `create_fire_evolving_ini(sim_dir, model_pattern, output_filename, snap_range=None, verbose=True) -> str`

Write an Agama Evolving `.ini` from a FIRE simulation directory.

```python
ini = ah.create_fire_evolving_ini(
    sim_dir="/data/m12i_res7100/",
    model_pattern="*.dark.none_4.coef_mul_DR",
    output_filename="MW_dark_evolving.ini",
    snap_range=(500, 600),
)
```

### `load_fire_pot(sim_dir, nsnap, sym="n", lmax=4, kind="whole", keep_lm_mult=None, keep_m_cylspl=None, include_negative_m=True, file_ext="DR", out_acc=False, halo=None, verbose=True, return_coefs=False, save_modified=False, save_dir=None)`

Load a FIRE potential snapshot as an `agama.Potential`.

```python
# Full potential (dark + baryonic)
pot = ah.load_fire_pot("/data/m12i_res7100/", nsnap=600)

# Dark matter only, axisymmetric
pot = ah.load_fire_pot("/data/m12i_res7100/", nsnap=600,
                        kind="dark", lmax=8, keep_lm_mult=[0])

# Return the CylSpline dataclass instead of a potential
cc = ah.load_fire_pot("/data/m12i_res7100/", nsnap=600,
                       kind="bar", return_coefs=True)
```

**`kind` values:**

| `kind` | Returns |
|---|---|
| `"whole"` | `agama.Potential(dark, bar)` combined |
| `"dark"` | Multipole potential only |
| `"bar"` | CylSpline potential only |

When `return_coefs=True`:
- `kind="dark"` -> `MultipoleCoefs`
- `kind="bar"` -> `CylSplineCoefs`
- `kind="whole"` -> `(MultipoleCoefs, CylSplineCoefs)`

### `refine_times(times, factor=10) -> ndarray`

Subdivide every interval of *times* by *factor*, keeping the original nodes.

FIRE snapshot cadence is **uneven** — on `m12i` the spacing between snapshots
varies by ~12x across the run — so a plain `np.linspace` over the full time
range would not land back on the original sample times. `refine_times`
subdivides interval-by-interval instead, which keeps every original node at
indices `0, factor, 2*factor, ...`.

```python
ah.refine_times([0.0, 1.0, 3.0], factor=2)
# array([0. , 0.5, 1. , 2. , 3. ])
```

### `spline_resample_coefs(coefs, times_new) -> MultipoleCoefs | CylSplineCoefs`

Resample a coefficient time series onto a new time grid with cubic splines,
using one `agama.Spline` per coefficient series along the time axis. Grids
and labels are untouched — only the trailing time axis changes — and
derivative blocks (`dphi_dr`, or `dphi_dR`/`dphi_dz`) are resampled alongside
`phi` whenever present.

**The `agama_helper` package itself never interpolates coefficients** —
`with_times()`, `stack_coefs()` and every reader leave that entirely to the
caller. `spline_resample_coefs` is an **opt-in helper** for exactly that job,
built on top of the same `with_times()` hand-off.

```python
ser = ah.read_coefs("mult_halo.h5", group_name="all")
fine = ah.spline_resample_coefs(ser, ah.refine_times(ser.times, factor=10))
fine.n_times                                    # 10 * (ser.n_times - 1) + 1
np.allclose(fine.phi[..., ::10], ser.phi)        # True -- original nodes preserved exactly
pot = fine.materialize_potential()
```

> **Why agama and not scipy:** `agama.Spline` is a **natural** cubic spline.
> `scipy.interpolate.CubicSpline` matches it to ~4e-16 relative **only** with
> `bc_type="natural"` — its **default** `"not-a-knot"` differs by up to ~6e-3
> relative near the endpoints on real coefficient series. `spline_resample_coefs`
> therefore requires `agama` and has no scipy fallback: a silent
> `not-a-knot` fallback would be a materially different spline, not merely a
> less-precise one.

---

## Comoving host frame

A FIRE host potential is fitted in the **comoving** frame, but the orbit
integration happens in physical coordinates.  The change of variables is exact
and the expansion terms cancel identically — see
[the derivation in `utils`](utils.md#why-the-transforms-are-only-bookkeeping) —
leaving

```
r'' = -grad(Phi)(r, t) - u_dot(t).
```

The one term that survives is `u_dot`, the acceleration of the galactic centre
itself.  These helpers build it from the FIRE centre-of-mass splines and hand it
to Agama as a `UniformAcceleration` component, so it composes with the evolving
host like any other potential.  **Dropping it moves 5 Gyr orbit endpoints by
tens of kpc.**

The background cosmology lives in
[`nbody_streams.utils.FlatLCDM`](utils.md#flatlcdm) — it is pure NumPy and knows
nothing about agama.

### End-to-end

```python
import agama
import numpy as np
from nbody_streams import agama_helper as ah
from nbody_streams.utils import FlatLCDM, physical_to_comoving

sim_dir = "/data/m12i_res7100/"

cosmo = FlatLCDM.from_snapshot_times(sim_dir)          # h = 0.702, Om = 0.272
rot   = ah.read_rotation(sim_dir, nsnap=600)           # (3, 3) principal-axis frame
acc   = ah.center_acceleration(f"{sim_dir}/m12i_reg_spl_{{}}.txt", rot, cosmo)

host  = ah.load_agama_evolving_potential("m12i_mult.h5", times)
pot   = agama.Potential(host, acc)                     # host + fictitious centre force

orbit = agama.orbit(potential=pot, ic=xv0, time=5.0, timestart=13.8, trajsize=500)
```

On the GPU, the same table drives `PotentialGPU`:

```python
acc_gpu  = ah.center_acceleration(splines, rot, cosmo, gpu=True)
host_gpu = ah.load_agama_evolving_potential("m12i_mult.h5", times, gpu=True)
pot_gpu  = host_gpu + acc_gpu
```

Both sides interpolate the table with Agama's **regularized natural cubic
spline** (`math::CubicSpline(..., reg=true)`), so CPU and GPU forces agree to
machine precision.

### `read_rotation(sim_dir, nsnap=600, spl=True, subdir="potential/10kpc") -> ndarray`

The `(3, 3)` rotation into the present-day principal-axis frame, from
`<subdir>/<nsnap>_coords_spl.txt` (or `_coords.txt` with `spl=False`).  Apply as
`xyz @ R.T`.

> The rotation is taken as the **last three uncommented rows**, not a fixed line
> offset: m12m and m12f label the block with a
> `# rotation to principal-axis frame` comment that m12i and m12b omit, so any
> fixed `skip_header` is wrong for half the suite.

### `read_center_splines(file_pattern) -> list[BSpline]`

Load the three comoving centre-of-mass splines (x, y, z), giving the centre
[kpc] against time [Gyr].  `file_pattern` carries one `{}` for the component:

```python
sp = ah.read_center_splines("/data/m12i/m12i_reg_spl_{}.txt")      # text
sp = ah.read_center_splines("/data/m12i/m12i_reg_spl_{}.pickle")   # pickle
```

A `.txt` suffix reads the knot/coefficient columns written by
`write_center_splines`; anything else is unpickled.

> **Prefer the text form.** The pickle branch executes arbitrary code from the
> file on load, and pickled scipy objects do not reliably survive scipy/numpy
> upgrades.  The text form round-trips the `BSpline` — knots, coefficients,
> degree, and therefore every derivative — bit for bit.

### `write_center_splines(file_pattern, center_splines) -> list[str]`

Write the three splines as `(knots, coefficients)` text with a
`# degree N, M coefficients` header.  Returns the three paths.

```python
ah.write_center_splines("/data/m12i/m12i_reg_spl_{}.txt", sp)
```

### `center_acceleration(center_splines, rotation, cosmo, t_range=None, n_samples=1201, gpu=False)`

The centre correction as a `UniformAcceleration` potential.  The centre's
peculiar velocity is `u = a x_com'`, so

```
u_dot = a x_com'' + H a x_com',
```

a **physical** acceleration despite `x_com` being comoving.  With `x_com'` in
kpc/Gyr, `x_com''` in kpc/Gyr^2 and `1 Gyr = K kpc/(km/s)`,

```
u_dot [(km/s)^2/kpc] = a x_com''/K^2 + a H x_com'/K,
```

rotated into the integration frame.  The potential carries `-u_dot`, a
fictitious force subtracted from the host force.

| Name | Type | Description |
|------|------|-------------|
| `center_splines` | str, Path, or sequence | A `{}` path pattern, or three splines from `read_center_splines`. |
| `rotation` | ndarray `(3, 3)` | From `read_rotation`. |
| `cosmo` | `FlatLCDM` | Background cosmology. |
| `t_range` | `(float, float)` or None | Range [Gyr] to tabulate; defaults to the splines' knot range.  Agama extrapolates linearly beyond the table. |
| `n_samples` | int | Table length, default 1201. |
| `gpu` | bool | Return a `PotentialGPU` instead of an `agama.Potential`. |

`n_samples` is **not** the snapshot count — Agama re-splines the table, so this
is purely a resolution knob: a 5 Gyr orbit shifts by 50 pc at 301 samples, 4 pc
at 601, and 1201 sits at the integrator's noise floor.

### `center_acceleration_table(...) -> ndarray (n_samples, 4)`

The table behind `center_acceleration`: columns `t` [Gyr] and `-u_dot` x, y, z
[(km/s)^2/kpc], in the integration frame.  Same parameters, minus `gpu`.

> `t_range` is taken as given and is **not** clipped to the splines' knot range,
> so it can reach the last snapshot: the FIRE centre splines end at snapshot
> 598, 4.4 Myr short of snapshot 600, and initial conditions at the present day
> would otherwise sit outside the table.  The splines extrapolate with their
> final polynomial piece over that gap, which is what the pipeline's own
> `599/600_coords_spl.txt` already contain.

### `write_center_acceleration(path, center_splines, rotation, cosmo, t_range=None, n_samples=1201, ini=True) -> str`

Write the table to disk, to reload without the splines.  With `ini=True` a
one-section `.ini` is written beside it:

```ini
[Potential]
type = UniformAcceleration
file = /abs/path/to/accCEN.txt
```

```python
ah.write_center_acceleration("accCEN.txt", sp, rot, cosmo)

agama.Potential("accCEN.ini")                                  # CPU
agama.Potential(type="UniformAcceleration", file="accCEN.txt")  # CPU
ah.PotentialGPU(type="UniformAcceleration", file="accCEN.txt")  # GPU
```

All give forces identical to `center_acceleration`.  The `.ini` can be inlined
as a component of a master file alongside the host.

### Gotchas: units and end knots

> **The unit conversion divides by `K^2`.** `x_com''` is in kpc/Gyr^2 and the
> result must be (km/s)^2/kpc, so the second-derivative term carries `1/K^2`.
> Multiplying instead is wrong by 9.4 percent — small enough to look plausible
> and large enough to matter.

> **Time units must be consistent in three places.** Agama's integration
> variable is `kpc/(km/s) = 0.977792 Gyr`, and that one variable drives both the
> dynamics and an `Evolving` potential's clock.  The `.ini` timestamps, the time
> column of the acceleration table, and `timestart`/`time` must share a
> convention.  Stamping the `.ini` in Gyr keeps the snapshot sequence exact but
> makes elapsed time 2.27 percent short; dividing all three by 0.977792 makes
> both exact.  **Mixing the two desynchronises the centre correction from the
> host and is not benign.**  The centre splines are not among the three — they
> stay fit in Gyr and are evaluated in Gyr.

> **The end knots are noisy.** The m12i centre splines are quintic smoothing
> fits with crowded end knots, and their second derivative spikes there:
> `|u_dot|` reaches 1396 (km/s)^2/kpc at the first knot against 40–160 through
> the interior, while the position residuals stay a flat 0.2–0.4 kpc.  Pass
> `t_range` to trim the end intervals if it matters.

---

## Potential fitting

### `create_snapshot_dict(pos_dark, mass_dark, pos_star=None, mass_star=None, pos_gas=None, mass_gas=None, temperature_gas=None) -> dict`

Pack particle arrays into the dictionary format expected by `fit_potential`.

### `fit_potential(snap, nsnap, *, sym="n", pole_l=4, rmax_sel, rmax_exp=500.0, file_ext="spline", save_dir="./", halo=None, spec_ind=None, kind="whole", center=None, rotation=None, verbose=True, subsample_factor=1.0, cold_temp_log10_thresh=4.5, gpu=False) -> dict[str, list[str]]`

Fit Agama BFE potentials to a particle snapshot and save coefficient files.

```python
snap = ah.create_snapshot_dict(pos_dark, mass_dark, pos_star, mass_star)
paths = ah.fit_potential(
    snap,
    nsnap=90,
    sym="n",         # 'n'=none, 'a'=axisymmetric, 's'=spherical, 't'=triaxial
    pole_l=8,        # Multipole lmax and CylSpline mmax
    rmax_sel=300.0,  # selection radius [kpc] (required)
    save_dir="potential/",
    verbose=True,
)
# paths["dark"] -> list of written Multipole file paths
# paths["bar"]  -> list of written CylSpline file paths
```

Dark matter and hot gas are fitted with a Multipole expansion; stars and cold
gas are fitted with a CylSpline expansion. `kind` selects which: `"whole"`
(both, the default), `"dark"` (Multipole only) or `"bar"` (CylSpline only).
`sym` and `pole_l` also take lists, giving one fit per combination.

`gpu=True` fits the Multipole expansion with `fit_multipole_gpu` and the
CylSpline expansion with `fit_cylspline_gpu` (both below) instead of Agama:
same parameters, same file format and names. It requires CuPy, and Agama is
then not needed at all.

### `fit_multipole_gpu(pos, mass, *, lmax=6, mmax=None, symmetry=None, gridSizeR=25, rmin=0.0, rmax=0.0, smoothing=1.0, precision="float64", G=agama.G) -> MultipoleCoefs`

`agama.Potential(type="Multipole", particles=(pos, mass), ...)` with the work
over particles on the GPU. Same algorithm, same parameters, same defaults.

```python
mc = ah.fit_multipole_gpu(pos, mass, lmax=8, symmetry="n")   # NumPy or CuPy arrays
pot_gpu = ah.PotentialGPU(mc)                 # evaluate on the GPU
pot_cpu = mc.materialize_potential()          # or hand it to Agama
open("halo.coef_mul", "w").write(mc.to_coef_string())
```

| Parameter | Meaning (as in Agama) |
|---|---|
| `lmax`, `mmax` | Expansion orders; `mmax` defaults to `lmax`. |
| `symmetry` | `"s"`, `"a"`, `"t"`, `"b"`, `"r"`, `"n"` (first letter of the name) or a numeric code 0-63. Required when `lmax > 0`. |
| `gridSizeR`, `rmin`, `rmax` | Radial grid; `0` lets the grid be chosen from the particles. |
| `smoothing` | Smoothing of the l > 0 terms. |
| `precision` | `"float64"` (default) or `"float32"`: arithmetic of the l > 0 sums over particles. Single precision changes the l > 0 coefficients by ~1e-9 of the l = 0 term, leaves l = 0 unchanged, and is 2-4x faster on the sums for 1e6 particles and more on consumer GPUs. |
| `G` | Gravitational constant; `1` for dimensionless N-body units. |

Particles of zero mass are ignored; a massive particle at `r = 0`, a negative
mass, or a non-finite position of a massive particle is an error.

**Agreement with Agama** on the same particles is ~1e-9 of the l = 0 term (the
sampling noise of the fit itself is of order `N**-0.5`). The l = 0 term picks
its smoothing by a cross-validation search over a score that is flat near its
optimum to ~1e-10, which is the noise of Agama's own solver, so the two
searches can stop slightly apart: up to ~1e-5 in the coefficients for
ordinary inputs, ~1e-3 when the radial grid has nodes that no particle reaches
and Agama's solver fails to converge at some of the trial values. With the
smoothing parameter fixed to Agama's the two agree to ~1e-11.

**Speed** (RTX 3080 Laptop, input in NumPy arrays, best of 9; Agama on the
CPU): 4e6 particles take 34 ms at `lmax=0` (14 ms when the input is already
in CuPy arrays; Agama 390 ms), 75 ms at `lmax=8` without symmetry (Agama
2.4 s; 47 ms with `precision="float32"`); 1e4 particles take 6-9 ms (Agama
6-17 ms), 3 ms of it the search for the smoothing parameter on the CPU,
whatever the number of particles.

### `fit_cylspline_gpu(pos, mass, *, mmax=6, symmetry=None, gridSizeR=25, gridSizez=25, rmin=0.0, rmax=0.0, zmin=0.0, zmax=0.0, useDerivs=False, precision="float64", G=agama.G) -> CylSplineCoefs`

`agama.Potential(type="CylSpline", particles=(pos, mass), ...)` with the work
over particles on the GPU. Same algorithm, same parameters, same defaults.

```python
cc = ah.fit_cylspline_gpu(pos, mass, mmax=8, symmetry="n")   # NumPy or CuPy arrays
pot_gpu = ah.PotentialGPU(cc)                 # evaluate on the GPU
pot_cpu = cc.materialize_potential()          # or hand it to Agama
open("disc.coef_cylsp", "w").write(cc.to_coef_string())
```

The fit is a direct sum: at every node `(R0, z0)` of a grid in the meridional
plane, the m-th azimuthal harmonic of the potential is the sum over particles
of the potential of a ring, a Legendre function `Q_{|m|-1/2}`. There is no
smoothing and nothing to solve; the cost is (particles) x (nodes) x (orders),
which is what the GPU is for. The grid, the harmonics kept for each symmetry,
the Green's function (Agama's approximation to `Q`, with its tables, branches
and thresholds) and the treatment of special cases are Agama's.

| Parameter | Meaning (as in Agama) |
|---|---|
| `mmax` | Order of the expansion in phi, at most 12. Ignored (0) for an axisymmetric fit. |
| `symmetry` | `"a"`, `"t"`, `"b"`, `"r"`, `"n"` (first letter of the name; `"s"` acts as `"a"`) or a numeric code 0-63. Required. With z-reflection symmetry the grid covers z >= 0 and every particle is also taken at -z. |
| `gridSizeR`, `gridSizez` | Number of nodes in R and in z >= 0, including the one at 0. Without z-reflection symmetry the z grid is mirrored: `2 * gridSizez - 1` nodes. |
| `rmin`, `rmax`, `zmin`, `zmax` | First node beyond 0 and last node of each grid [kpc]; `0` lets Agama's rule choose from the particles (`zmin`, `zmax` then copy `rmin`, `rmax`). |
| `useDerivs` | Also sum `dPhi/dR` and `dPhi/dz` (`dphi_dR`, `dphi_dz` of the result; two more sections in the file, which make Agama interpolate with quintic splines). Default `False`: Agama's Python interface does not compute them for particles either. Takes 1.7 to 2 times as long. |
| `precision` | `"float64"` (default) or `"float32"`: arithmetic of the m != 0 terms. The geometry and the m = 0 term are always double. Single precision is 2.5 to 5 times faster on a consumer GPU when there are m != 0 terms. |
| `G` | Gravitational constant; `1` for dimensionless N-body units. |

The result is what `read_coefs` returns for the file Agama would export:
`phi[m]` of shape `(gridSizeR, nz)` for the harmonics the symmetry allows,
`m_values`, `R_grid`, `z_grid` and the same `symmetry`/`mmax` metadata. The
outer asymptote and the spline scaling are not part of the coefficients;
whoever loads them (Agama, or `CylSplinePotentialGPU`) derives them from the
node values.

Particles outside the grid (`R > rmax` or `|z| > zmax`) are left out of the
sums, as in Agama: choose the grid to enclose the particles. There is no
softening: a particle exactly on the ring of a node (same R and z) does not
contribute to that node, in both codes. Particles of zero mass are ignored;
negative masses are allowed. A massive particle at `R = z = 0` or exactly on a
grid node of the z axis, a non-finite mass or position, and `mmax > 12`
(where Agama switches to GSL's hypergeometric series) are errors.
A grid of 3 nodes (`gridSizeR` or `gridSizez`) is an error in Agama (its grid
routine cannot bracket the spacing) and here; 2 nodes or 4 and more work.

**Agreement with Agama** on the same particles is at the level of rounding.
For 1e5 particles (a disc with a bar) at `mmax=8` without symmetry on the
default grid, the node values differ by at most 5e-14 of the m = 0 term at
the same node (median 3e-16). That compares at full precision, with Agama's
potential evaluated at the nodes; against the file Agama exports the
difference is 5e-13, the 13 digits of the file. Forces at random points
inside the grid, this fit in `PotentialGPU` against Agama's fit in Agama:
at most 2e-11, median 1e-13. What is left is the order of the sums and of the
multiplications. The grid nodes are those of Agama's C++ routine bit for bit
(`agama.nonuniformGrid`, a separate Python implementation, is up to 4e-11
away from both).

For scale: Agama's approximation to the Legendre function, which both fits
use, is accurate to 1.5e-8 (m = 0) to 8e-6 (m = 12), and the sampling noise
of a fit is of order `N**-0.5`.

`precision="float32"` changes the m != 0 coefficients by up to 5e-7 of their
own value (1e-9 of the m = 0 term) and forces by up to 4e-7 (median 6e-10);
the m = 0 term is unchanged.

Beyond the grid the potential is an asymptote that the evaluator derives
from the outermost node values, so it is not part of the fit: Agama derives
the same one from this fit as from its own (forces to 3e-14), while
`PotentialGPU` keeps non-axisymmetric terms there that Agama drops (see
"Off the grid the GPU deliberately differs from Agama" above), whichever
code fitted the coefficients.

**Speed** (RTX 3080 Laptop, input in NumPy arrays, default 25 x 25 grid, best
of 2 to 5 calls; Agama on the CPU with 16 threads, one call above 1e5
particles):

| Fit | Particles | Agama | GPU `float64` | GPU `float32` |
|---|---|---|---|---|
| `symmetry="a"`: 625 nodes, m = 0 only | 1e4 | 64 ms | 18 ms | same as `float64` |
| | 1e5 | 0.72 s | 0.13 s | |
| | 1e6 | 6.2 s | 1.3 s | |
| | 4e6 | 18.5 s | 5.1 s | |
| `mmax=6, symmetry="t"`: 625 nodes, 4 orders | 1e4 | 0.25 s | 41 ms | 22 ms |
| | 1e5 | 2.7 s | 0.40 s | 0.16 s |
| | 1e6 | 19.3 s | 3.9 s | 1.5 s |
| | 4e6 | 72 s | 17.1 s | 6.3 s |
| `mmax=8, symmetry="n"`: 1225 nodes, 9 orders (17 harmonics) | 1e4 | 1.15 s | 84 ms | 25 ms |
| | 1e5 | 9.0 s | 0.79 s | 0.18 s |
| | 1e6 | 73 s | 9.1 s | 1.9 s |
| | 4e6 | 304 s | 36.5 s | 9.4 s |

The time is the direct sum, proportional to particles x nodes x orders. At
4e6 particles and `mmax=8` the 36.5 s are 0.11 s upload, 0.01 s choice of the
grid, 0.03 s weights, 36.4 s node sums and under 1 ms on the host
afterwards. A consumer GPU does double-precision arithmetic at a small
fraction of its single-precision rate, which is why `float64` gains only 4
to 14 times over 16 CPU threads here and `float32` 11 to 50 times; the m = 0
term, always double, is most of what is left in `float32` mode. The machine
was shared while these were measured: the same GPU fit ran in 0.52 s instead
of 0.79 s (1e5 particles, `mmax=8`) in a quiet session, and Agama in 5.8 s
instead of 9.0 s, so read the columns as ratios.

---

## Gotchas

- **A real CylSpline export carries three sections.** `Potential.export()`
  writes `#Phi`, `#dPhi/dR` and `#dPhi/dz`, each repeating the full set of
  `\t#m` blocks. `read_cylspl_coefs` splits on the section markers *before*
  scanning `#m` blocks, so `phi` always comes from `#Phi` regardless of how
  many sections follow it. Older `#Phi`-only files (e.g. the 2021-era FIRE
  archives) still parse exactly as before, with `dphi_dR is None` and
  `dphi_dz is None`. A CylSpline that Agama fits to particles is `#Phi`-only
  as well (no derivatives are computed for it), and so is the result of
  `fit_cylspline_gpu` unless `useDerivs=True`.

- **The coef text format truncates float64.** `to_coef_string` writes
  `%.13g` (Multipole) / `%.14g` (CylSpline), so a value -> text -> value
  round-trip loses roughly the last digit (~1e-13 relative).
  `materialize_potential(gpu=True)` (and `load_agama_evolving_potential(gpu=True)`)
  on a coef object feed the arrays straight into the GPU builders and skip this
  round-trip entirely, which is why that path is *more* precise, not merely
  faster.

- **A Multipole file needs `#dPhi/dr`; a CylSpline file does not.** Agama
  fails with `RuntimeError: Error loading Multipole potential` when asked to
  load a `#Phi`-only Multipole file, so `MultipoleCoefs.to_coef_string()`
  raises `ValueError` when `dphi_dr is None` rather than writing a file Agama
  can't load. A `#Phi`-only **CylSpline** file *does* load — Agama
  reconstructs the derivatives from the spline, at ~7e-5 relative error on
  `Phi` — so that stays a legal (if slightly less accurate) fallback.

---

## Full example: MW potential pipeline

```python
import numpy as np
from nbody_streams import agama_helper as ah

SIM = "/data/m12i_res7100/"

# 1. Pack 10 snapshots into compact HDF5 archives
snap_ids = range(590, 601)
snap_times = np.linspace(13.0, 14.0, 11)   # Gyr

ah.write_snapshot_coefs_to_h5(
    snapshot_ids=snap_ids,
    coef_file_patterns=[
        SIM + "potential/10kpc/{snap}.dark.none_8.coef_mul_DR",
        SIM + "potential/10kpc/{snap}.bar.none_8.coef_cylsp_DR",
    ],
    h5_output_paths=["MW_dark.h5", "MW_bar.h5"],
    times=snap_times,
)

# 2. Inspect and sanity-check
mc = ah.read_coefs("MW_dark.h5", group_name="snap_590")
print("lmax:", mc.lmax)
print("l=2 power:", mc.total_power(2))

# 3. Load static potential (axisymmetric approximation)
pot_axi = ah.load_agama_potential("MW_dark.h5", group_name="snap_595",
                                   keep_lm_mult=[(0,0), (2,0), (4,0)])

# 4. Load full time-evolving potential
pot_ev = ah.load_agama_evolving_potential("MW_dark.h5")

# 5. Evaluate (same Agama interface as always)
import agama
xv = np.array([[8.1, 0, 0, 0, 220, 0]])
acc, phi = pot_ev(xv[:, :3], t=13.5, der=1)
```
