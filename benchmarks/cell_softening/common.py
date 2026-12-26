"""Test systems and the exact reference for the cell-softening study of the GPU tree.

The GPU tree softens a cell (multipole) interaction with one softening per cell.
``cell_softening="max"`` uses the largest softening of the cell's particles,
``"mean"`` the mass-weighted rms.  These scripts measure both against an exact
float64 direct sum with the pair softening max(eps_i, eps_j).

Units: kpc, km/s, Msun (G = nbody_streams G_DEFAULT) for the Agama systems,
G = 1 for the synthetic controls.

Systems.  Particle numbers, masses, softening, timestep and run length of the
"rule" variants come from the campaign planner (one Plummer softening for every
species; see ``PLANNER`` below for the rule behind each number).  The "species"
and "adaptive" variants deliberately leave those rules: they give each species
(or particle) its own softening, which the tree supports and which is the only
situation where the two cell rules can differ.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from timing_sweep import plummer  # noqa: E402  (tracked sampler: a = 1, radii capped at 100 a)

from nbody_streams._constants import G_DEFAULT  # noqa: E402

# Dwarf of the heating study: cored Spheroid halo, Plummer stars (fiducial a = 0.9 kpc, compact 0.45).
_HALO = dict(type="Spheroid", mass=2.07e9, scaleRadius=3.9, alpha=0.56, beta=4.92, gamma=0)
# Minihaloes around the clusters: Dehnen gamma = 1 (Hernquist) with a smooth cutoff at 10 scale radii.
_GC_HALO = dict(type="Spheroid", mass=1.0e7, scaleRadius=0.3, alpha=1, beta=4, gamma=1,
                outerCutoffRadius=3.0, cutoffStrength=2)
_GC_SMALL_HALO = dict(type="Spheroid", mass=1.0e5, scaleRadius=0.03, alpha=1, beta=4, gamma=1,
                      outerCutoffRadius=0.3, cutoffStrength=2)

# What the planner printed for each system (nbsim.py plan, 2026-12-25).
PLANNER = {
    "dwarf": "ratio auto -> 5.00; eps = 0.11 r_vir N_dm^-1/3 = 29.2 pc; dt 5e-4 (dt_acc)",
    "dwarf_compact": "ratio auto -> 4.82 (heating target); eps = jump budget 0.037 a_star = 16.7 pc; dt 2.5e-4",
    "dwarf_compact_15": "ratio 5 pinned; eps = 16.7 pc; dt 2.5e-4",
    "gc_halo": "ratio auto -> 1.02 (equal masses, relaxation-dominated core); eps = cluster rule = 0.138 pc; "
               "dt 8e-6; isolation test 40 t_cross = 0.0427",
    "dwarf_fire2": "not planned: FIRE-2 particle masses (35000 / 7000 Msun) and 40 / 4 pc, as run in the heating study",
    "dwarf_compact_n1e5": "ratio 43.7 pinned (N_dm = 1e5 so that direct summation is affordable; heating 9% over "
                          "T, above budget); eps = 16.7 pc; dt 2.5e-4; isolation test min(2, max(40 t_cross, T/4)) "
                          "= 2.0 for a 10 Gyr production run",
    "gc_small": "ratio 1 pinned (equal masses; N_star = 2e4 real stars); eps = jump budget 0.037 a_star = 0.148 pc; "
                "dt 1.25e-5; isolation test 40 t_cross = 0.0632",
}

# eps variants: "rule" = the planner's single softening; "species" = one softening per species.
#   dwarf_compact_15 species: 29 pc DM / 4 pc stars, the per-species scheme of the softening-scheme test.
#   gc_halo, gc_small, dwarf_compact_n1e5 species: DM at the halo rule 0.11 r_vir N_dm^-1/3 (planner, DM-only
#     satellite), stars at the single-softening value (clusters) or 4 pc (dwarf).
SYSTEMS = {
    "dwarf": dict(
        dark=_HALO, star=dict(type="Plummer", mass=1.94e6, scaleRadius=0.9),
        N=dict(dark=874_105, star=4_096), a_star=0.9, dt=5.0e-4, T=2.0,
        eps=dict(rule=dict(dark=0.0292217, star=0.0292217))),
    "dwarf_compact": dict(
        dark=_HALO, star=dict(type="Plummer", mass=1.94e6, scaleRadius=0.45),
        N=dict(dark=906_804, star=4_096), a_star=0.45, dt=2.5e-4, T=2.0,
        eps=dict(rule=dict(dark=0.0166638, star=0.0166638))),
    "dwarf_compact_15": dict(
        dark=_HALO, star=dict(type="Plummer", mass=1.94e6, scaleRadius=0.45),
        N=dict(dark=874_105, star=4_096), a_star=0.45, dt=2.5e-4, T=2.0,
        eps=dict(rule=dict(dark=0.0166638, star=0.0166638),
                 species=dict(dark=0.029, star=0.004),
                 adaptive="rho_dm")),
    "gc_halo": dict(
        dark=_GC_HALO, star=dict(type="Plummer", mass=1.0e5, scaleRadius=0.005),
        N=dict(dark=9_800_629, star=100_000), a_star=0.005, dt=8.0e-6, T=0.0427,
        eps=dict(rule=dict(dark=1.37557e-4, star=1.37557e-4),
                 species=dict(dark=2.28244e-3, star=1.37557e-4))),
    "dwarf_fire2": dict(
        dark=_HALO, star=dict(type="Plummer", mass=1.94e6, scaleRadius=0.45),
        N=dict(dark=59_143, star=277), a_star=0.45, dt=2.5e-4, T=2.0,
        eps=dict(species=dict(dark=0.040, star=0.004))),
    "dwarf_compact_n1e5": dict(
        dark=_HALO, star=dict(type="Plummer", mass=1.94e6, scaleRadius=0.45),
        N=dict(dark=100_012, star=4_096), a_star=0.45, dt=2.5e-4, T=2.0,
        eps=dict(rule=dict(dark=0.0166638, star=0.0166638),
                 species=dict(dark=0.0601949, star=0.004))),
    "gc_small": dict(
        dark=_GC_SMALL_HALO, star=dict(type="Plummer", mass=2.0e4, scaleRadius=0.004),
        N=dict(dark=100_000, star=20_000), a_star=0.004, dt=1.25e-5, T=0.0632,
        eps=dict(rule=dict(dark=1.48e-4, star=1.48e-4),
                 species=dict(dark=2.26904e-3, star=1.48e-4))),
}

# (system, eps variant) pairs of the static table, with their role.
STATIC_CASES = [
    ("dwarf", "rule", "production: dwarf, DM + stars"),
    ("dwarf_compact", "rule", "production: compact dwarf (softening set by the jump budget)"),
    ("gc_halo", "rule", "production: globular cluster in a minihalo"),
    ("dwarf_compact_15", "species", "edge: per-species softening 29 / 4 pc (supported, advised against)"),
    ("dwarf_fire2", "species", "outside the rules: FIRE-2 masses, 40 / 4 pc"),
    ("gc_halo", "species", "outside the rules: cluster in a minihalo, each species at its own rule"),
    ("dwarf_compact_15", "adaptive", "outside the rules: density-adaptive per-particle softening, 5-200 pc"),
    ("dwarf_compact_n1e5", "rule", "dynamical test system (dwarf), single softening"),
    ("dwarf_compact_n1e5", "species", "dynamical test system (dwarf), per-species 60 / 4 pc"),
    ("gc_small", "rule", "dynamical test system (cluster), single softening"),
    ("gc_small", "species", "dynamical test system (cluster), per-species 2.27 / 0.148 pc"),
]
CONTROLS = ["uniform", "halves", "stars_in_dm"]


def cache_dir():
    d = os.environ.get("CELLSOFT_CACHE") or os.path.join(tempfile.gettempdir(), "cell_softening_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _agama():
    import agama
    agama.setUnits(mass=1, length=1, velocity=1)
    return agama


def sample_system(name, seed=1, cache=True):
    """Equilibrium ICs of ``SYSTEMS[name]``: each component's QuasiSpherical DF in the total
    potential, [dark, star] order, combined centre of mass at rest at the origin.

    Returns (xv float64 (N, 6), mass float64 (N,), n_dark)."""
    s = SYSTEMS[name]
    path = os.path.join(cache_dir(), f"{name}_seed{seed}.npz")
    if cache and os.path.exists(path):
        d = np.load(path)
        return d["xv"], d["mass"], int(d["n_dark"])
    ag = _agama()
    ag.setRandomSeed(seed)
    dens = {c: ag.Density(**s[c]) for c in ("dark", "star")}
    pot = ag.Potential(*[ag.Potential(**s[c]) for c in ("dark", "star")])
    xvs, ms = [], []
    for c in ("dark", "star"):
        df = ag.DistributionFunction(type="QuasiSpherical", density=dens[c], potential=pot)
        xv, m = ag.GalaxyModel(pot, df).sample(int(s["N"][c]))
        xvs.append(xv)
        ms.append(m)
    xv, m = np.vstack(xvs), np.concatenate(ms)
    xv -= np.sum(xv * m[:, None], 0) / m.sum()
    if cache:
        np.savez(path, xv=xv, mass=m, n_dark=s["N"]["dark"])
    return xv, m, int(s["N"]["dark"])


def eps_array(name, variant, pos, mass, n_dark):
    """Per-particle Plummer softening (float64, kpc) of one eps variant."""
    s = SYSTEMS[name]
    e = s["eps"][variant]
    n = len(pos)
    if isinstance(e, dict):
        out = np.empty(n)
        out[:n_dark], out[n_dark:] = e["dark"], e["star"]
        return out
    if e == "rho_dm":
        # eps_i = (32 m_dm / (4/3 pi rho_dm(r_i)))^(1/3) / 2.8, clipped to [5, 200] pc, for every
        # particle (stars included): the "per particle, from rho at r" scheme of the softening-scheme test.
        rho = _agama().Density(**s["dark"]).density(np.asarray(pos, dtype=np.float64))
        h = (32 * mass[0] / (4 / 3 * np.pi * np.maximum(rho, 1e-300))) ** (1 / 3) / 2.8
        return np.clip(h, 0.005, 0.2)
    raise ValueError(e)


def describe(name, variant):
    """Softening ratio between the species, and the larger softening over the stellar scale radius."""
    s = SYSTEMS[name]
    e = s["eps"][variant]
    if not isinstance(e, dict):
        return dict(eps_dark="5-200 pc (per particle)", eps_star="5-200 pc (per particle)",
                    ratio=40.0, larger_over_a_star=0.2 / s["a_star"])
    big, small = max(e["dark"], e["star"]), min(e["dark"], e["star"])
    return dict(eps_dark=e["dark"], eps_star=e["star"], ratio=big / small,
                larger_over_a_star=big / s["a_star"])


def control(name):
    """Synthetic known-bad controls (G = 1), as measured on 2026-12-25.

    Returns (pos, mass, eps, group) with group 0 = small softening, 1 = large softening
    (None for the uniform case)."""
    n = 262_144
    if name == "uniform":
        return plummer(n, 1), np.full(n, 1.0 / n), np.full(n, 0.01), None
    if name == "halves":   # one Plummer sphere (a = 1), random halves with eps 0.01 and 0.1
        g = (np.random.default_rng(3).uniform(size=n) < 0.5).astype(int)
        return plummer(n, 1), np.full(n, 1.0 / n), np.where(g == 1, 0.1, 0.01), g
    if name == "stars_in_dm":
        # stars: Plummer a = 0.1, 2% of the mass, 25% of the particles, eps 0.002;
        # dark matter: Plummer a = 1, eps 0.05
        ns = n // 4
        x = np.concatenate([plummer(ns, 5) * 0.1, plummer(n - ns, 6)])
        g = np.concatenate([np.zeros(ns, int), np.ones(n - ns, int)])
        return x, np.where(g == 0, 0.02 / ns, 0.98 / (n - ns)), np.where(g == 0, 0.002, 0.05), g
    raise ValueError(name)


# ----------------------------------------------------------------------------- exact reference
_EXACT_SRC = r"""
extern "C" __global__
void exact_ref(const double *x, const double *m, const double *h, const int *idx,
               const int nt, const long long n, const int nseg, double *out)
{
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nt * nseg) return;
    const int t = (int)(tid / nseg), s = (int)(tid % nseg);
    const long long i = idx[t];
    const double xi = x[3*i], yi = x[3*i+1], zi = x[3*i+2], hi2 = h[i]*h[i];
    const long long j0 = n * s / nseg, j1 = n * (s + 1) / nseg;
    double ax = 0.0, ay = 0.0, az = 0.0, p = 0.0;
    for (long long j = j0; j < j1; j++) {
        if (j == i) continue;
        const double dx = x[3*j] - xi, dy = x[3*j+1] - yi, dz = x[3*j+2] - zi;
        const double hj2 = h[j]*h[j];
        const double r2 = dx*dx + dy*dy + dz*dz + (hi2 > hj2 ? hi2 : hj2);
        const double ri = 1.0 / sqrt(r2);
        const double mri = m[j] * ri, mri3 = mri * ri * ri;
        p -= mri; ax += mri3 * dx; ay += mri3 * dy; az += mri3 * dz;
    }
    out[4*tid] = ax; out[4*tid+1] = ay; out[4*tid+2] = az; out[4*tid+3] = p;
}
"""
_exact_kernel = None


def exact(pos, mass, eps, idx, G=1.0, nseg=64, targets_per_launch=256):
    """Float64 direct sum over all sources for the targets ``idx``, with the pair softening
    max(eps_i, eps_j) (Plummer).  Returns numpy (acc (nt, 3), phi (nt,)); phi excludes the
    particle's own term, as the tree's does.  Inputs are used as given (pass the float32-rounded
    arrays the tree sees, so that only the tree approximation is measured)."""
    import cupy as cp
    global _exact_kernel
    if _exact_kernel is None:
        _exact_kernel = cp.RawKernel(_EXACT_SRC, "exact_ref")
    X = cp.ascontiguousarray(cp.asarray(pos, dtype=cp.float64))
    M = cp.asarray(mass, dtype=cp.float64)
    H = cp.asarray(eps, dtype=cp.float64)
    n = X.shape[0]
    idx = np.asarray(idx, dtype=np.int32)
    out = np.empty((len(idx), 4))
    for c in range(0, len(idx), targets_per_launch):
        ii = cp.asarray(idx[c:c + targets_per_launch])
        nt = int(ii.size)
        o = cp.zeros((nt, nseg, 4), dtype=cp.float64)
        _exact_kernel(((nt * nseg + 127) // 128,), (128,),
                      (X, M, H, ii, np.int32(nt), np.int64(n), np.int32(nseg), o))
        out[c:c + nt] = cp.asnumpy(o.sum(axis=1))
    return G * out[:, :3], G * out[:, 3]


def error_stats(e):
    e = np.asarray(e)
    return dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                p99=float(np.percentile(e, 99)), max=float(e.max()), n=int(e.size))


def tree_rules_available():
    """Cell-softening rules this build of the tree offers ("max" only before the switch existed)."""
    import inspect
    from nbody_streams.tree_gpu import tree_gravity_gpu
    return ("max", "mean") if "cell_softening" in inspect.signature(tree_gravity_gpu).parameters else ("max",)


__all__ = ["G_DEFAULT", "SYSTEMS", "STATIC_CASES", "CONTROLS", "PLANNER", "sample_system", "eps_array",
           "describe", "control", "exact", "error_stats", "tree_rules_available", "plummer", "cache_dir"]
