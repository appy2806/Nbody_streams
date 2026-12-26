"""Dynamical test of the GPU tree's cell-softening rule (energy and stellar structure).

    python benchmarks/cell_softening/dynamics.py --system gc_small --variant species \
        --rundir /scratch/dyn [--seeds 1 2 3] [--methods direct tree_max tree_mean tree_max_pert]

Evolves identical initial conditions with
  direct         GPU direct summation (Plummer kernel, pair softening max(eps_i, eps_j), float32_kahan),
  tree_max       the tree with ``cell_softening="max"`` (the cell maximum),
  tree_mean      the tree with ``cell_softening="mean"``,
  tree_max_pert  the tree ("max") from positions displaced by a Gaussian of sigma = 1e-6 x the
                 smallest softening (RNG seed 99): the chaos floor, i.e. how far two runs of the
                 SAME method drift apart from a round-off level difference.
Same dt, T (``common.SYSTEMS``), snapshot times and no external potential for all of them.  The
initial conditions of a seed are sampled once and kept as ``<rundir>/<case>/seed<k>/ic.npz``; a
run whose last snapshot exists is not repeated, so methods can be added in a later invocation.

Analysis, per snapshot, of the STARS (the last N_star particles): shrinking-sphere centre,
Lagrangian radii r10/r50/r90, 1D velocity dispersion and mean density inside r_c = 0.5 r50(t=0),
centre drift (and, between methods, the offset of the final centres); and for all particles the
total energy E = K + W, with W from a direct-sum potential (Plummer, pair softening
max(eps_i, eps_j)) for every method, so that the tree's own potential never enters, and the
total-momentum drift.  The comparison table uses the mean over the late window (last 25% of the
snapshots) and, separately, the final snapshot.

``--n-scale`` and ``--t-scale`` shrink the system and the run for smoke tests only.  Wall times are
recorded but are indicative only (shared GPU; they include kernel compilation and snapshot output).
The energy potential is float64 by default (about 2 s per snapshot at N = 1.2e5 on an idle RTX 3080
Laptop); ``--energy-precision float32_kahan`` is ~50x faster and changed W by 2e-8.
Output: ``benchmarks/data/cell_softening_dynamics_<label>_<system>_<variant>_<tag>.json``.
"""
import argparse
import datetime
import inspect
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import G_DEFAULT, SYSTEMS  # noqa: E402
from timing_sweep import device_info  # noqa: E402  (benchmarks/ is on sys.path through common)

METHODS = ("direct", "tree_max", "tree_mean", "tree_max_pert")
QUANTITIES = ("r10", "r50", "r90", "sigma_c", "rho_c")
PAIRS = (("tree_max", "direct"), ("tree_mean", "direct"), ("tree_mean", "tree_max"),
         ("tree_max_pert", "tree_max"))
LATE = 0.25            # late window: this fraction of the snapshots, at the end of the run
PERT = 1e-6            # tree_max_pert: displacement sigma in units of the smallest softening


# ----------------------------------------------------------------------------- setup and runs
def initial_conditions(args, seed, seed_dir):
    """(xv, mass, n_dark) of one seed, sampled once and then always read back from ``ic.npz``.

    A scaled system (``--n-scale``) is sampled under its own name and never touches the IC cache
    of the full system."""
    path = os.path.join(seed_dir, "ic.npz")
    if not os.path.exists(path):
        if args.analyse_only:
            return None
        if args.n_scale == 1:
            xv, mass, n_dark = common.sample_system(args.system, seed)
        else:
            s, key = SYSTEMS[args.system], f"{args.system}__nscale{args.n_scale:g}"
            SYSTEMS[key] = dict(s, N={c: max(1, round(args.n_scale * s["N"][c])) for c in ("dark", "star")})
            xv, mass, n_dark = common.sample_system(key, seed, cache=False)
        os.makedirs(seed_dir, exist_ok=True)
        np.savez(path, xv=xv, mass=mass, n_dark=n_dark)
    d = np.load(path)
    return d["xv"], d["mass"], int(d["n_dark"])


def mean_rule_problem():
    """None when the tree can run ``cell_softening="mean"``; otherwise the reason (no keyword in this
    version of the package, or a libtreeGPU.so built before the switch existed)."""
    import nbody_streams as nbs
    from nbody_streams.tree_gpu import tree_gravity_gpu
    if "mean" not in common.tree_rules_available() or \
            "cell_softening" not in inspect.signature(nbs.run_nbody_gpu_tree).parameters:
        return "this version of nbody_streams.tree_gpu has no cell_softening keyword"
    try:
        tree_gravity_gpu(np.random.default_rng(0).normal(size=(256, 3)), np.ones(256, np.float32), 0.01,
                         G=1.0, cell_softening="mean")
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def perturbed(xv, eps):
    out = xv.copy()
    out[:, :3] += np.random.default_rng(99).normal(scale=PERT * eps.min(), size=(len(xv), 3))
    return out


def finished(d, sim):
    """True when the last snapshot of the run in ``d`` is on disk."""
    import h5py
    path = os.path.join(d, "snapshot.h5")
    if not os.path.exists(path):
        return False
    with h5py.File(path, "r") as f:
        return f"snapshots/snap.{sim['snapshots'] - 1:03d}" in f


def run_one(method, xv, mass, eps, sim, d, args):
    """Run one method into ``d`` and write ``run.json`` (parameters and indicative wall time)."""
    import cupy as cp
    import nbody_streams as nbs
    for f in ("snapshot.times", "run.json"):          # leftovers of an unfinished or overwritten run
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    kw = dict(G=G_DEFAULT, output_dir=d, snapshots=sim["snapshots"], restart_interval=None,
              overwrite=True, verbose=not args.quiet, debug_energy=not args.quiet)
    info = dict(method=method, steps=sim["steps"], dt=sim["dt"], snapshots=sim["snapshots"])
    t0 = time.perf_counter()
    if method == "direct":
        info.update(kernel="plummer", precision="float32_kahan")
        nbs.run_nbody_gpu(xv, mass, 0.0, sim["t_end"], sim["dt"], eps,
                          kernel="plummer", precision="float32_kahan", **kw)
    else:
        rule = "mean" if method == "tree_mean" else "max"
        info.update(theta=args.theta, cell_softening=rule)
        if sim["rule_keyword"]:                       # builds before the switch know only "max"
            kw["cell_softening"] = rule
        nbs.run_nbody_gpu_tree(perturbed(xv, eps) if method == "tree_max_pert" else xv, mass,
                               0.0, sim["t_end"], sim["dt"], eps, theta=args.theta, **kw)
    cp.cuda.Device().synchronize()
    info["wall_s_indicative"] = time.perf_counter() - t0
    info["ms_per_step_indicative"] = 1e3 * info["wall_s_indicative"] / sim["steps"]
    cp.get_default_memory_pool().free_all_blocks()
    json.dump(info, open(os.path.join(d, "run.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- analysis
def shrinking_centre(x, m, shrink=0.85, min_fraction=0.25):
    """Shrinking-sphere centre: from the median position, take the mass-weighted mean of the
    particles inside a sphere whose radius shrinks by ``shrink`` per iteration, until fewer than
    max(100, ``min_fraction`` of the particles) are inside.

    Noise at ``min_fraction=0.25`` for a Plummer sphere (40 realisations): rms centre error
    0.025 r50 for 4096 particles and 0.011 r50 for 20000; it changes r10 by 0.47% and 0.17% (rms)
    and the density inside 0.5 r50 by 0.83% and 0.27%.  The chaos floor includes this noise."""
    n_min = max(100, int(min_fraction * len(x)))
    c = np.median(x, axis=0)
    r = np.sqrt(((x - c) ** 2).sum(1).max())
    while True:
        inside = ((x - c) ** 2).sum(1) < r * r
        if inside.sum() < n_min:
            return c
        c = np.average(x[inside], weights=m[inside], axis=0)
        r *= shrink


def lagrangian_radii(r, m, fractions):
    order = np.argsort(r)
    cum = np.cumsum(m[order])
    return np.interp(np.asarray(fractions) * cum[-1], cum, r[order])


def dispersion_1d(v, m):
    """sqrt(<|v - <v>|^2> / 3), mass weighted."""
    dv = v - np.average(v, weights=m, axis=0)
    return float(np.sqrt(np.average((dv ** 2).sum(1), weights=m) / 3))


def analyse(d, ic, eps, sim, args, pert):
    """Time series and summary of the run in ``d`` (see the module docstring)."""
    from nbody_streams import ParticleReader, compute_nbody_potential_gpu
    xv0, mass, n_dark = ic
    ms, eps_star = mass[n_dark:], float(eps[n_dark:].min())
    # Without species= the runs store all particles, in input order, as the "dark" species (the
    # mass and softening in the file's /properties are placeholders and are not used here).
    # posvel is the float64 integrator state in the simulation frame: kpc and km/s, time in
    # kpc / (km/s).
    reader = ParticleReader(os.path.join(d, "snapshot.h5"))
    ts, centre = {k: [] for k in ("t", *QUANTITIES, "E", "drift", "dp")}, []
    for i in reader.Snapshots:
        part = reader.read_snapshot(int(i))
        xv = part.dark["posvel"]
        x, v = xv[n_dark:, :3], xv[n_dark:, 3:]
        c = shrinking_centre(x, ms, min_fraction=args.centre_fraction)
        r = np.sqrt(((x - c) ** 2).sum(1))
        r10, r50, r90 = lagrangian_radii(r, ms, (0.1, 0.5, 0.9))
        if i == 0:
            if not np.array_equal(xv, perturbed(xv0, eps) if pert else xv0):
                sys.exit(f"{d}: snapshot 0 is not the stored initial conditions; use --overwrite")
            c0, r50_0, r_c = c, r50, 0.5 * r50
            p0, sigma0 = (mass[:, None] * xv[:, 3:]).sum(0), dispersion_1d(v, ms)
        core = r < r_c
        phi = compute_nbody_potential_gpu(xv[:, :3], mass, softening=eps, G=G_DEFAULT,
                                          precision=args.energy_precision, kernel="plummer")
        energy = 0.5 * np.sum(mass * (xv[:, 3:] ** 2).sum(1)) + 0.5 * np.sum(mass * phi.astype(np.float64))
        dp = np.linalg.norm((mass[:, None] * xv[:, 3:]).sum(0) - p0) / (mass.sum() * sigma0)
        for k, val in zip(ts, (part.time, r10, r50, r90, dispersion_1d(v[core], ms[core]),
                               ms[core].sum() / (4 / 3 * np.pi * r_c ** 3), energy,
                               np.linalg.norm(c - c0), dp)):
            ts[k].append(float(val))
        centre.append([float(ci) for ci in c])
    ts["centre"] = centre
    if len(ts["t"]) != len(sim["times"]) or not np.allclose(ts["t"], sim["times"], rtol=1e-8,
                                                            atol=1e-3 * sim["dt"]):
        sys.exit(f"{d}: snapshot times do not match this invocation; use --overwrite or another --rundir")
    ts["t"] = [float(t) for t in sim["times"]]        # the reader's times are rounded to 11 digits
    n_late = max(1, int(np.ceil(LATE * len(ts["t"]))))
    dE = np.abs(np.array(ts["E"]) - ts["E"][0]) / abs(ts["E"][0])
    run = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
    return dict(series=ts, final={q: ts[q][-1] for q in QUANTITIES},
                late={q: float(np.mean(ts[q][-n_late:])) for q in QUANTITIES}, n_late=n_late,
                r50_0=r50_0, r50_0_over_a_star=r50_0 / SYSTEMS[args.system]["a_star"], r_c=r_c,
                sigma0=sigma0, eps_star=eps_star, centre_final=centre[-1],
                max_dE=float(dE.max()), final_dE=float(dE[-1]),
                drift_final_eps_star=ts["drift"][-1] / eps_star, drift_final_r50=ts["drift"][-1] / r50_0,
                dp_final=ts["dp"][-1], dp_max=max(ts["dp"]), run=run, final_xv=xv)


def compare(runs, key):
    """Relative differences of the ``key`` ("late" or "final") values between methods: per seed,
    mean, standard deviation (ddof = 1) and rms over the seeds that have both methods; and the
    difference between the two rules against the chaos floor and the seed scatter.

    With ``key="final"`` the table also has ``centre_offset``: per pair the distance between the
    two runs' stellar centres at the final snapshot, in units of r50(0) and of the stellar
    softening (not a relative difference; for tree_max_pert against tree_max it is the chaos
    floor of the centre).  The satellite as a whole moves identically in every method, so this,
    not the drift of one run, compares the methods."""
    table = {}
    for q in QUANTITIES:
        row = {}
        for a, b in PAIRS:
            d = {s: r[a][key][q] / r[b][key][q] - 1 for s, r in runs.items() if a in r and b in r}
            if d:
                v = np.array(list(d.values()))
                row[f"{a}/{b}-1"] = dict(per_seed=d, mean=v.mean(), rms=np.sqrt((v ** 2).mean()),
                                         std=v.std(ddof=1) if len(v) > 1 else np.nan)
        if "tree_mean/tree_max-1" in row:
            mm = row["tree_mean/tree_max-1"]
            floor = row.get("tree_max_pert/tree_max-1", {}).get("rms", np.nan)
            scatter = row.get("tree_max/direct-1", {}).get("std", np.nan)
            row["mean_vs_max"] = dict(abs_mean=abs(mm["mean"]), rms=mm["rms"], chaos_floor_rms=floor,
                                      seed_scatter_max_vs_direct=scatter,
                                      rms_over_chaos_floor=mm["rms"] / floor if floor > 0 else np.nan,
                                      abs_mean_over_seed_scatter=abs(mm["mean"]) / scatter if scatter > 0 else np.nan)
        table[q] = row
    if key == "final":
        table["centre_offset"] = {}
        for a, b in PAIRS:
            d = {s: np.linalg.norm(np.subtract(r[a]["centre_final"], r[b]["centre_final"]))
                 for s, r in runs.items() if a in r and b in r}
            if d:
                u = {"r50": np.array([d[s] / runs[s][b]["r50_0"] for s in d]),
                     "eps_star": np.array([d[s] / runs[s][b]["eps_star"] for s in d])}
                table["centre_offset"][f"{a}-{b}"] = {
                    f"{stat}_{k}": (dict(zip(d, v)) if stat == "per_seed" else
                                    v.mean() if stat == "mean" else np.sqrt((v ** 2).mean()))
                    for k, v in u.items() for stat in ("per_seed", "mean", "rms")}
    return table


def conservation(runs):
    """Per method: mean and maximum over the seeds of max |dE/E| and of the largest momentum drift."""
    out = {}
    for m in METHODS:
        v = {k: [r[m][k] for r in runs.values() if m in r] for k in ("max_dE", "dp_max")}
        if v["max_dE"]:
            out[m] = dict(n_seeds=len(v["max_dE"]), **{f"{k}_{stat}": float(f(x)) for k, x in v.items()
                                                       for stat, f in (("mean", np.mean), ("max", np.max))})
    return out


def print_tables(out):
    print(f"\n{'seed':>4} {'method':14} {'max|dE/E|':>10} {'drift/eps*':>10} {'drift/r50':>10} "
          f"{'max dp/Msig':>11} {'r50(0)/a*':>9} {'ms/step (indicative)':>21}")
    for s, r in out["runs"].items():
        for m, a in r.items():
            ms = a["run"].get("ms_per_step_indicative", np.nan)
            print(f"{s:>4} {m:14} {a['max_dE']:10.2e} {a['drift_final_eps_star']:10.3f} "
                  f"{a['drift_final_r50']:10.4f} {a['dp_max']:11.1e} {a['r50_0_over_a_star']:9.3f} {ms:21.1f}")
    for key, title in (("late", f"late-window means (last {LATE:.0%} of the snapshots)"), ("final", "final snapshot")):
        cols = [f"{a}/{b}-1" for a, b in PAIRS if any(f"{a}/{b}-1" in row for row in out["compare"][key].values())]
        print(f"\nStars, {title}: relative difference, mean +- std over seeds")
        print(f"{'':8}" + "".join(f"{c:>28}" for c in cols))
        for q in QUANTITIES:
            row = out["compare"][key][q]
            print(f"{q:8}" + "".join(f"{row[c]['mean']:+17.2e} +- {row[c]['std']:7.1e}" for c in cols))
            if "mean_vs_max" in row:
                mv = row["mean_vs_max"]
                print(f"{'':8}  |mean - max|: rms {mv['rms']:.1e}, |mean over seeds| {mv['abs_mean']:.1e}; "
                      f"chaos floor (rms) {mv['chaos_floor_rms']:.1e}; "
                      f"seed scatter of max/direct {mv['seed_scatter_max_vs_direct']:.1e}")
                print(f"{'':8}  ratios: rms / chaos floor {mv['rms_over_chaos_floor']:.2g}; "
                      f"|mean over seeds| / seed scatter {mv['abs_mean_over_seed_scatter']:.2g}")
        for pair, o in out["compare"][key].get("centre_offset", {}).items():
            print(f"centre offset |c_a - c_b|, {pair:24}: mean {o['mean_r50']:.2e} r50(0) = {o['mean_eps_star']:.2e} eps*, "
                  f"rms {o['rms_r50']:.2e} r50(0) = {o['rms_eps_star']:.2e} eps*")
    print(f"\n{'method':14} {'seeds':>5} {'max|dE/E|: mean':>16} {'max':>9} {'max dp/Msig: mean':>18} {'max':>9}")
    for m, c in out["compare"]["conservation"].items():
        print(f"{m:14} {c['n_seeds']:5d} {c['max_dE_mean']:16.2e} {c['max_dE_max']:9.2e} "
              f"{c['dp_max_mean']:18.1e} {c['dp_max_max']:9.1e}")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--variant", required=True, choices=["rule", "species"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--theta", type=float, default=0.6)
    ap.add_argument("--snapshots", type=int, default=41)
    ap.add_argument("--n-scale", type=float, default=1.0, help="smoke tests only: scales both particle numbers")
    ap.add_argument("--t-scale", type=float, default=1.0, help="smoke tests only: scales the run length")
    ap.add_argument("--rundir", required=True, help="snapshot directories go here; must be outside the repository")
    ap.add_argument("--label", default="rtx3080", help="machine label")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default=None)
    ap.add_argument("--centre-fraction", type=float, default=0.25,
                    help="the shrinking sphere stops below max(100, this fraction of the stars)")
    ap.add_argument("--energy-precision", default="float64", choices=["float64", "float32_kahan"],
                    help="precision of the direct-sum potential of the energy diagnostic")
    ap.add_argument("--analyse-only", action="store_true", help="never run anything; analyse what is on disk")
    ap.add_argument("--overwrite", action="store_true", help="repeat runs that are already finished")
    ap.add_argument("--quiet", action="store_true", help="no progress and energy lines from the integrators")
    args = ap.parse_args()

    s = SYSTEMS[args.system]
    if args.variant not in s["eps"]:
        sys.exit(f"{args.system} has no '{args.variant}' softening variant (has: {sorted(s['eps'])})")
    rundir = os.path.realpath(args.rundir)
    if os.path.commonpath([rundir, os.path.realpath(REPO)]) == os.path.realpath(REPO):
        sys.exit("--rundir must be outside the repository")
    out_path = args.out or os.path.join(REPO, "benchmarks", "data", "cell_softening_dynamics_"
                                        f"{args.label}_{args.system}_{args.variant}_{args.tag}.json")

    import nbody_streams as nbs
    steps = round(args.t_scale * s["T"] / s["dt"])
    snapshots = min(args.snapshots, steps + 1)
    sim = dict(dt=s["dt"], steps=steps, t_end=steps * s["dt"], snapshots=snapshots,
               times=np.round(np.linspace(0, steps, snapshots)) * s["dt"],   # the integrators' schedule
               rule_keyword="cell_softening" in inspect.signature(nbs.run_nbody_gpu_tree).parameters)
    methods = list(args.methods)
    problem = mean_rule_problem() if "tree_mean" in methods and not args.analyse_only else None
    if problem:
        print(f"tree_mean: SKIPPED ({problem})", flush=True)
        methods.remove("tree_mean")

    case = f"{args.system}_{args.variant}" + (f"_nscale{args.n_scale:g}" if args.n_scale != 1 else "") \
        + (f"_tscale{args.t_scale:g}" if args.t_scale != 1 else "")
    runs, identical, ics = {}, {}, {}
    for seed in args.seeds:
        seed_dir = os.path.join(rundir, case, f"seed{seed}")
        ic = initial_conditions(args, seed, seed_dir)
        if ic is None:
            print(f"seed {seed}: no initial conditions in {seed_dir}, nothing to analyse", flush=True)
            continue
        xv, mass, n_dark = ic
        eps = common.eps_array(args.system, args.variant, xv[:, :3], mass, n_dark)
        ics[seed] = dict(N=dict(dark=n_dark, star=len(mass) - n_dark), mass_total=mass.sum(),
                         mass_particle=dict(dark=mass[0], star=mass[-1]), eps=dict(dark=eps[0], star=eps[-1]))
        runs[seed] = {}
        for method in methods:
            d = os.path.join(seed_dir, method if method == "direct" else f"{method}_theta{args.theta:g}")
            done = finished(d, sim)
            if args.analyse_only and not done:
                print(f"seed {seed} {method}: no finished run in {d}, skipped", flush=True)
                continue
            if done and (args.analyse_only or not args.overwrite):
                print(f"seed {seed} {method}: finished run found in {d}, not repeated", flush=True)
            else:
                print(f"seed {seed} {method}: running {steps} steps, N = {len(mass):,} -> {d}", flush=True)
                run_one(method, xv, mass, eps, sim, d, args)
            runs[seed][method] = analyse(d, ic, eps, sim, args, pert=method == "tree_max_pert")
        if "tree_max" in runs[seed] and "tree_mean" in runs[seed]:
            identical[seed] = np.array_equal(runs[seed]["tree_max"]["final_xv"], runs[seed]["tree_mean"]["final_xv"])
        for a in runs[seed].values():
            del a["final_xv"]

    if not any(runs.values()):
        sys.exit("no finished run to analyse; nothing written")

    info = device_info("gpu")
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", "nbody_streams"],
                           capture_output=True, text=True).stdout.strip() != ""
    out = dict(
        meta=dict(system=args.system, variant=args.variant, planner=common.PLANNER.get(args.system),
                  softening=common.describe(args.system, args.variant), ic=ics,
                  a_star=s["a_star"], dt=s["dt"], T=sim["t_end"], steps=steps, snapshots=snapshots,
                  theta=args.theta, seeds=args.seeds, methods=methods, n_scale=args.n_scale,
                  t_scale=args.t_scale, G=G_DEFAULT, direct="plummer kernel, float32_kahan",
                  energy="direct-sum Plummer potential, pair softening max(eps_i, eps_j), "
                         f"{args.energy_precision}; same definition for every method",
                  pert_sigma_over_min_eps=PERT, late_window_fraction=LATE, centre_fraction=args.centre_fraction,
                  label=args.label, tag=args.tag,
                  nbody_streams=nbs.__version__, commit=info.get("commit"), nbody_streams_dirty=dirty,
                  gpu=info.get("gpu"), host=info.get("host"), date=datetime.datetime.now().isoformat(timespec="seconds"),
                  wall_times="indicative only: shared GPU, kernel compilation and snapshot output included"),
        runs=runs, compare=dict(late=compare(runs, "late"), final=compare(runs, "final"),
                                conservation=conservation(runs)),
        tree_max_and_tree_mean_final_snapshot_bitwise_identical=identical or None)
    print_tables(out)
    if identical:
        print(f"\nfinal snapshots of tree_max and tree_mean bitwise identical, per seed: {identical}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(jsonable(out), open(out_path, "w"), indent=1)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
