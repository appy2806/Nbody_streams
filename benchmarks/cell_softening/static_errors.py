"""Static force and potential errors of the GPU tree, per cell-softening rule.

    python benchmarks/cell_softening/static_errors.py --tag baseline [--cases control:halves dwarf:rule]

For each case (``control:<name>`` or ``<system>:<eps variant>`` of ``common.py``) the
tree is called once per theta and per rule, and compared with the exact float64 direct
sum (pair softening max(eps_i, eps_j)) at ``--targets`` random particles per species.
Tree and reference get the same float32-rounded positions, masses and softenings, so
only the tree approximation is measured.  Stored per species: relative force error
|a - a_ref| / |a_ref|, relative potential error, and the force error over the species'
median |a_ref| (relative errors are inflated near the centre, where the net force
vanishes).  Output: ``benchmarks/data/cell_softening_static_<label>_<tag>.json``,
rewritten after every case; a ``--cases`` subset is merged into an existing file.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

import cupy as cp
import numpy as np

import common as C
import nbody_streams
from nbody_streams.tree_gpu import tree_gravity_gpu

HERE = os.path.dirname(os.path.abspath(__file__))
ROLES = {f"{s}:{v}": role for s, v, role in C.STATIC_CASES}
ALL_CASES = [f"control:{c}" for c in C.CONTROLS] + list(ROLES)


def build_case(case, seed):
    """(pos, mass, eps, G, {species: particle indices}, info) of one case, float64."""
    name, _, variant = case.partition(":")
    if name == "control":                      # fixed seeds inside common.control
        pos, mass, eps, group = C.control(variant)
        if group is None:
            species = {"all": np.arange(len(pos))}
        else:
            species = {"small_eps": np.flatnonzero(group == 0), "large_eps": np.flatnonzero(group == 1)}
        vals = np.unique(eps)
        info = dict(role="control", softening=dict(eps_values=vals.tolist(), ratio=float(vals[-1] / vals[0])))
        return pos, mass, eps, 1.0, species, info
    xv, mass, n_dark = C.sample_system(name, seed)
    pos = np.ascontiguousarray(xv[:, :3])
    eps = C.eps_array(name, variant, pos, mass, n_dark)
    species = {"dark": np.arange(n_dark), "star": np.arange(n_dark, len(pos))}
    return pos, mass, eps, C.G_DEFAULT, species, dict(role=ROLES[case], softening=C.describe(name, variant))


def norm(a):
    return np.linalg.norm(a, axis=-1)


def run_case(case, args, have_kw):
    pos, mass, eps, G, species, info = build_case(case, args.seed)
    pos32, mass32, eps32 = (np.ascontiguousarray(a, dtype=np.float32) for a in (pos, mass, eps))
    rng = np.random.default_rng(7)             # same targets whatever else is run
    targets = {s: np.sort(rng.choice(ii, min(args.targets, ii.size), replace=False))
               for s, ii in species.items()}
    idx = np.concatenate(list(targets.values()))
    sl, k = {}, 0
    for s, t in targets.items():
        sl[s] = slice(k, k + t.size)
        k += t.size
    a_ref, p_ref = C.exact(pos32, mass32, eps32, idx, G)
    cp.get_default_memory_pool().free_all_blocks()

    info.update(G=G, N={s: int(ii.size) for s, ii in species.items()},
                particle_mass={s: float(np.median(mass32[ii])) for s, ii in species.items()},
                results={}, rule_diff={})
    P, M, E, J = cp.asarray(pos32), cp.asarray(mass32), cp.asarray(eps32), cp.asarray(idx)
    for theta in args.thetas:
        res, first = {}, None
        for rule in args.rules:
            kw = dict(cell_softening=rule) if have_kw else {}
            acc, phi = tree_gravity_gpu(P, M, E, G, theta=theta, **kw)
            assert bool(cp.isfinite(acc).all()) and bool(cp.isfinite(phi).all()), \
                f"{case} theta={theta} {rule}: NaN/inf in the tree output"
            a, p = cp.asnumpy(acc[J]).astype(np.float64), cp.asnumpy(phi[J]).astype(np.float64)
            res[rule] = {}
            for s, q in sl.items():
                da, ar = norm(a[q] - a_ref[q]), norm(a_ref[q])
                r = dict(force=C.error_stats(da / ar),
                         pot=C.error_stats(np.abs(p[q] - p_ref[q]) / np.abs(p_ref[q])),
                         force_abs=C.error_stats(da / np.median(ar)))
                res[rule][s] = r
                print(f"{case:26s} {theta:4.2f} {rule:4s} {s:9s} | "
                      + " ".join(f"{r['force'][c]:.1e}" for c in ("median", "p90", "p99", "max")) + " | "
                      + " ".join(f"{r['pot'][c]:.1e}" for c in ("median", "p90", "p99", "max")), flush=True)
            if first is None:
                first = (acc, phi)
            elif len(args.rules) == 2:         # how far apart the two rules are, over ALL particles
                d = cp.linalg.norm(first[0] - acc, axis=1) / cp.linalg.norm(first[0], axis=1)
                info["rule_diff"][f"{theta:g}"] = dict(
                    max_abs_diff_rules=float(d.max()),
                    acc_bitwise_identical=bool(cp.array_equal(first[0], acc)),
                    phi_bitwise_identical=bool(cp.array_equal(first[1], phi)))
                print(f"{case:26s} {theta:4.2f} {args.rules[0]} vs {args.rules[1]}: "
                      + json.dumps(info["rule_diff"][f"{theta:g}"]), flush=True)
                del d
            del acc, phi
        info["results"][f"{theta:g}"] = res
        del first
        cp.get_default_memory_pool().free_all_blocks()
    del P, M, E, J
    cp.get_default_memory_pool().free_all_blocks()
    return info


def main():
    available = C.tree_rules_available()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", default=ALL_CASES, choices=ALL_CASES, metavar="CASE",
                    help="control:<name> or <system>:<eps variant> (default: all)")
    ap.add_argument("--thetas", nargs="+", type=float, default=[0.4, 0.6, 0.8])
    ap.add_argument("--rules", nargs="+", default=list(available), choices=available)
    ap.add_argument("--label", default="rtx3080", help="machine label")
    ap.add_argument("--tag", required=True, help="e.g. baseline, after")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1, help="seed of the Agama initial conditions")
    ap.add_argument("--targets", type=int, default=4096, help="targets per species")
    args = ap.parse_args()

    out = args.out or os.path.join(os.path.dirname(HERE), "data",
                                   f"cell_softening_static_{args.label}_{args.tag}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    doc = json.load(open(out)) if os.path.exists(out) else {"cases": {}}
    doc["meta"] = dict(
        label=args.label, tag=args.tag, date=datetime.datetime.now().isoformat(timespec="seconds"),
        nbody_streams=nbody_streams.__version__,
        commit=subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip(),
        gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        rules=list(args.rules), thetas=list(args.thetas), seed=args.seed, targets=args.targets)
    print(json.dumps(doc["meta"]), flush=True)
    print(f"{'case':26s} {'th':>4s} {'rule':4s} {'species':9s} | force rel. error: median p90 p99 max"
          " | potential rel. error: median p90 p99 max", flush=True)
    for case in args.cases:
        doc["cases"][case] = run_case(case, args, have_kw=len(available) > 1)
        json.dump(doc, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
