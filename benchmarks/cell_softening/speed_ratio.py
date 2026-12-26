"""Cost of the "mean" cell-softening rule relative to "max": a ratio, not a timing.

    python benchmarks/cell_softening/speed_ratio.py [--cases dwarf:rule gc_small:species]

Both rules are timed in one process on one reused tree handle, alternating
call by call, and the minimum over ``--calls`` calls of each is kept.  Only
the ratio mean / max is meaningful on a GPU shared with other work.  Two
ratios are printed: for the whole force call (build, multipoles, groups,
walk) and for the multipole pass alone, the only stage the rule changes,
together with that pass's share of a call.
"""
import argparse
import json
import os
import time

import cupy as cp
import numpy as np

import common as C
from nbody_streams.tree_gpu import TreeGPU, tree_gravity_gpu
from nbody_streams.tree_gpu._force import _lib

HERE = os.path.dirname(os.path.abspath(__file__))


def load(case):
    name, _, variant = case.partition(":")
    if name == "control":
        pos, mass, eps, _ = C.control(variant)
        return pos, mass, eps
    xv, mass, n_dark = C.sample_system(name, 1)
    return xv[:, :3], mass, C.eps_array(name, variant, xv[:, :3], mass, n_dark)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", default=["control:uniform", "control:stars_in_dm", "dwarf:rule",
                                                   "dwarf_compact_15:species", "gc_small:species"])
    ap.add_argument("--theta", type=float, default=0.6)
    ap.add_argument("--calls", type=int, default=30, help="calls per rule (interleaved)")
    ap.add_argument("--repeats", type=int, default=3, help="independent repeats of the whole comparison")
    ap.add_argument("--label", default="rtx3080")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(HERE), "data", f"cell_softening_speed_{args.label}.json")
    sync = cp.cuda.Device().synchronize
    doc = dict(theta=args.theta, calls=args.calls, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               note="minimum over interleaved calls; only the ratio is meaningful", cases={})
    for case in args.cases:
        pos, mass, eps = (cp.asarray(np.asarray(a, dtype=np.float32)) for a in load(case))
        ratios, mratios, share = [], [], []
        with TreeGPU(len(pos), theta=args.theta) as tree:
            for rule in ("max", "mean"):                     # warm-up, both rules
                tree_gravity_gpu(pos, mass, eps, 1.0, tree=tree, cell_softening=rule)
            for _ in range(args.repeats):
                best = {"max": np.inf, "mean": np.inf}
                for k in range(2 * args.calls):
                    rule = ("max", "mean")[(k + (k // 2)) % 2]   # max mean mean max ...: no fixed order
                    sync()
                    t0 = time.perf_counter()
                    tree_gravity_gpu(pos, mass, eps, 1.0, tree=tree, cell_softening=rule)
                    sync()
                    best[rule] = min(best[rule], time.perf_counter() - t0)
                ratios.append(best["mean"] / best["max"])
                call = best["max"]
                # the multipole pass alone, repeated on the tree the last call left on the handle
                best = {"max": np.inf, "mean": np.inf}
                for k in range(8 * args.calls):
                    rule = ("max", "mean")[(k + (k // 2)) % 2]
                    tree.cell_softening = rule
                    sync()
                    t0 = time.perf_counter()
                    _lib.tree_compute_multipoles(tree._ptr)
                    sync()
                    best[rule] = min(best[rule], time.perf_counter() - t0)
                mratios.append(best["mean"] / best["max"])
                share.append(best["max"] / call)
        doc["cases"][case] = dict(N=int(len(pos)), ratio_mean_over_max=[float(r) for r in ratios],
                                  multipole_ratio_mean_over_max=[float(r) for r in mratios],
                                  multipole_share_of_call=[float(r) for r in share])
        print(f"{case:26s} N = {len(pos):>9,}  call: mean / max = " + "  ".join(f"{r:.3f}" for r in ratios)
              + "  | multipole pass: " + "  ".join(f"{r:.3f}" for r in mratios)
              + f"  (pass = {100 * np.median(share):.1f}% of a call)", flush=True)
        del pos, mass, eps
        cp.get_default_memory_pool().free_all_blocks()
    json.dump(doc, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
