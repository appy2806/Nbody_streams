"""
test_cell_softening.py -- The ``cell_softening`` option of the GPU tree.

Cell (multipole) interactions use eps2 = max(eps_i^2, eps_cell^2), with
eps_cell the mass-weighted mean of eps^2 over the cell's particles ("mean",
default) or their largest softening ("max").

  1. The default is "mean".
  2. Uniform softening: "mean" and "max" are bitwise identical.
  3. Mixed softening: "mean" lowers the force error of the small-softening
     species and leaves the large-softening species unchanged.
  4. The two rules give different forces for mixed softening.
  5. The rule can be switched on a reused TreeGPU handle.
  6. Invalid values raise ValueError.
  7. Massless tracers do not enter the cell softening.
  8. run_nbody_gpu_tree accepts cell_softening.
  9. A library built before the option existed: the default falls back to
     "max" with a warning, an explicit "mean" raises.
"""

import tempfile

import numpy as np
import cupy as cp
import pytest

from nbody_streams.tree_gpu import tree_gravity_gpu, TreeGPU, run_nbody_gpu_tree
from nbody_streams.tree_gpu import _force


def _plummer(n, a, rng):
    r = a / np.sqrt(rng.uniform(1e-6, 0.999, n) ** (-2.0 / 3.0) - 1.0)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    return r[:, None] * u


def _two_species(n, seed=0):
    """Light compact "stars" (25% of the particles, 2% of the mass, a = 0.1,
    eps = 0.002) inside "dark matter" (a = 1, eps = 0.05); G = 1, M = 1.
    Returns float32 CuPy pos, mass, eps and the boolean star mask (NumPy)."""
    rng = np.random.default_rng(seed)
    ns = n // 4
    nd = n - ns
    x = np.vstack([_plummer(nd, 1.0, rng), _plummer(ns, 0.1, rng)])
    m = np.concatenate([np.full(nd, 0.98 / nd), np.full(ns, 0.02 / ns)])
    eps = np.concatenate([np.full(nd, 0.05), np.full(ns, 0.002)])
    star = np.arange(n) >= nd
    return (cp.asarray(x, dtype=cp.float32), cp.asarray(m, dtype=cp.float32),
            cp.asarray(eps, dtype=cp.float32), star)


def _direct_acc(pos, mass, eps, idx, chunk=64):
    """Float64 direct-sum acceleration (G = 1) on particles ``idx`` with pair
    softening max(eps_i, eps_j)."""
    x = pos.astype(cp.float64)
    m = mass.astype(cp.float64)
    e = eps.astype(cp.float64)
    out = []
    for s in range(0, len(idx), chunk):
        t = cp.asarray(idx[s:s + chunk])
        d = x[None, :, :] - x[t][:, None, :]
        r2 = (d * d).sum(axis=2) + cp.maximum(e[None, :], e[t][:, None]) ** 2
        out.append(((m[None, :] / (r2 * cp.sqrt(r2)))[:, :, None] * d).sum(axis=1))
    return cp.asnumpy(cp.concatenate(out))


def _rel_err(acc, ref, idx):
    a = cp.asnumpy(acc[cp.asarray(idx)]).astype(np.float64)
    return np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)


def test_default_is_mean():
    pos, mass, eps, _ = _two_species(20_000)
    with TreeGPU(100) as tree:
        assert tree.cell_softening == "mean"
        assert _force._lib.tree_get_cell_softening(tree._ptr) == 1
    acc0, phi0 = tree_gravity_gpu(pos, mass, eps, G=1.0)
    acc1, phi1 = tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="mean")
    assert cp.array_equal(acc0, acc1) and cp.array_equal(phi0, phi1)
    # a handle without the argument, and None, mean the default too
    with TreeGPU(len(pos)) as tree:
        acc2, phi2 = tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree, cell_softening=None)
    assert cp.array_equal(acc0, acc2) and cp.array_equal(phi0, phi2)


@pytest.mark.parametrize("n", [20_000, 100_000])
@pytest.mark.parametrize("as_array", [False, True])
def test_uniform_softening_bitwise_identical(n, as_array):
    rng = np.random.default_rng(n)
    pos = cp.asarray(_plummer(n, 1.0, rng), dtype=cp.float32)
    mass = cp.asarray(rng.uniform(0.2, 5.0, n) / n, dtype=cp.float32)   # unequal masses
    eps = cp.full(n, 0.0123, dtype=cp.float32) if as_array else 0.0123
    acc0, phi0 = tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="max")
    acc1, phi1 = tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="mean")
    assert cp.array_equal(acc0, acc1)
    assert cp.array_equal(phi0, phi1)


def test_mixed_softening_accuracy():
    n = 60_000
    pos, mass, eps, star = _two_species(n, seed=1)
    rng = np.random.default_rng(5)
    i_star = rng.choice(np.flatnonzero(star), 200, replace=False)
    i_dm = rng.choice(np.flatnonzero(~star), 200, replace=False)
    ref_star = _direct_acc(pos, mass, eps, i_star)
    ref_dm = _direct_acc(pos, mass, eps, i_dm)

    err = {}
    for rule in ("max", "mean"):
        acc, _ = tree_gravity_gpu(pos, mass, eps, G=1.0, theta=0.6, cell_softening=rule)
        err[rule] = (np.median(_rel_err(acc, ref_star, i_star)),
                     np.median(_rel_err(acc, ref_dm, i_dm)))
    # small-softening species: the cell maximum over-softens its own mass
    assert err["mean"][0] < err["max"][0] / 3.0
    # large-softening species: unchanged
    assert err["max"][1] / 1.5 < err["mean"][1] < err["max"][1] * 1.5


def test_rules_differ_for_mixed_softening():
    pos, mass, eps, _ = _two_species(20_000, seed=2)
    acc0, phi0 = tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="max")
    acc1, phi1 = tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="mean")
    assert not cp.array_equal(acc0, acc1)
    assert not cp.array_equal(phi0, phi1)


def test_switch_rule_on_reused_handle():
    n = 30_000
    pos, mass, eps, _ = _two_species(n, seed=3)
    one = {rule: tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening=rule)
           for rule in ("max", "mean")}

    def same(res, rule):
        return cp.array_equal(res[0], one[rule][0]) and cp.array_equal(res[1], one[rule][1])

    with TreeGPU(n) as tree:
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree), "mean")
        # the keyword updates the handle ...
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree,
                                     cell_softening="max"), "max")
        assert tree.cell_softening == "max"
        assert _force._lib.tree_get_cell_softening(tree._ptr) == 0
        # ... which keeps it when the keyword is omitted
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree), "max")
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree,
                                     cell_softening="mean"), "mean")
        assert tree.cell_softening == "mean"
        # the attribute does the same
        tree.cell_softening = "max"
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree), "max")

    with TreeGPU(n, cell_softening="max") as tree:
        assert tree.cell_softening == "max"
        assert same(tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree), "max")


def test_invalid_value_raises():
    pos, mass, eps, _ = _two_species(1000)
    for bad in ("median", "MEAN", 1):
        with pytest.raises(ValueError, match="cell_softening"):
            TreeGPU(1000, cell_softening=bad)
    with pytest.raises(ValueError, match="cell_softening"):
        tree_gravity_gpu(pos, mass, eps, G=1.0, cell_softening="median")
    with TreeGPU(1000) as tree:
        with pytest.raises(ValueError, match="cell_softening"):
            tree_gravity_gpu(pos, mass, eps, G=1.0, tree=tree, cell_softening="median")
        with pytest.raises(ValueError, match="cell_softening"):
            tree.cell_softening = "median"
        with pytest.raises(ValueError, match="cell_softening"):
            tree.cell_softening = None
        assert tree.cell_softening == "mean"


def test_massless_tracers_do_not_enter_cell_softening():
    n = 30_000
    pos, mass, eps, _ = _two_species(n, seed=4)
    tracer = cp.arange(n) % 5 == 0
    massive = ~tracer
    mass = cp.where(tracer, cp.float32(0.0), mass)
    eps_small = cp.where(tracer, cp.float32(0.001), eps)   # below every massive particle
    eps_large = cp.where(tracer, cp.float32(0.5), eps)     # above every massive particle

    res = {}
    for rule in ("mean", "max"):
        for name, e in (("small", eps_small), ("large", eps_large)):
            acc, phi = tree_gravity_gpu(pos, mass, e, G=1.0, cell_softening=rule)
            assert bool(cp.isfinite(acc).all()) and bool(cp.isfinite(phi).all())
            res[rule, name] = acc[massive], phi[massive]
    # mean: the tracers have zero weight, so their softening changes nothing
    # for the massive particles
    assert cp.array_equal(res["mean", "small"][0], res["mean", "large"][0])
    assert cp.array_equal(res["mean", "small"][1], res["mean", "large"][1])
    # max: it does (this is what the comparison above is sensitive to)
    assert not cp.array_equal(res["max", "small"][0], res["max", "large"][0])


def test_run_nbody_gpu_tree_cell_softening():
    n = 4000
    pos, mass, eps, _ = _two_species(n, seed=6)
    rng = np.random.default_rng(7)
    xv0 = np.hstack([cp.asnumpy(pos).astype(np.float64), 0.3 * rng.normal(size=(n, 3))])
    out = {}
    for rule in ("max", "mean"):
        with tempfile.TemporaryDirectory() as d:
            out[rule] = run_nbody_gpu_tree(
                xv0, cp.asnumpy(mass), 0.0, 5e-3, 1e-3, cp.asnumpy(eps), G=1.0,
                theta=0.6, cell_softening=rule, output_dir=d, save_snapshots=False,
                verbose=False, restart_interval=None)
        assert out[rule].shape == (n, 6) and np.isfinite(out[rule]).all()
    # the option reaches the tree
    assert not np.array_equal(out["max"], out["mean"])
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="cell_softening"):
            run_nbody_gpu_tree(xv0, cp.asnumpy(mass), 0.0, 5e-3, 1e-3, cp.asnumpy(eps),
                               G=1.0, cell_softening="median", output_dir=d,
                               save_snapshots=False, verbose=False, restart_interval=None)


def test_library_without_the_option(monkeypatch):
    """Python-side behaviour with a libtreeGPU.so built before the option
    existed (simulated: the library calls are skipped, as they would be)."""
    monkeypatch.setattr(_force, "_HAS_CELL_SOFTENING", False)
    with pytest.warns(RuntimeWarning, match="nbody-build-tree"):
        tree = TreeGPU(100)
    assert tree.cell_softening == "max"
    with pytest.raises(RuntimeError, match="nbody-build-tree"):
        tree.cell_softening = "mean"
    tree.close()
    with pytest.raises(RuntimeError, match="nbody-build-tree"):
        TreeGPU(100, cell_softening="mean")
    with TreeGPU(100, cell_softening="max") as tree:
        assert tree.cell_softening == "max"
