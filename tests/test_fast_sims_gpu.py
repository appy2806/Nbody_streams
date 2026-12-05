"""GPU backend of nbody_streams.fast_sims against the Agama (CPU) backend.

The two backends share the driver code: release times, random offsets and
potentials are built from the same numbers, so for the same ``seed`` they
produce the same stream up to the accuracy of the orbit integration.  What is
tested here:

1. the pieces only the GPU backend has (backend selection, force derivatives
   by finite differences, the perturber and progenitor potentials);
2. whole streams, particle by particle, against the CPU backend.

Host: MWPotential22 (three Miyamoto-Nagai discs, two Dehnen spheres, NFW),
read by both codes from the same INI file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

agama = pytest.importorskip("agama")
cp = pytest.importorskip("cupy")
agama.setUnits(mass=1, length=1, velocity=1)

from nbody_streams import fast_sims                                   # noqa: E402
from nbody_streams.agama_helper import PotentialGPU                   # noqa: E402
from nbody_streams.fast_sims import _backend as B                     # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "nbody_streams" / "data" / "potentials"
MW_POT_FILE = DATA_DIR / "MWPotential22.ini"

PROG_MASS = 20_000          # Msun
PROG_SCALE = 0.01           # kpc
SAT_XV = np.array([-10.93, -3.36, -22.2, 70.4, 188.58, 95.84])
TIME_TOTAL = 3.0
TIME_END = 13.78
PERTURBER = dict(mass=5e7, scaleRadius=0.3, time_impact=12.6,
                 w_subhalo_impact=np.array([10.0, 5.0, 6.0, 100.0, -50.0, 20.0]))


@pytest.fixture(scope="module")
def host_cpu():
    return agama.Potential(str(MW_POT_FILE))


@pytest.fixture(scope="module")
def host_gpu():
    return PotentialGPU(file=str(MW_POT_FILE))


def _spray(pot, n=600, **kw):
    args = dict(initmass=PROG_MASS, sat_cen_present=SAT_XV, scaleradius=PROG_SCALE,
                num_particles=n, time_total=TIME_TOTAL, time_end=TIME_END, seed=11)
    args.update(kw)
    return fast_sims.create_particle_spray_stream(pot, **args)


def _dx(a, b):
    return np.linalg.norm(np.asarray(a)[..., :3] - np.asarray(b)[..., :3], axis=-1)


# ---------------------------------------------------------------------------
# 1. Backend pieces
# ---------------------------------------------------------------------------

def test_backend_follows_the_host(host_cpu, host_gpu):
    assert B._select_backend(host_cpu).name == "cpu"
    assert B._select_backend(host_gpu).name == "gpu"
    assert B._select_backend(host_cpu, "cpu").name == "cpu"
    assert B._select_backend(host_gpu, "GPU").name == "gpu"
    with pytest.raises(TypeError, match="PotentialGPU host"):
        B._select_backend(host_cpu, "gpu")
    with pytest.raises(TypeError, match="agama.Potential host"):
        B._select_backend(host_gpu, "cpu")
    with pytest.raises(ValueError, match="backend must be"):
        B._select_backend(host_cpu, "cuda")
    with pytest.raises(TypeError, match="PotentialGPU host"):
        _spray(host_cpu, backend="gpu")
    with pytest.raises(ValueError, match="backend must be"):
        _spray(host_gpu, backend="fast")


def test_gravitational_constant():
    assert B._G_KPC_KMS_MSUN == agama.G


@pytest.mark.parametrize("precision, med, tol", [("float64", 1e-9, 1e-6),
                                                 ("float32", 1e-3, 3e-2)])
def test_force_derivatives(host_cpu, precision, med, tol):
    """Finite differences of the in-kernel force == Agama's analytic
    derivatives, with a time per point and a moving component.  In single
    precision the rounding noise of the force (1e-7) is divided by the
    relative step (1e-3)."""
    tt = np.linspace(0.0, 3.0, 60)
    track = np.column_stack([tt, 30 * np.cos(tt), 30 * np.sin(tt), 5 * tt])
    sat = dict(type="Plummer", mass=3e10, scaleRadius=2.0)
    pa = agama.Potential(host_cpu, agama.Potential(center=track, **sat))
    pg = PotentialGPU(file=str(MW_POT_FILE), precision=precision) \
        + PotentialGPU(center=track, precision=precision, **sat)
    rng = np.random.default_rng(0)
    pos = rng.normal(0.0, 12.0, (1500, 3))
    t = rng.uniform(0.0, 3.0, 1500)
    ref = B._CPUBackend().force_deriv(pa, pos, t)
    got = B._GPUBackend().force_deriv(pg, pos, t)
    assert got.shape == ref.shape == (1500, 6)
    # relative to the size of the tensor at each point
    err = np.abs(got - ref).max(axis=1) / np.abs(ref).max(axis=1)
    assert np.median(err) < med and err.max() < tol
    # a scalar time is broadcast
    got0 = B._GPUBackend().force_deriv(pg, pos, 1.0)
    ref0 = B._CPUBackend().force_deriv(pa, pos, 1.0)
    assert (np.abs(got0 - ref0).max(axis=1) / np.abs(ref0).max(axis=1)).max() < tol


def test_jacobi_radius_matches(host_cpu, host_gpu):
    from nbody_streams.fast_sims.spray import _get_jacobi_rad_vel_mtx
    rng = np.random.default_rng(4)
    orbit = np.column_stack([rng.normal(0, 15, (200, 3)), rng.normal(0, 150, (200, 3))])
    for eig in (True, False):
        rc, vc, Rc = _get_jacobi_rad_vel_mtx(host_cpu, orbit, 2e4, eigenvalue_method=eig)
        rg, vg, Rg = _get_jacobi_rad_vel_mtx(host_gpu, orbit, 2e4, eigenvalue_method=eig)
        assert np.abs(rg / rc - 1).max() < 1e-6 and np.abs(vg / vc - 1).max() < 1e-6
        assert np.array_equal(Rc, Rg)


@pytest.mark.parametrize("kind, extra", [
    ("Plummer", {}),
    pytest.param("King", dict(W0=5, trunc=1), marks=pytest.mark.xfail(
        strict=True, reason="MultipolePotentialGPU resamples Agama's non-log-uniform "
        "King grid with a cubic: force errors up to 1e-2 inside the scale radius")),
    ("Plummer_withRcut", {}),
])
def test_progenitor_potential(kind, extra):
    pc = B._CPUBackend().progenitor(PROG_MASS, PROG_SCALE, kind, **extra)
    pg = B._GPUBackend().progenitor(PROG_MASS, PROG_SCALE, kind, **extra)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 3))
    x *= (PROG_SCALE * 10 ** rng.uniform(-1.5, 2.0, 500) / np.linalg.norm(x, axis=1))[:, None]
    fc = pc.force(x)
    fg = cp.asnumpy(pg.force(cp.asarray(x)))
    assert (np.linalg.norm(fg - fc, axis=1) / np.linalg.norm(fc, axis=1)).max() < 1e-5


@pytest.mark.parametrize("trunc", [True, False])
@pytest.mark.parametrize("window", [None, 0.4])
def test_perturber_potential(host_cpu, host_gpu, trunc, window):
    """The GPU perturber is the same potential on the same orbit, with the
    same on/off table; Agama samples its centre at the integrator's steps and
    the GPU densely, so they differ by Agama's interpolation of the orbit."""
    spec = dict(PERTURBER, trunc_nfw=trunc)
    if window is not None:
        spec["time_window"] = window
    pg = B._GPUBackend().perturber(spec, host_gpu, TIME_TOTAL, TIME_END)
    pc = B._CPUBackend().perturber(spec, host_cpu, TIME_TOTAL, TIME_END)
    # the centre at the impact time is the impact point
    c_imp = np.array(pg._spline(spec["time_impact"]))
    assert np.abs(c_imp - spec["w_subhalo_impact"][:3]).max() < 1e-5
    rng = np.random.default_rng(8)
    off = rng.normal(0.0, 1.0, (200, 3))
    t_lo = TIME_END - TIME_TOTAL
    edges = [] if window is None else [spec["time_impact"] - window / 2,
                                       spec["time_impact"] + window / 2]
    times = [t_lo + 0.01, spec["time_impact"] - 0.31, spec["time_impact"],
             spec["time_impact"] + 0.11, TIME_END - 0.01]
    times += [e + d for e in edges for d in (-1e-3, +1e-3)]
    for t in times:
        x = np.array(pg._spline(t)) + off
        fg = cp.asnumpy(pg.force(cp.asarray(x), t=t))
        fc = pc.force(x, t=t)
        on = window is None or abs(t - spec["time_impact"]) < window / 2
        if on:
            rel = np.linalg.norm(fg - fc, axis=1) / np.linalg.norm(fc, axis=1)
            assert np.median(rel) < 2e-3, t
        else:
            assert np.abs(fg).max() == 0.0 and np.abs(fc).max() == 0.0, t


# ---------------------------------------------------------------------------
# 2. Whole streams
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(prog_pot_kind="Plummer"),
    dict(prog_pot_kind="King", W0=4),
    dict(prog_pot_kind="Plummer_withRcut", dissolve_progenitor=True),
    dict(prog_pot_kind="Plummer", gala_modified=False,
         create_ic_method=fast_sims.create_ic_particle_spray_fardal2015),
    dict(prog_pot_kind="Plummer", eigenvalue_method=False),
], ids=["plummer", "king", "rcut-dissolve", "fardal", "radial-rj"])
def test_stream_matches_cpu(host_cpu, host_gpu, kw):
    c = _spray(host_cpu, **kw)
    g = _spray(host_gpu, **kw)
    assert g["part_xv"].shape == c["part_xv"].shape == (600, 6)
    assert g["part_xv"].dtype == np.float64 and np.all(np.isfinite(g["part_xv"]))
    assert np.array_equal(g["times"].shape, c["times"].shape)
    assert np.abs(g["times"] - c["times"]).max() < 1e-6
    # progenitor: Agama returns it in single precision
    assert _dx(g["prog_xv"], c["prog_xv"]).max() < 2e-4
    d = _dx(g["part_xv"], c["part_xv"])
    assert np.median(d) < 1e-3
    # the tail: particles that pass the progenitor again differ more
    assert np.percentile(d, 90) < 2e-2
    assert np.abs(g["part_xv"][:, 3:] - c["part_xv"][:, 3:]).max(axis=1).mean() < 0.1


@pytest.mark.parametrize("spec", [
    dict(PERTURBER),
    dict(PERTURBER, time_window=0.5),
    dict(PERTURBER, trunc_nfw=False, time_window=5.0),
], ids=["always-on", "window", "nfw-window-clipped"])
def test_perturbed_stream_matches_cpu(host_cpu, host_gpu, spec):
    c = _spray(host_cpu, prog_pot_kind="Plummer", add_perturber=spec)
    g = _spray(host_gpu, prog_pot_kind="Plummer", add_perturber=spec)
    assert _dx(g["prog_xv"], c["prog_xv"]).max() < 5e-3
    d = _dx(g["part_xv"], c["part_xv"])
    assert np.median(d) < 5e-3 and np.percentile(d, 90) < 5e-2
    # and the perturber did something
    plain = _spray(host_gpu, prog_pot_kind="Plummer")
    assert np.median(_dx(g["part_xv"], plain["part_xv"])) > 10 * np.median(d)


def test_snapshots_at_common_times(host_cpu, host_gpu):
    c = _spray(host_cpu, prog_pot_kind="Plummer", save_rate=7)
    g = _spray(host_gpu, prog_pot_kind="Plummer", save_rate=7)
    assert g["part_xv"].shape == c["part_xv"].shape == (600, 7, 6)
    assert np.array_equal(g["times"], c["times"]) and g["prog_xv"].shape == (7, 6)
    assert _dx(g["prog_xv"], c["prog_xv"]).max() < 2e-4
    # a particle exists from its release on: NaN before, finite after
    t_release = np.repeat(np.linspace(TIME_END - TIME_TOTAL, TIME_END, 301), 2)[:600]
    save = np.linspace(TIME_END - TIME_TOTAL, TIME_END - 1e-6, 7)
    born = save[None, :] >= t_release[:, None]
    assert np.array_equal(np.isfinite(g["part_xv"]).all(axis=2), born)
    # the CPU path agrees, except in the sample taken exactly at a release
    # time, where Agama's interpolator returns NaN
    cfin = np.isfinite(c["part_xv"]).all(axis=2)
    after = save[None, :] > t_release[:, None]
    assert np.array_equal(cfin[after], born[after]) and not cfin[~born].any()
    both = cfin & born
    d = _dx(g["part_xv"], c["part_xv"])[both]
    assert np.median(d) < 1e-3 and np.percentile(d, 90) < 2e-2
    # the last snapshot is the single-snapshot stream, 1e-6 time units earlier
    one = _spray(host_gpu, prog_pot_kind="Plummer")
    assert _dx(g["part_xv"][:, -1], one["part_xv"]).max() < 1e-3


def test_custom_stripping_times(host_cpu, host_gpu):
    rng = np.random.default_rng(5)
    n = 400
    strip = np.sort(rng.uniform(TIME_END - TIME_TOTAL, TIME_END - 0.05, n // 2 + 1))
    c = _spray(host_cpu, n=n, prog_pot_kind="Plummer", time_stripping=strip)
    g = _spray(host_gpu, n=n, prog_pot_kind="Plummer", time_stripping=strip)
    d = _dx(g["part_xv"], c["part_xv"])
    assert np.median(d) < 1e-3 and np.percentile(d, 90) < 2e-2


def test_seed_and_convergence(host_gpu):
    a = _spray(host_gpu, prog_pot_kind="Plummer")
    b = _spray(host_gpu, prog_pot_kind="Plummer")
    assert np.array_equal(a["part_xv"], b["part_xv"])           # deterministic
    other = _spray(host_gpu, prog_pot_kind="Plummer", seed=12)
    assert np.median(_dx(a["part_xv"], other["part_xv"])) > 1e-2
    # tightening the integration changes the stream by less than the
    # difference from the CPU backend allowed above
    tight = _spray(host_gpu, prog_pot_kind="Plummer", accuracy_integ=1e-10)
    assert np.median(_dx(a["part_xv"], tight["part_xv"])) < 1e-4


def test_float32_host():
    """A precision='float32' host gives the same stream to the level its
    rounding noise allows; the release points (finite differences of a noisy
    force) move by ~1e-4 of the tidal radius."""
    g64 = _spray(PotentialGPU(file=str(MW_POT_FILE)), prog_pot_kind="Plummer")
    g32 = _spray(PotentialGPU(file=str(MW_POT_FILE), precision="float32"),
                 prog_pot_kind="Plummer")
    d = _dx(g32["part_xv"], g64["part_xv"])
    assert np.median(d) < 5e-3 and np.percentile(d, 90) < 5e-2


def test_gpu_backend_without_agama_objects(host_gpu, monkeypatch):
    """A Plummer progenitor in a PotentialGPU host never touches Agama."""
    import nbody_streams.fast_sims.spray as S
    ref = _spray(host_gpu, prog_pot_kind="Plummer")
    monkeypatch.setattr(S, "AGAMA_AVAILABLE", False)
    monkeypatch.setattr(B, "AGAMA_AVAILABLE", False)
    monkeypatch.setattr(S, "agama", None, raising=False)
    out = _spray(host_gpu, prog_pot_kind="Plummer")
    assert np.array_equal(out["part_xv"], ref["part_xv"])
    with pytest.raises(ImportError, match="tabulated by Agama"):
        _spray(host_gpu, prog_pot_kind="King")
