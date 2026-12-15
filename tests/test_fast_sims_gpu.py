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

import os
import subprocess
import sys
import warnings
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
    ("King", dict(W0=5, trunc=1)),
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


# ---------------------------------------------------------------------------
# 3. Restricted N-body
# ---------------------------------------------------------------------------

DWARF_MASS = 1e8            # Msun
DWARF_SCALE = 0.5           # kpc


def _dwarf(n, seed=1):
    """Plummer satellite of n particles around SAT_XV (equal masses)."""
    pot = agama.Potential(type='Plummer', mass=DWARF_MASS, scaleRadius=DWARF_SCALE)
    df = agama.DistributionFunction(type='quasispherical', potential=pot)
    agama.setRandomSeed(seed)
    xv, m = agama.GalaxyModel(pot, df).sample(n)
    return xv + SAT_XV, m


def _rnb(pot, initmass=DWARF_MASS, **kw):
    args = dict(sat_cen_present=SAT_XV, time_total=TIME_TOTAL, time_end=TIME_END,
                step_size=10, save_rate=13)
    args.update(kw)
    return fast_sims.run_restricted_nbody(pot, initmass, **args)


def _radii(res, k):
    return np.linalg.norm(res["part_xv"][:, k, :3] - res["prog_xv"][k, :3], axis=1)


def test_rnb_update_times(host_cpu, host_gpu):
    """The GPU updates the satellite about as often as the CPU (the same
    rule on the same stepper), at times spread over the orbital phase.  The
    trajectory itself is a 'dprkn8' orbit."""
    tc, oc, ec = B._CPUBackend().progenitor_orbit(SAT_XV, host_cpu, 3.0, TIME_END, False, 10)
    tg, og, eg = B._GPUBackend().progenitor_orbit(SAT_XV, host_gpu, 3.0, TIME_END, False, 10)
    assert eg[0] == tg[0] == TIME_END - 3.0 and eg[-1] == tg[-1] == TIME_END
    assert np.all(np.diff(eg) > 0) and np.all(np.diff(tg) > 0)
    assert abs(len(eg) - len(ec)) <= 0.15 * len(ec)
    # the orbit itself, at the CPU's step times
    from scipy.interpolate import CubicHermiteSpline
    pos = CubicHermiteSpline(tg, og[:, :3], og[:, 3:])(tc)
    assert np.abs(pos - oc[:, :3]).max() < 1e-4
    # forwards, from the same point (there and back at the default accuracy)
    tf, of, ef = B._GPUBackend().progenitor_orbit(og[0], host_gpu, 3.0, TIME_END, True, 10)
    assert np.abs(of[-1, :3] - SAT_XV[:3]).max() < 1e-4 and len(ef) == len(eg)
    # the number of updates is the step count of 'dop853', not of 'dprkn8'
    be = B._GPUBackend()
    n853 = be.dense_orbit(host_gpu, SAT_XV, -3.0, TIME_END, method="dop853")[2]
    n8 = be.dense_orbit(host_gpu, SAT_XV, -3.0, TIME_END)[2]
    assert len(eg) - 1 == int(np.ceil(n853 / 10)) != int(np.ceil(n8 / 10))
    # short steps near pericentre: the shortest interval is where r is small
    r_mid = np.linalg.norm(CubicHermiteSpline(tg, og[:, :3], og[:, 3:])(
        0.5 * (eg[1:] + eg[:-1])), axis=1)
    assert r_mid[np.argmin(np.diff(eg))] < np.median(r_mid)


def test_rnb_matches_cpu_statistically(host_cpu, host_gpu):
    kw = dict(scaleradius=DWARF_SCALE, num_particles=3000, prog_pot_kind="Plummer", seed=5)
    c = _rnb(host_cpu, **kw)
    g = _rnb(host_gpu, **kw)
    assert g["part_xv"].shape == c["part_xv"].shape == (3000, 13, 6)
    assert np.all(np.isfinite(g["part_xv"])) and np.array_equal(g["times"], c["times"])
    # the same particles at the start (sampled by Agama with the same seed)
    assert np.abs(g["part_xv"][:, 0] - c["part_xv"][:, 0]).max() < 1e-3
    assert _dx(g["prog_xv"], c["prog_xv"]).max() < 1e-2
    # bound-mass history
    fc, fg = c["bound_mass"] / DWARF_MASS, g["bound_mass"] / DWARF_MASS
    assert fg[0] == 1.0 and np.all(np.diff(fg) < 0.02)
    assert np.abs(fg - fc).max() < 0.06
    assert 0.02 < fg[-1] < 0.5                      # stripped, not gone
    # the debris: distances from the progenitor.  (Thresholds: a few times
    # the scatter between seeds; the two backends update the satellite at
    # different times, and converge on each other as step_size decreases.)
    for k in (4, 8, 12):
        rc, rg = _radii(c, k), _radii(g, k)
        assert abs(np.percentile(rg, 90) / np.percentile(rc, 90) - 1) < 0.1, k
        assert abs((rg < 2.0).mean() - (rc < 2.0).mean()) < 0.06, k


@pytest.mark.parametrize("kind, extra", [("King", dict(W0=4)), ("Plummer_withRcut", {})])
def test_rnb_other_profiles(host_cpu, host_gpu, kind, extra):
    kw = dict(scaleradius=DWARF_SCALE, num_particles=1500, prog_pot_kind=kind, seed=2,
              time_total=1.5, save_rate=5, **extra)
    c = _rnb(host_cpu, **kw)
    g = _rnb(host_gpu, **kw)
    assert np.abs(g["bound_mass"] - c["bound_mass"]).max() / DWARF_MASS < 0.08


def test_rnb_given_particles(host_cpu, host_gpu):
    xv, m = _dwarf(2000)
    kw = dict(xv_init=xv, time_total=2.0, save_rate=9)
    c = _rnb(host_cpu, **kw)
    g = _rnb(host_gpu, **kw)
    assert np.array_equal(g["part_xv"][:, 0], xv)           # the first snapshot
    assert np.abs(g["bound_mass"] - c["bound_mass"]).max() / DWARF_MASS < 0.06
    # the input is not modified, and may live on the GPU
    xv0 = xv.copy()
    g2 = _rnb(host_gpu, xv_init=cp.asarray(xv), time_total=2.0, save_rate=9)
    assert np.array_equal(xv, xv0) and np.array_equal(g2["part_xv"], g["part_xv"])


def test_rnb_snapshots_do_not_change_the_run(host_gpu):
    """Snapshots come from the dense output of the same steps: asking for
    more of them leaves the others, and the bound mass, as they were."""
    xv, _ = _dwarf(800)
    a = _rnb(host_gpu, xv_init=xv, time_total=1.0, save_rate=5)
    b = _rnb(host_gpu, xv_init=xv, time_total=1.0, save_rate=9)
    assert np.allclose(b["times"][::2], a["times"], rtol=0, atol=1e-12)
    assert np.abs(b["part_xv"][:, ::2] - a["part_xv"]).max() < 1e-9
    assert np.allclose(b["bound_mass"][::2], a["bound_mass"], rtol=1e-12)
    one = _rnb(host_gpu, xv_init=xv, time_total=1.0, save_rate=1)
    assert one["part_xv"].shape == (800, 6) and np.ndim(one["bound_mass"]) == 0
    assert np.abs(one["part_xv"] - a["part_xv"][:, -1]).max() < 1e-9
    assert one["bound_mass"] == a["bound_mass"][-1]


def test_rnb_species_on_the_gpu(host_gpu):
    from nbody_streams import Species
    xv, m = _dwarf(700)
    kw = dict(time_total=1.0, save_rate=6)
    alone = _rnb(host_gpu, None, xv_init=xv, masses=m, **kw)
    # two species of one kind
    two = _rnb(host_gpu, None, xv_init=xv, **kw, species=[
        Species.dark(N=450, mass=m[0]), Species.star(N=250, mass=m[450:])])
    assert np.array_equal(two["part_xv"], alone["part_xv"])
    assert two["species"] == {"dark": (0, 450), "star": (450, 700)}
    total = two["bound_mass_species"]["dark"] + two["bound_mass_species"]["star"]
    assert np.allclose(total, two["bound_mass"], rtol=0.02)
    # massless tracers on top of dark particles
    both = _rnb(host_gpu, None, xv_init=np.vstack([xv, xv[:200]]), **kw, species=[
        Species.dark(N=700, mass=m), Species.star(N=200, mass=0.0)])
    assert np.array_equal(both["part_xv"][:700], alone["part_xv"])
    assert np.array_equal(both["part_xv"][700:], alone["part_xv"][:200])
    assert np.allclose(both["bound_mass"], alone["bound_mass"], rtol=1e-12)
    assert np.all(both["bound_mass_species"]["star"] == 0.0)
    fs = both["bound_fraction_species"]["star"]
    assert fs[0] == 1.0 and np.all((fs >= 0) & (fs <= 1))


def test_rnb_species_match_cpu(host_cpu, host_gpu):
    """Dark matter with compact massless stars: per-species bound fractions."""
    from nbody_streams import Species
    xv, m = _dwarf(2500)
    rng = np.random.default_rng(2)
    stars = SAT_XV + rng.standard_normal((500, 6)) * np.array([0.08] * 3 + [3.0] * 3)
    kw = dict(xv_init=np.vstack([xv, stars]), time_total=2.0, save_rate=9,
              species=[Species.dark(N=2500, mass=m), Species.star(N=500, mass=0.0)])
    c = _rnb(host_cpu, None, **kw)
    g = _rnb(host_gpu, None, **kw)
    for name in ("dark", "star"):
        fc, fg = (r["bound_fraction_species"][name] for r in (c, g))
        assert np.abs(fg - fc).max() < 0.08, name
    assert g["bound_fraction_species"]["star"][-1] > g["bound_fraction_species"]["dark"][-1]


def test_rnb_with_perturber_and_float32_host(host_gpu):
    xv, _ = _dwarf(600)
    kw = dict(xv_init=xv, time_total=1.5, save_rate=4)
    plain = _rnb(host_gpu, **kw)
    hit = _rnb(host_gpu, add_perturber=dict(PERTURBER, mass=5e9, scaleRadius=1.0), **kw)
    assert np.all(np.isfinite(hit["part_xv"]))
    assert np.median(_dx(hit["part_xv"][:, -1], plain["part_xv"][:, -1])) > 0.05
    f32 = _rnb(PotentialGPU(file=str(MW_POT_FILE), precision="float32"), **kw)
    assert np.abs(f32["bound_mass"] - plain["bound_mass"]).max() / DWARF_MASS < 0.08


def test_rnb_dynamical_friction_orbit(host_cpu, host_gpu):
    """The progenitor orbit with Chandrasekhar friction: the same equations
    of motion, evaluated through PotentialGPU."""
    sigma_pot = agama.Potential(type="NFW", mass=5.5427e11, scaleRadius=15.626)
    args = (3e10, 1.0, TIME_END, sigma_pot)
    tc, oc, _ = B._CPUBackend().progenitor_orbit(SAT_XV, host_cpu, 1.0, TIME_END, False, 10,
                                                dyn_mass=3e10, pot_sigma=sigma_pot)
    tg, og, _ = B._GPUBackend().progenitor_orbit(SAT_XV, host_gpu, 1.0, TIME_END, False, 10,
                                                dyn_mass=3e10, pot_sigma=sigma_pot)
    free = B._GPUBackend().progenitor_orbit(SAT_XV, host_gpu, 1.0, TIME_END, False, 10)[1]
    from scipy.interpolate import CubicHermiteSpline
    pos = CubicHermiteSpline(tg, og[:, :3], og[:, 3:])(tc)
    assert np.abs(pos - oc[:, :3]).max() < 1e-3
    assert np.linalg.norm(og[0, :3] - free[0, :3]) > 0.1        # friction acted
    xv, _ = _dwarf(300)
    out = fast_sims.run_restricted_nbody(
        host_gpu, 3e10, SAT_XV, scaleradius=2.0, num_particles=300, prog_pot_kind="Plummer",
        dynFric=True, pot_for_dynFric_sigma=sigma_pot, time_total=1.0, time_end=TIME_END,
        save_rate=3, seed=1)
    assert np.all(np.isfinite(out["part_xv"]))


# ---------------------------------------------------------------------------
# 4. Single orbits on a CPU thread
# ---------------------------------------------------------------------------
# The GPU backend integrates the progenitor and the perturber, one orbit
# each, with the CPU build of the orbit kernel (agama_helper._orbit_host) in
# the same PotentialGPU, and falls back to a GPU thread where that build is
# not available.  Everything above ran through whichever of the two this
# machine has; here the two are compared.

from nbody_streams.agama_helper import _orbit_host as H              # noqa: E402

needs_host_lib = pytest.mark.skipif(
    not B._GPUBackend.on_cpu(),
    reason="the orbit kernel cannot be built for the CPU here (C++ compiler)")


@pytest.fixture
def cpu_launches(monkeypatch):
    """The kernels the CPU build is asked to run."""
    calls = []
    real = H.launch
    monkeypatch.setattr(H, "launch", lambda name, args: (calls.append(name), real(name, args))[1])
    return calls


@needs_host_lib
@pytest.mark.parametrize("precision, prog, med", [("float64", 1e-7, 1e-6),
                                                  ("float32", 2e-3, 2e-3)])
def test_stream_with_single_orbits_on_cpu_or_gpu(precision, prog, med, cpu_launches,
                                                 monkeypatch):
    """The same stream either way.  In this smooth host the two builds take
    the same steps, and the progenitor differs by their rounding (float32:
    by the rounding of its forces, which sets the error of an orbit)."""
    host = PotentialGPU(file=str(MW_POT_FILE), precision=precision)

    def both(**kw):
        n = len(cpu_launches)
        monkeypatch.setattr(B, "_CPU_ORBITS", True)
        on_cpu = _spray(host, prog_pot_kind="Plummer", **kw)
        new = cpu_launches[n:]
        monkeypatch.setattr(B, "_CPU_ORBITS", False)
        on_gpu = _spray(host, prog_pot_kind="Plummer", **kw)
        assert len(cpu_launches) == n + len(new)
        d = _dx(on_cpu["part_xv"], on_gpu["part_xv"])
        return new, _dx(on_cpu["prog_xv"], on_gpu["prog_xv"]).max(), np.median(d), d

    # one orbit on the CPU: the progenitor's rewind.  The particles' own
    # orbits stay on the GPU, with or without snapshots.
    new, dprog, dmed, d = both()
    assert new == ["orbit_dprkn8"]
    assert dprog < prog and dmed < med and np.percentile(d, 99) < 0.1
    new, dprog, dmed, d = both(save_rate=5)
    assert new == ["orbit_dprkn8"]
    assert dprog < prog and np.nanmedian(d) < med
    # With a perturber: its orbit (to the start, then its track) as well.
    # Its moving potential is a table in time, where a rounding difference
    # can change a step: the progenitor then differs by the integration
    # error at the default accuracy.
    new, dprog, dmed, d = both(add_perturber=PERTURBER)
    assert len(new) >= 3 and set(new) == {"orbit_dprkn8"}
    assert dprog < max(prog, 2e-4) and dmed < max(med, 1e-5) and np.percentile(d, 99) < 0.1


@needs_host_lib
def test_rnb_with_progenitor_on_cpu_or_gpu(host_gpu, cpu_launches, monkeypatch):
    be = B._GPUBackend()
    tc, oc, ec = be.progenitor_orbit(SAT_XV, host_gpu, 3.0, TIME_END, False, 10)
    # the trajectory with 'dprkn8', the number of updates from 'dop853'
    assert cpu_launches.count("orbit_dop853") == 1
    assert set(cpu_launches) == {"orbit_dprkn8", "orbit_dop853"}
    n = len(cpu_launches)
    kw = dict(scaleradius=DWARF_SCALE, num_particles=3000, prog_pot_kind="Plummer", seed=5)
    on_cpu = _rnb(host_gpu, **kw)
    assert len(cpu_launches) > n
    n = len(cpu_launches)

    monkeypatch.setattr(B, "_CPU_ORBITS", False)
    tg, og, eg = be.progenitor_orbit(SAT_XV, host_gpu, 3.0, TIME_END, False, 10)
    on_gpu = _rnb(host_gpu, **kw)
    assert len(cpu_launches) == n
    # a GPU thread integrates the orbit once, with 'dop853': the same update
    # times, and the same trajectory to the accuracy of the integration
    assert len(ec) == len(eg) and np.abs(ec - eg).max() < 1e-6
    assert np.array_equal(tc, tg) and _dx(oc, og).max() < 1e-3
    assert _dx(oc, be.dense_orbit(host_gpu, SAT_XV, -3.0, TIME_END)[1][::-1]).max() < 1e-7
    # the runs: the same satellite at the start, the same mass-loss history
    # as far as two runs of a chaotic system have one (the scatter between
    # seeds is 0.01-0.03)
    assert np.array_equal(on_cpu["times"], on_gpu["times"])
    assert np.abs(on_cpu["part_xv"][:, 0] - on_gpu["part_xv"][:, 0]).max() < 1e-3
    fc, fg = on_cpu["bound_mass"] / DWARF_MASS, on_gpu["bound_mass"] / DWARF_MASS
    assert np.abs(fc - fg).max() < 0.04


@pytest.mark.parametrize("cxx", ["no-such-compiler-xyz", "false"])
def test_single_orbits_fall_back_to_the_gpu(host_gpu, monkeypatch, tmp_path, cxx):
    """No compiler, or one that fails: a warning, once, and the GPU thread."""
    monkeypatch.setattr(B, "_CPU_ORBITS", False)
    ref = _spray(host_gpu, prog_pot_kind="Plummer", add_perturber=PERTURBER)
    ref_orbit = B._GPUBackend().progenitor_orbit(SAT_XV, host_gpu, 3.0, TIME_END, False, 10)
    monkeypatch.setattr(B, "_CPU_ORBITS", True)
    monkeypatch.setattr(H, "_LIB", None)
    monkeypatch.setenv("NBODY_STREAMS_CACHE", str(tmp_path))
    monkeypatch.setenv("CXX", cxx)
    with pytest.warns(RuntimeWarning, match="CPU build of the orbit kernel is not available"):
        out = _spray(host_gpu, prog_pot_kind="Plummer", add_perturber=PERTURBER)
    assert np.array_equal(out["part_xv"], ref["part_xv"])
    assert not B._GPUBackend.on_cpu()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = _spray(host_gpu, prog_pot_kind="Plummer", add_perturber=PERTURBER)
        orbit = B._GPUBackend().progenitor_orbit(SAT_XV, host_gpu, 3.0, TIME_END, False, 10)
    assert np.array_equal(again["part_xv"], ref["part_xv"])
    assert all(np.array_equal(a, b) for a, b in zip(orbit, ref_orbit))


def test_cpu_orbits_switch_in_the_environment():
    code = ("from nbody_streams.fast_sims import _backend as B; "
            "print(B._CPU_ORBITS, B._GPUBackend.on_cpu())")
    for value, expect in (("0", "False False"), ("1", "True")):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, NBODY_STREAMS_CPU_ORBITS=value))
        assert out.stdout.strip().startswith(expect), out.stderr
