"""Tests for nbody_streams.fast_sims — particle spray & restricted N-body.

Uses the MWPotential22 from data/potentials/ with:
    prog_mass      = 20_000  Msun
    prog_scaleradius = 0.01  kpc
    sat_posvel     = [-10.93, -3.36, -22.2, 70.4, 188.58, 95.84]  (AAU coords)
    time_total     = 3.0  Gyr
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    import agama

    agama.setUnits(mass=1, length=1, velocity=1)
    AGAMA_AVAILABLE = True
except ImportError:
    AGAMA_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not AGAMA_AVAILABLE, reason="Agama not installed",
)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / "nbody_streams" / "data" / "potentials"
MW_POT_FILE = DATA_DIR / "MWPotential22.ini"

PROG_MASS = 20_000          # Msun
PROG_SCALE = 0.01           # kpc
SAT_XV = np.array([-10.93, -3.36, -22.2, 70.4, 188.58, 95.84])
TIME_TOTAL = 3.0            # Gyr
TIME_END = 13.78            # Gyr  (particle spray default)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pot_host():
    return agama.Potential(str(MW_POT_FILE))


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Particle spray                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TestCreateParticleSprayStream:

    def test_basic_run(self, pot_host):
        """Smoke test: spray stream runs and returns expected keys."""
        from nbody_streams.fast_sims import create_particle_spray_stream

        result = create_particle_spray_stream(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            scaleradius=PROG_SCALE,
            num_particles=200,
            time_total=TIME_TOTAL,
            time_end=TIME_END,
            save_rate=1,
            prog_pot_kind='Plummer',
        )
        assert isinstance(result, dict)
        assert 'times' in result
        assert 'prog_xv' in result
        assert 'part_xv' in result
        assert result['part_xv'].ndim >= 2

    def test_multi_snapshot(self, pot_host):
        """save_rate > 1 should give interpolated snapshots."""
        from nbody_streams.fast_sims import create_particle_spray_stream

        result = create_particle_spray_stream(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            scaleradius=PROG_SCALE,
            num_particles=100,
            time_total=TIME_TOTAL,
            time_end=TIME_END,
            save_rate=5,
            prog_pot_kind='Plummer',
        )
        assert result['prog_xv'].shape == (5, 6)
        assert len(result['times']) == 5

    def test_fardal_method(self, pot_host):
        """Check Fardal+2015 IC method runs."""
        from nbody_streams.fast_sims import (
            create_ic_particle_spray_fardal2015,
            create_particle_spray_stream,
        )

        result = create_particle_spray_stream(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            scaleradius=PROG_SCALE,
            num_particles=100,
            time_total=TIME_TOTAL,
            time_end=TIME_END,
            save_rate=1,
            prog_pot_kind='Plummer',
            create_ic_method=create_ic_particle_spray_fardal2015,
        )
        assert result['part_xv'].shape[-1] == 6

    def test_custom_time_stripping(self, pot_host):
        """Custom stripping times must match N = num_particles//2 + 1."""
        from nbody_streams.fast_sims import create_particle_spray_stream

        num_particles = 100
        N = num_particles // 2 + 1
        # Half-open [t_lo, t_hi): a particle released exactly at time_end would
        # integrate for zero time and NaN through the spline (see d3943ae).
        t_strip = np.linspace(TIME_END - TIME_TOTAL, TIME_END, N, endpoint=False)

        result = create_particle_spray_stream(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            scaleradius=PROG_SCALE,
            num_particles=num_particles,
            time_total=TIME_TOTAL,
            time_end=TIME_END,
            time_stripping=t_strip,
            save_rate=1,
            prog_pot_kind='Plummer',
        )
        assert result['part_xv'].shape[0] == 2 * N - 2

    def test_bad_time_stripping_length_raises(self, pot_host):
        """Wrong-length time_stripping should raise ValueError."""
        from nbody_streams.fast_sims import create_particle_spray_stream

        with pytest.raises(ValueError, match="time_stripping"):
            create_particle_spray_stream(
                pot_host=pot_host,
                initmass=PROG_MASS,
                sat_cen_present=SAT_XV,
                scaleradius=PROG_SCALE,
                num_particles=100,
                time_total=TIME_TOTAL,
                time_end=TIME_END,
                time_stripping=np.linspace(0, 1, 10),  # wrong length
                prog_pot_kind='Plummer',
            )

    def test_bad_initmass_raises(self, pot_host):
        from nbody_streams.fast_sims import create_particle_spray_stream

        with pytest.raises(ValueError, match="initmass"):
            create_particle_spray_stream(
                pot_host=pot_host,
                initmass=-1,
                sat_cen_present=SAT_XV,
                scaleradius=PROG_SCALE,
            )


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Restricted N-body                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TestRunRestrictedNbody:

    def test_basic_run(self, pot_host):
        """Smoke test: restricted N-body returns expected keys."""
        from nbody_streams.fast_sims import run_restricted_nbody

        result = run_restricted_nbody(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            scaleradius=PROG_SCALE,
            num_particles=200,
            time_total=TIME_TOTAL,
            time_end=TIME_END,
            step_size=50,
            save_rate=5,
            trajsize_each_step=5,
            prog_pot_kind='Plummer',
        )
        assert isinstance(result, dict)
        assert 'times' in result
        assert 'prog_xv' in result
        assert 'part_xv' in result
        assert 'bound_mass' in result

    def test_xv_init_mode(self, pot_host):
        """When xv_init is provided, no rewinding should occur."""
        from nbody_streams.fast_sims import run_restricted_nbody

        rng = np.random.default_rng(42)
        xv_init = SAT_XV + rng.standard_normal((50, 6)) * np.array([0.01]*3 + [1.0]*3)

        result = run_restricted_nbody(
            pot_host=pot_host,
            initmass=PROG_MASS,
            sat_cen_present=SAT_XV,
            xv_init=xv_init,
            time_total=0.5,
            time_end=TIME_END,
            step_size=50,
            save_rate=3,
            trajsize_each_step=5,
        )
        assert isinstance(result, dict)
        assert 'part_xv' in result

    def test_bad_initmass_raises(self, pot_host):
        from nbody_streams.fast_sims import run_restricted_nbody

        with pytest.raises(ValueError, match="initmass"):
            run_restricted_nbody(
                pot_host=pot_host,
                initmass=-1,
                sat_cen_present=SAT_XV,
                scaleradius=PROG_SCALE,
            )

    def test_bad_xv_init_shape_raises(self, pot_host):
        from nbody_streams.fast_sims import run_restricted_nbody

        with pytest.raises(ValueError, match="shape"):
            run_restricted_nbody(
                pot_host=pot_host,
                initmass=PROG_MASS,
                sat_cen_present=SAT_XV,
                xv_init=np.ones((10, 3)),  # wrong shape
            )


    def test_single_snapshot_bound_mass(self, pot_host):
        """save_rate=1: the final particles and the final bound mass."""
        from nbody_streams.fast_sims import run_restricted_nbody

        result = run_restricted_nbody(
            pot_host, PROG_MASS, SAT_XV, scaleradius=PROG_SCALE, num_particles=150,
            time_total=0.5, time_end=TIME_END, step_size=20, save_rate=1,
            prog_pot_kind='Plummer', seed=3,
        )
        assert result['part_xv'].shape == (150, 6)
        assert np.ndim(result['bound_mass']) == 0
        assert 0.0 <= result['bound_mass'] <= PROG_MASS

    def test_seed_makes_the_sampling_reproducible(self, pot_host):
        from nbody_streams.fast_sims import run_restricted_nbody

        kw = dict(scaleradius=PROG_SCALE, num_particles=120, time_total=0.3,
                  time_end=TIME_END, step_size=20, save_rate=3, prog_pot_kind='Plummer')
        a = run_restricted_nbody(pot_host, PROG_MASS, SAT_XV, seed=7, **kw)
        b = run_restricted_nbody(pot_host, PROG_MASS, SAT_XV, seed=7, **kw)
        c = run_restricted_nbody(pot_host, PROG_MASS, SAT_XV, seed=8, **kw)
        assert np.array_equal(a['part_xv'], b['part_xv'])
        assert not np.array_equal(a['part_xv'], c['part_xv'])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Restricted N-body: per-particle masses and species                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
DWARF_MASS = 1e8            # Msun
DWARF_SCALE = 0.5           # kpc


def _dwarf(n, seed=1):
    """Plummer satellite of n particles around SAT_XV (equal masses)."""
    pot = agama.Potential(type='Plummer', mass=DWARF_MASS, scaleRadius=DWARF_SCALE)
    df = agama.DistributionFunction(type='quasispherical', potential=pot)
    agama.setRandomSeed(seed)
    xv, m = agama.GalaxyModel(pot, df).sample(n)
    return xv + SAT_XV, m


class TestRestrictedNbodySpecies:
    KW = dict(time_total=1.0, time_end=TIME_END, step_size=10, save_rate=6,
              trajsize_each_step=6)

    def _run(self, pot_host, xv, initmass=None, **kw):
        from nbody_streams.fast_sims import run_restricted_nbody
        return run_restricted_nbody(pot_host, initmass, SAT_XV, xv_init=xv,
                                    **{**self.KW, **kw})

    def test_masses_equal_to_the_default_change_nothing(self, pot_host):
        xv, _ = _dwarf(600)
        ref = self._run(pot_host, xv, initmass=DWARF_MASS)
        # the same numbers: orbits inside the satellite are chaotic, so a
        # difference in the last digit of a mass would show
        out = self._run(pot_host, xv, masses=np.full(600, DWARF_MASS / 600))
        assert np.array_equal(out['part_xv'], ref['part_xv'])
        assert np.allclose(out['bound_mass'], ref['bound_mass'], rtol=1e-12)
        assert 'species' not in out and 'bound_mass_species' not in out

    def test_two_species_of_one_kind(self, pot_host):
        """Splitting the particles into two species changes nothing but the
        bookkeeping, and the species add up to the total."""
        from nbody_streams import Species
        xv, m = _dwarf(600)
        ref = self._run(pot_host, xv, masses=m)
        out = self._run(pot_host, xv, species=[
            Species.dark(N=400, mass=m[0]), Species.star(N=200, mass=m[400:])])
        assert np.array_equal(out['part_xv'], ref['part_xv'])
        assert np.array_equal(out['bound_mass'], ref['bound_mass'])
        assert out['species'] == {'dark': (0, 400), 'star': (400, 600)}
        total = out['bound_mass_species']['dark'] + out['bound_mass_species']['star']
        # each history is interpolated and capped on its own
        assert np.allclose(total, out['bound_mass'], rtol=0.02)
        for name in ('dark', 'star'):
            frac = out['bound_fraction_species'][name]
            assert frac.shape == (6,) and frac[0] == 1.0
            assert np.all((frac >= 0) & (frac <= 1))
            assert out['bound_mass_species'][name].shape == (6,)

    def test_tracers_follow_and_do_not_pull(self, pot_host):
        """Massless stars inside a dark-matter satellite: the dark matter
        evolves as if they were not there, and a tracer that starts on top
        of a dark particle stays on top of it."""
        from nbody_streams import Species
        xv, m = _dwarf(500)
        alone = self._run(pot_host, xv, masses=m)
        stars = xv[:150].copy()                         # copies of dark particles
        both = self._run(pot_host, np.vstack([xv, stars]), species=[
            Species.dark(N=500, mass=m), Species.star(N=150, mass=0.0)])
        assert np.array_equal(both['part_xv'][:500], alone['part_xv'])
        assert np.array_equal(both['part_xv'][500:], alone['part_xv'][:150])
        assert np.allclose(both['bound_mass'], alone['bound_mass'], rtol=1e-12)
        assert np.all(both['bound_mass_species']['star'] == 0.0)
        assert np.allclose(both['bound_mass_species']['dark'], both['bound_mass'], rtol=1e-12)
        fs = both['bound_fraction_species']['star']
        assert fs[0] == 1.0 and np.all((fs >= 0) & (fs <= 1)) and fs[-1] < 1.0
        # masses= with zeros is the same run without the bookkeeping
        same = self._run(pot_host, np.vstack([xv, stars]),
                         masses=np.concatenate([m, np.zeros(150)]))
        assert np.array_equal(same['part_xv'], both['part_xv'])

    def test_compact_stars_stay_bound_longer(self, pot_host):
        """Stars deep in the dark-matter potential are stripped later."""
        from nbody_streams import Species
        xv, m = _dwarf(1500)
        rng = np.random.default_rng(2)
        stars = SAT_XV + rng.standard_normal((300, 6)) * np.array([0.08] * 3 + [3.0] * 3)
        out = self._run(pot_host, np.vstack([xv, stars]), time_total=2.0, save_rate=9,
                        species=[Species.dark(N=1500, mass=m), Species.star(N=300, mass=0.0)])
        fd = out['bound_fraction_species']['dark']
        fs = out['bound_fraction_species']['star']
        assert fd[-1] < 0.9 and fs[-1] > fd[-1]

    def test_bad_masses_and_species(self, pot_host):
        from nbody_streams import Species
        xv, m = _dwarf(60)
        with pytest.raises(ValueError, match="not both"):
            self._run(pot_host, xv, masses=m, species=[Species.dark(N=60, mass=1.0)])
        with pytest.raises(ValueError, match="shape"):
            self._run(pot_host, xv, masses=m[:50])
        with pytest.raises(ValueError, match="non-negative"):
            self._run(pot_host, xv, masses=-m)
        with pytest.raises(ValueError, match="At least one particle"):
            self._run(pot_host, xv, masses=np.zeros(60))
        with pytest.raises(ValueError, match="hold 50 particles"):
            self._run(pot_host, xv, species=[Species.dark(N=50, mass=1.0)])
        with pytest.raises(ValueError, match="unique"):
            self._run(pot_host, xv, species=[Species.dark(N=30, mass=1.0),
                                             Species.dark(N=30, mass=1.0)])
        with pytest.raises(TypeError, match="Species"):
            self._run(pot_host, xv, species=['dark'])
        with pytest.raises(ValueError, match="does not match"):
            self._run(pot_host, xv, initmass=2 * DWARF_MASS, masses=m)
        with pytest.raises(ValueError, match="initmass is required"):
            self._run(pot_host, xv)
        from nbody_streams.fast_sims import run_restricted_nbody
        with pytest.raises(ValueError, match="describe the particles of xv_init"):
            run_restricted_nbody(pot_host, DWARF_MASS, SAT_XV, scaleradius=DWARF_SCALE,
                                 masses=m)
        with pytest.raises(ValueError, match="initmass is required"):
            run_restricted_nbody(pot_host, None, SAT_XV, scaleradius=DWARF_SCALE)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  IC generators (unit-level)                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TestICGenerators:

    @pytest.fixture()
    def orbit_and_tidal(self, pot_host):
        """Short orbit + Jacobi quantities for IC tests."""
        from nbody_streams.fast_sims.spray import _get_jacobi_rad_vel_mtx

        N = 20
        time_sat, orbit_sat = agama.orbit(
            ic=SAT_XV, potential=pot_host,
            time=-1.0, timestart=TIME_END, trajsize=N,
        )
        time_sat = time_sat[::-1]
        orbit_sat = orbit_sat[::-1]

        rj, vj, R = _get_jacobi_rad_vel_mtx(
            pot_host, orbit_sat, PROG_MASS, t=time_sat,
        )
        return orbit_sat, rj, vj, R

    def test_chen2025_shape(self, orbit_and_tidal):
        from nbody_streams.fast_sims import create_ic_particle_spray_chen2025

        orbit_sat, rj, vj, R = orbit_and_tidal
        ic = create_ic_particle_spray_chen2025(orbit_sat, PROG_MASS, rj, R)
        assert ic.shape == (2 * len(orbit_sat), 6)
        assert np.all(np.isfinite(ic))

    def test_fardal2015_shape(self, orbit_and_tidal):
        from nbody_streams.fast_sims import create_ic_particle_spray_fardal2015

        orbit_sat, rj, vj, R = orbit_and_tidal
        ic = create_ic_particle_spray_fardal2015(orbit_sat, rj, vj, R)
        assert ic.shape == (2 * len(orbit_sat), 6)
        assert np.all(np.isfinite(ic))


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  agama.orbit across Agama versions                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TestAgamaOrbitCompat:
    """`_agama_orbit` returns the same layout with and without `separateTime`."""

    IC = np.array([
        [8.0, 0.0, 0.0, 0.0, 200.0, 0.0],
        [12.0, 0.0, 3.0, 0.0, 150.0, 20.0],
        [20.0, 1.0, 0.0, 10.0, 100.0, 0.0],
    ])

    @pytest.fixture()
    def legacy_agama(self, monkeypatch):
        """Make `agama.orbit` behave like an Agama without `separateTime`."""
        from nbody_streams.fast_sims import _common

        real_orbit = agama.orbit

        def orbit(**kwargs):
            if "separateTime" in kwargs:
                raise TypeError(
                    "this function got an unexpected keyword argument 'separateTime'"
                )
            try:    # newer Agama: ask for the old packed format
                return real_orbit(separateTime=False, **kwargs)
            except TypeError:   # older Agama: that is its only format
                return real_orbit(**kwargs)

        monkeypatch.setattr(_common.agama, "orbit", orbit)
        monkeypatch.setattr(_common, "_ORBIT_TAKES_SEPARATE_TIME", True)
        return _common

    def test_single_orbit(self, pot_host, legacy_agama):
        t, x = legacy_agama._agama_orbit(
            potential=pot_host, ic=self.IC[0], time=1.0, trajsize=5,
        )
        assert t.shape == (5,) and x.shape == (5, 6)
        assert legacy_agama._ORBIT_TAKES_SEPARATE_TIME is False

    def test_equal_length_orbits_are_stacked(self, pot_host, legacy_agama):
        t, x = legacy_agama._agama_orbit(
            potential=pot_host, ic=self.IC, time=1.0, trajsize=5, verbose=False,
        )
        assert t.shape == (3, 5) and t.dtype == np.float64
        assert x.shape == (3, 5, 6) and x.dtype != object

    def test_unequal_length_orbits_stay_ragged(self, pot_host, legacy_agama):
        t, x = legacy_agama._agama_orbit(
            potential=pot_host, ic=self.IC, time=np.array([1.0, 0.5, 2.0]),
            trajsize=0, verbose=False,
        )
        assert t.shape == (3,) and x.shape == (3,)
        assert all(x[i].shape == (len(t[i]), 6) for i in range(3))

    def test_other_errors_propagate(self, pot_host, legacy_agama):
        with pytest.raises(Exception) as err:
            legacy_agama._agama_orbit(potential=pot_host, ic=self.IC[0], bogus=1)
        assert "separatetime" not in str(err.value).lower()

    def test_streams_match_native_format(self, pot_host, monkeypatch):
        """Spray and restricted N-body give the same answer on either path."""
        from nbody_streams.fast_sims import (
            _common, create_particle_spray_stream, run_restricted_nbody,
        )

        def run():
            spray = create_particle_spray_stream(
                pot_host=pot_host, initmass=PROG_MASS, sat_cen_present=SAT_XV,
                scaleradius=PROG_SCALE, num_particles=200, time_total=1.0,
                time_end=TIME_END, seed=7, verbose=False,
            )
            agama.setRandomSeed(7)   # the progenitor is sampled by Agama
            restricted = run_restricted_nbody(
                pot_host=pot_host, initmass=PROG_MASS, sat_cen_present=SAT_XV,
                scaleradius=PROG_SCALE, num_particles=200, time_total=0.5,
                time_end=TIME_END, verbose=False,
            )
            return spray["part_xv"], restricted["part_xv"]

        native = run()

        real_orbit = agama.orbit

        def orbit(**kwargs):
            if "separateTime" in kwargs:
                raise TypeError("unexpected keyword argument 'separateTime'")
            try:
                return real_orbit(separateTime=False, **kwargs)
            except TypeError:
                return real_orbit(**kwargs)

        monkeypatch.setattr(_common.agama, "orbit", orbit)
        monkeypatch.setattr(_common, "_ORBIT_TAKES_SEPARATE_TIME", True)
        legacy = run()

        assert _common._ORBIT_TAKES_SEPARATE_TIME is False
        for a, b in zip(native, legacy):
            np.testing.assert_array_equal(a, b)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  Perturber mass window at the simulation boundaries                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝
class TestPerturberWindowBoundaries:
    """A window edge just inside a boundary must not break the scale table."""

    T_WINDOW = 0.2
    PERTURBER = dict(
        mass=1e8, scaleRadius=1.0,
        w_subhalo_impact=np.array([15.0, 0.0, 0.0, 0.0, 180.0, 20.0]),
    )

    @staticmethod
    def _impact_time(boundary, half, sign):
        """Impact time whose window edge lands just inside *boundary*."""
        t = boundary + sign * half
        while not (sign * ((t - sign * half) - boundary) > 0):
            t = np.nextafter(t, sign * np.inf)
        edge = t - sign * half
        assert 0 < sign * (edge - boundary) < 1e-12
        return float(t)

    @pytest.mark.parametrize("edge", ["turn_on", "turn_off"])
    def test_edge_just_inside_boundary(self, pot_host, edge):
        from nbody_streams.fast_sims._common import _create_perturber_potential

        t_start = TIME_END - TIME_TOTAL
        half = self.T_WINDOW / 2
        if edge == "turn_on":   # t_on a hair after t_start
            time_impact, t_check = self._impact_time(t_start, half, +1), t_start
        else:                   # t_off a hair before time_end
            time_impact, t_check = self._impact_time(TIME_END, half, -1), TIME_END

        pot = _create_perturber_potential(
            dict(self.PERTURBER, time_impact=time_impact), pot_host,
            time_total=TIME_TOTAL, time_end=TIME_END, t_window=self.T_WINDOW,
        )
        # The edge is treated as on the boundary: mass is on there.
        assert pot.potential([0.0, 0.0, 0.0], t=t_check) < 0
