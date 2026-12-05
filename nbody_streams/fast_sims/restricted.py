"""Restricted N-body stream generation.

Evolves test particles in the combined potential of the host galaxy and
an evolving progenitor satellite.  The satellite potential is updated at
regular intervals using a monopole expansion of the remaining bound
particles.

By default the progenitor orbit is **rewound** from its present-day
phase-space before sampling particles; when *xv_init* is provided the
code integrates forward directly (no rewinding).
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy.interpolate import interp1d

try:
    import agama

    agama.setUnits(mass=1, length=1, velocity=1)
    AGAMA_AVAILABLE = True
except ImportError:
    AGAMA_AVAILABLE = False

from ._backend import _select_backend
from ._common import _get_prog_GalaxyModel

__all__: list[str] = ['run_restricted_nbody']


def run_restricted_nbody(
    pot_host,
    initmass: float | None,
    sat_cen_present: np.ndarray | tuple,
    scaleradius: float | None = None,
    num_particles: int = int(1e4),
    prog_pot_kind: str = 'King',
    xv_init: np.ndarray | None = None,
    dynFric: bool = False,
    pot_for_dynFric_sigma=None,
    time_total: float = 3.0,
    time_end: float = 0.0,
    step_size: int = 10,
    save_rate: int = 300,
    trajsize_each_step: int = 10,
    add_perturber: dict[str, Any] | None = None,
    verbose: bool = False,
    accuracy_integ: float = 1e-7,
    masses: np.ndarray | None = None,
    species=None,
    backend: str = 'auto',
    **kwargs: Any,
) -> dict[str, np.ndarray]:
    r"""Run a restricted (collisionless) N-body simulation.

    Test particles representing the satellite move in the combined
    potential of the host galaxy and the (evolving) satellite.  The
    satellite potential is rebuilt from the particles (a spherical, l = 0
    Multipole around the progenitor centre) every ``step_size`` integration
    steps of the progenitor orbit.

    The satellite may consist of several species (*species*), for example
    dark matter and stars: the potential is rebuilt from all particles that
    have mass, and particles of zero mass are tracers that only follow it.

    By default the progenitor orbit is **rewound** from
    ``sat_cen_present`` by ``time_total``; particles are sampled from
    the chosen profile and integrated forward.  When *xv_init* is
    provided the given particles are integrated forward directly
    from ``time_end - time_total`` to ``time_end`` (no rewinding).

    Parameters
    ----------
    pot_host : agama.Potential or PotentialGPU
        Host gravitational potential.  Its kind selects where the run is
        computed (see *backend*): an ``agama.Potential`` runs on the CPU, a
        :func:`~nbody_streams.agama_helper.PotentialGPU` on the GPU.
    initmass : float or None
        Initial satellite mass (M_sun, must be > 0).  May be ``None`` when
        *masses* or *species* is given: the total mass of the particles is
        then used.  If given as well it must agree with that total to 0.1%.
    sat_cen_present : array_like, shape ``(6,)``
        Present-day satellite ``[x, y, z, vx, vy, vz]`` (kpc, km/s).
        When *xv_init* is provided this is taken as the progenitor COM.
    scaleradius : float, optional
        Satellite scale radius (kpc).  Ignored when *xv_init* is given.
    num_particles : int
        Number of test particles.
    prog_pot_kind : ``'King'``, ``'Plummer'``, or ``'Plummer_withRcut'``
        Progenitor potential profile (ignored when *xv_init* is given).
    xv_init : np.ndarray, shape ``(N, 6)``, optional
        Pre-existing particle phase-space.  When provided the code
        integrates forward directly - no rewinding or sampling.  The
        particles have equal masses ``initmass / N`` unless *masses* or
        *species* says otherwise.
    dynFric : bool
        Enable dynamical friction on the progenitor orbit.
    pot_for_dynFric_sigma : agama.Potential, optional
        Potential for velocity-dispersion computation (DF friction).
    time_total : float
        Look-back time / integration duration (Gyr, >= 0).
    time_end : float
        Present-day epoch (Gyr).
    step_size : int
        Number of ODE steps of the progenitor orbit grouped per
        potential-update iteration.  On the GPU the same number of updates
        is spread evenly over the progenitor's orbital phase.
    save_rate : int
        Number of output snapshots (1 = final only).
    trajsize_each_step : int
        Trajectory points saved per potential-update iteration, from which
        the snapshots are interpolated (CPU).  Not used on the GPU, where
        the snapshots are taken from the integrator's own dense output.

    add_perturber : dict, optional
        Subhalo perturber properties.  Required keys:

        - ``'mass'`` : float — subhalo mass (M_sun).
        - ``'scaleRadius'`` : float — NFW scale radius (kpc).
        - ``'w_subhalo_impact'`` : array_like, shape ``(6,)`` — subhalo
          phase-space ``[x, y, z, vx, vy, vz]`` at impact.
        - ``'time_impact'`` : float — epoch of closest approach
          (kpc/(km/s) ~Gyr, same time axis as *time_end*).

        Optional keys:

        - ``'time_window'`` : float — full duration of the mass-on window
          (kpc/(km/s) ~Gyr), centred on ``time_impact``.  The subhalo mass
          is active in ``[time_impact - time_window/2, time_impact + time_window/2]``,
          clipped to the simulation bounds.  If the turn-off edge reaches or
          exceeds ``time_end`` the mass stays on for the rest of the
          simulation (no turn-off transition).  If absent (default) the mass
          is on for the **entire** integration.
        - ``'trunc_nfw'`` : bool — use a truncated NFW profile (default
          *True*).
    
    verbose : bool
        Print progress messages.
    accuracy_integ : float
        Orbit integrator accuracy.
    masses : np.ndarray, shape ``(N,)``, optional
        Mass of each particle of *xv_init* (M_sun, >= 0).  Particles of zero
        mass are tracers: they move in the satellite potential but do not
        contribute to it.
    species : list of :class:`~nbody_streams.species.Species`, optional
        The species the particles of *xv_init* belong to, in the order of
        its rows (first ``species[0].N`` rows, then ``species[1].N``, ...),
        as for :func:`~nbody_streams.run_simulation`.  Each gives the masses
        of its particles (a number or one per particle; 0 for tracers); the
        softening is not used.  The bound mass and bound fraction are then
        also reported per species.  Give *masses* or *species*, not both.
    backend : ``'auto'``, ``'cpu'`` or ``'gpu'``
        ``'auto'`` (default) follows *pot_host*: Agama on the CPU for an
        ``agama.Potential``, the GPU for a ``PotentialGPU``.  ``'cpu'`` and
        ``'gpu'`` insist on one and raise a ``TypeError`` when the host is of
        the other kind.  On the GPU the particles stay on the device for the
        whole run: they are integrated by :func:`nbody_streams.orbit`, the
        satellite is refitted by
        :func:`~nbody_streams.agama_helper.fit_multipole_gpu`, and the bound
        mass is summed there.
    **kwargs
        Extra arguments for the progenitor potential (e.g. ``W0``, ``trunc``).
        ``seed`` (int) is consumed here: it seeds Agama's random-number
        generator before the particles are sampled, for a reproducible run.

    Returns
    -------
    dict
        Dictionary containing simulation results with keys:
        - 'times': array of saved snapshot times (Gyr).
        - 'prog_xv': array of progenitor phase-space at saved times (shape ``(len(times), 6)``).
        - 'part_xv': array of particle phase-space at saved times (shape ``(N, len(times), 6)``).
        - 'bound_mass': array of bound mass at saved times (M_sun).

        With *species*, in addition:

        - 'species': ``{name: (start, stop)}``, the rows of 'part_xv' that
          belong to each species.
        - 'bound_mass_species': ``{name: array}``, bound mass of each species
          at saved times (M_sun; zero for tracers).
        - 'bound_fraction_species': ``{name: array}``, fraction of the
          particles of each species that are bound, at saved times.

    Notes
    -----
    A particle is bound when its energy in the frame of the progenitor,
    ``Phi_sat(x) + v^2 / 2``, is negative; the bound mass at the start is
    taken to be the whole satellite.

    The two backends follow the same algorithm and, for the same initial
    particles, agree statistically (bound-mass history, stream shape), not
    particle by particle: the times at which the satellite potential is
    updated are not the same, and orbits inside the satellite are chaotic.
    """
    # --- Input validation ---
    sat_cen_present = np.asarray(sat_cen_present, dtype=float)
    if sat_cen_present.shape != (6,):
        raise ValueError(
            f"sat_cen_present must have shape (6,), got {sat_cen_present.shape}"
        )
    if initmass is not None and initmass <= 0:
        raise ValueError("initmass must be positive.")
    if time_total < 0:
        raise ValueError("time_total must be non-negative.")
    if step_size < 1:
        raise ValueError("step_size must be >= 1.")
    if save_rate < 1:
        raise ValueError("save_rate must be >= 1.")
    if trajsize_each_step < 1:
        raise ValueError("trajsize_each_step must be >= 1.")
    if accuracy_integ <= 0:
        raise ValueError("accuracy_integ must be positive.")

    seed = kwargs.pop('seed', None)

    if add_perturber is None:
        add_perturber = {'mass': 0, 'scaleRadius': 0.05}

    xv = np.array(_to_host(xv_init), dtype=float) if xv_init is not None else None

    if xv is None:
        if initmass is None:
            raise ValueError("initmass is required when the particles are sampled.")
        if masses is not None or species is not None:
            raise ValueError(
                "masses and species describe the particles of xv_init; the "
                "sampled satellite has one species of equal-mass particles."
            )
        if scaleradius is None or scaleradius <= 0:
            raise ValueError("scaleradius must be a positive number.")
        if num_particles <= 0:
            raise ValueError("num_particles must be positive.")
        species_ranges = None
    else:
        if xv.ndim != 2 or xv.shape[1] != 6:
            raise ValueError(f"xv_init must have shape (N, 6), got {xv.shape}")
        if scaleradius is not None:
            warnings.warn(
                "scaleradius ignored when xv_init provided", UserWarning,
            )
        masses, species_ranges, initmass = _particle_masses(
            len(xv), initmass, None if masses is None else _to_host(masses), species,
        )

    be = _select_backend(pot_host, backend)
    xp = be.xp

    # --- Perturber (optional) ---
    # Build the perturber potential first so it can be included when rewinding
    # the progenitor orbit — the subhalo's gravity is self-consistently present
    # during orbit rewinding and particle stripping.
    if add_perturber['mass'] > 0:
        pot_perturber_moving = be.perturber(
            add_perturber, pot_host, time_total, time_end, verbose=verbose,
        )
        pot_host_eff = be.composite(pot_host, pot_perturber_moving)
    else:
        pot_host_eff = pot_host

    # --- Orbit integration / particle sampling ---
    if xv is None:
        if not AGAMA_AVAILABLE:
            raise ImportError(
                "Agama is required to sample the satellite's particles. "
                "Install with: pip install agama, or pass xv_init."
            )
        # Rewind progenitor with or without dynamical friction
        time_sat, orbit_sat, edges = be.progenitor_orbit(
            sat_cen_present, pot_host_eff, time_total, time_end,
            forward=False, step_size=step_size,
            dyn_mass=initmass if dynFric else 0, pot_sigma=pot_for_dynFric_sigma,
        )
        if verbose:
            fric = "" if dynFric else "out"
            print(
                f"Orbit integrated backward for {time_total} Gyr "
                f"with{fric} dynamical friction."
            )

        # Sample particles from the progenitor profile
        pot_sat_cpu, df_sat = _get_prog_GalaxyModel(
            initmass, scaleradius, prog_pot_kind, **kwargs,
        )
        if seed is not None:
            agama.setRandomSeed(int(seed))
        xv, masses = agama.GalaxyModel(pot_sat_cpu, df_sat).sample(num_particles)
        xv += orbit_sat[0]
        pot_sat = (pot_sat_cpu if be.name == "cpu"
                   else be.progenitor(initmass, scaleradius, prog_pot_kind, **kwargs))
        xv, masses = xp.asarray(xv), xp.asarray(masses)
    else:
        xv, masses = xp.asarray(xv), xp.asarray(masses)
        massive = masses > 0
        all_massive = bool(massive.all())
        xv_rel = xv - xp.asarray(sat_cen_present)
        pot_sat = be.fit_satellite(
            xv_rel[:, 0:3] if all_massive else xv_rel[massive, 0:3],
            masses if all_massive else masses[massive],
        )
        time_sat, orbit_sat, edges = be.progenitor_orbit(
            sat_cen_present, pot_host_eff, time_total, time_end,
            forward=True, step_size=step_size,
        )

    massive = masses > 0
    all_massive = bool(massive.all())
    n_part = int(xv.shape[0])
    center_table = np.column_stack([time_sat, orbit_sat])
    orbit_sat_interp = interp1d(
        time_sat, orbit_sat, kind='cubic', axis=0, fill_value='extrapolate',
    ) if len(time_sat) > 3 else None

    save_times = (
        np.linspace(time_end - time_total, time_end, save_rate)
        if save_rate > 1 else time_end
    )
    save_arr = np.atleast_1d(np.asarray(save_times, dtype=float))

    # --- Main integration loop ---
    # One entry per update time (edges): everything is bound at the start.
    bound_mass = [float(initmass)]
    spec_mass = {name: [float(masses[a:b].sum())] for name, (a, b) in (species_ranges or {}).items()}
    spec_frac = {name: [1.0] for name in (species_ranges or {})}
    n_chunks = len(edges) - 1

    if verbose:
        print(f"No. of timesteps to update progenitor potential: {n_chunks}.")

    phase_space_list = []
    time_list = []
    on_gpu = be.name == "gpu"
    if on_gpu:
        # filled chunk by chunk from the integrator's dense output
        part_xv = np.full((n_part, save_arr.size, 6), np.nan)

    try:
        # Plain tqdm (not tqdm.auto): the auto backend picks a notebook widget
        # that often renders nothing on JupyterHub-over-browser sessions.
        from tqdm import trange
        loop_iter = trange(n_chunks, desc="Simulating Restricted N-body", disable=not verbose)
    except ImportError:
        loop_iter = range(n_chunks)

    bound_frac = 1.0
    t_done = float(edges[0])
    for i in loop_iter:
        time_begin = float(edges[i])
        time_end_step = float(edges[i + 1])
        if not time_end_step > time_begin:
            bound_mass.append(bound_mass[-1])
            for name in spec_mass:
                spec_mass[name].append(spec_mass[name][-1])
                spec_frac[name].append(spec_frac[name][-1])
            continue

        # Build time-dependent total potential
        pot_sat_moving = be.moving(pot_sat, center_table)
        pot_total = be.composite(pot_host_eff, pot_sat_moving)

        # Save times that fall in this chunk (its end included; the first
        # chunk also takes its start)
        in_chunk = (save_arr <= time_end_step) & (
            (save_arr >= time_begin) if i == 0 else (save_arr > time_begin))

        # Integrate particles
        xv, traj_times, traj = be.integrate_chunk(
            pot_total, xv, time_begin, time_end_step, save_arr[in_chunk],
            trajsize_each_step, accuracy_integ, verbose=verbose,
        )
        if on_gpu:
            if traj_times.size:
                part_xv[:, in_chunk] = be.to_host(traj)
        else:
            phase_space_list.append(traj)       # (N, S, 6)
            time_list.append(traj_times)
        t_done = time_end_step

        # Rebuild satellite potential
        prog_now = orbit_sat[-1] if i == n_chunks - 1 else (
            orbit_sat_interp(time_end_step) if on_gpu
            else orbit_sat[min((i + 1) * step_size, len(orbit_sat) - 1)])
        xv_rel = xv - xp.asarray(prog_now)
        try:
            pot_sat = be.fit_satellite(
                xv_rel[:, 0:3] if all_massive else xv_rel[massive, 0:3],
                masses if all_massive else masses[massive],
            )
        except Exception:
            if verbose:
                print(f"Satellite potential failed at {time_end_step:.2f} Gyr.")
            return {
                'times': time_sat, 'prog_xv': orbit_sat,
                'part_xv': be.to_host(xv), 'bound_mass': np.hstack(bound_mass),
            }

        # Boundness check
        bound = (
            be.potential(pot_sat, xv_rel[:, 0:3])
            + 0.5 * (xv_rel[:, 3:6]**2).sum(axis=1)
        ) < 0
        bound_frac = float(bound.sum()) / n_part
        bound_mass.append(float(masses[bound].sum()))
        for name, (a, b) in (species_ranges or {}).items():
            spec_mass[name].append(float(masses[a:b][bound[a:b]].sum()))
            spec_frac[name].append(float(bound[a:b].sum()) / (b - a))

        if verbose:
            print(
                f"\rBound Frac: {bound_frac:.4f} at "
                f"T: {time_end_step:.2f} Gyr.",
                end='\r', flush=True,
            )

    if verbose:
        print(
            f"\rBound Frac: {bound_frac:.4f} at "
            f"T: {t_done:.2f} Gyr."
        )

    # --- Post-processing: bound mass at the save times ---
    edges = np.asarray(edges, dtype=float)
    result_bound = _history_at(edges, np.asarray(bound_mass), save_times, verbose)

    # --- Particles and progenitor at the save times ---
    if on_gpu:
        part_out = part_xv if save_rate > 1 else part_xv[:, 0]
    else:
        phase_space = np.hstack(phase_space_list)
        time_traj = np.hstack(time_list)
        _, unique_inds = np.unique(time_traj, return_index=True)
        phase_space_interp = interp1d(
            time_traj[unique_inds], phase_space[:, unique_inds],
            kind='cubic', axis=1, fill_value='extrapolate',
        )
        part_out = phase_space_interp(save_times)
    if orbit_sat_interp is None:
        orbit_sat_interp = interp1d(
            time_sat, orbit_sat, kind='cubic', axis=0, fill_value='extrapolate',
        )

    result = {
        'times': save_times,
        'prog_xv': orbit_sat_interp(save_times),
        'part_xv': part_out,
        'bound_mass': result_bound,
    }
    if species_ranges:
        result['species'] = dict(species_ranges)
        result['bound_mass_species'] = {
            name: _history_at(edges, np.asarray(v), save_times, verbose)
            for name, v in spec_mass.items()}
        result['bound_fraction_species'] = {
            name: _history_at(edges, np.asarray(v), save_times, verbose)
            for name, v in spec_frac.items()}
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_host(a):
    """NumPy view of *a*; a CuPy array is downloaded."""
    return a.get() if hasattr(a, "get") and hasattr(a, "device") else a


def _particle_masses(n: int, initmass, masses, species):
    """Per-particle masses of *n* given particles.

    Returns ``(masses, species_ranges, initmass)``: ``species_ranges`` is
    ``{name: (start, stop)}`` when *species* was given, else ``None``.
    """
    ranges = None
    if masses is not None and species is not None:
        raise ValueError("Give masses or species, not both.")
    if species is not None:
        from ..species import Species
        if isinstance(species, Species):
            species = [species]
        species = list(species)
        if not species or not all(isinstance(sp, Species) for sp in species):
            raise TypeError("species must be a list of nbody_streams.Species objects.")
        names = [sp.name for sp in species]
        if len(set(names)) != len(names):
            raise ValueError(f"Species names must be unique, got {names}.")
        if sum(sp.N for sp in species) != n:
            raise ValueError(
                f"The species hold {sum(sp.N for sp in species)} particles in all, "
                f"xv_init has {n}.")
        masses = np.concatenate([
            np.broadcast_to(np.asarray(sp.mass, dtype=float), (sp.N,)) for sp in species])
        stops = np.cumsum([sp.N for sp in species])
        ranges = {sp.name: (int(b - sp.N), int(b)) for sp, b in zip(species, stops)}
    elif masses is not None:
        masses = np.asarray(masses, dtype=float)
        if masses.shape != (n,):
            raise ValueError(f"masses must have shape ({n},), got {masses.shape}.")
    else:
        if initmass is None:
            raise ValueError("initmass is required when neither masses nor species is given.")
        return np.full(n, initmass / n), None, initmass

    if not np.all(np.isfinite(masses)) or np.any(masses < 0):
        raise ValueError("Particle masses must be finite and non-negative.")
    total = float(masses.sum())
    if total <= 0:
        raise ValueError("At least one particle must have mass: the satellite "
                         "potential is built from the massive particles.")
    if initmass is not None and not math.isclose(total, initmass, rel_tol=1e-3):
        raise ValueError(
            f"initmass ({initmass:.6g}) does not match the total mass of the particles "
            f"({total:.6g}). Pass initmass=None to use the latter.")
    return masses, ranges, total


def _history_at(edges: np.ndarray, values: np.ndarray, save_times, verbose: bool = False):
    """A quantity known at the update times *edges*, at the save times.

    Cubic interpolation, not allowed to exceed its value at the first save
    time (the bound mass does not grow).  With a single save time (the end
    of the run) the last value is returned.  If the interpolation cannot be
    built (fewer than four update times) the raw history is returned as
    ``(edges, values)``.
    """
    if np.ndim(save_times) == 0:
        return values[-1]
    try:
        _, unique_inds = np.unique(edges, return_index=True)
        interp = interp1d(
            edges[unique_inds], values[unique_inds],
            kind='cubic', fill_value='extrapolate',
        )
        at = interp(save_times)
        return np.minimum(at, at[0])
    except Exception as e:
        if verbose:
            print(f"Bound-mass interpolation failed: {e}. Returning raw.")
        return (edges, values)
