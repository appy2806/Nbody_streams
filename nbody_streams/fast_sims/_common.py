"""Private helpers shared by fast_sims methods.

Functions here are implementation details - not part of the public API.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np
from scipy import special
from scipy.integrate import solve_ivp

try:
    import agama

    agama.setUnits(mass=1, length=1, velocity=1)
    AGAMA_AVAILABLE = True
except ImportError:
    AGAMA_AVAILABLE = False

__all__: list[str] = []  # nothing public - internal helpers only


# ---------------------------------------------------------------------------
# agama.orbit across Agama versions
# ---------------------------------------------------------------------------

# Whether agama.orbit accepts the separateTime keyword (added in June 2026).
# Assumed True until a call is rejected, then remembered.
_ORBIT_TAKES_SEPARATE_TIME = True


def _agama_orbit(**kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
    """Call ``agama.orbit`` and return ``(times, trajectories)`` on any Agama.

    Newer Agama returns the timestamps and the trajectories as two arrays when
    called with ``separateTime=True``; older Agama does not know the keyword
    and returns them packed in one object array.  This wrapper asks for the
    new format where it exists and repacks the old one where it does not, so
    callers always get Agama's ``separateTime=True`` layout.

    For trajectory-only calls: ``trajsize`` set, a numeric ``dtype``, and no
    ``targets``, ``der`` or ``lyapunov``.

    Parameters
    ----------
    **kwargs
        Passed to ``agama.orbit`` (without ``separateTime``).

    Returns
    -------
    times : np.ndarray
        Shape ``(S,)`` for a single orbit and ``(N, S)`` for N orbits with the
        same number of points; a length-N object array of 1-D arrays when the
        orbits differ in length.
    trajectories : np.ndarray
        Shape ``(S, 6)``, ``(N, S, 6)``, or a length-N object array of
        ``(S_i, 6)`` arrays, matching *times*.
    """
    global _ORBIT_TAKES_SEPARATE_TIME

    if _ORBIT_TAKES_SEPARATE_TIME:
        try:
            return agama.orbit(separateTime=True, **kwargs)
        except (TypeError, ValueError) as err:
            # Only an unknown-keyword rejection falls through; it is raised
            # while parsing the arguments, before any orbit is integrated.
            if 'separatetime' not in str(err).lower():
                raise
            _ORBIT_TAKES_SEPARATE_TIME = False

    result = agama.orbit(**kwargs)
    if isinstance(result, tuple):
        # An Agama where the two-array format is the only one.
        return result

    if result.ndim == 1:
        # Single orbit: [times, trajectory].
        return result[0], result[1]

    # N orbits: object array of shape (N, 2) holding [times_i, trajectory_i].
    times, trajs = result[:, 0], result[:, 1]
    if len({len(t) for t in times}) == 1:
        return np.stack(times), np.stack(trajs)
    return times, trajs


# ---------------------------------------------------------------------------
# Velocity dispersion for dynamical friction
# ---------------------------------------------------------------------------

def _compute_vel_disp_from_Potential(
    pot_for_dynFric_sigma,
    grid_r: np.ndarray | None = None,
) -> Callable:
    """Compute a radial velocity-dispersion profile from an Agama potential.

    Parameters
    ----------
    pot_for_dynFric_sigma : agama.Potential
        Potential model used to compute the velocity dispersion profile.
        Ideally an axisymmetric / spherically symmetric model.
    grid_r : np.ndarray, optional
        Radial grid for the dispersion spline.  Defaults to
        ``np.logspace(-1, 2, 16)`` (0.1 - 100 kpc).

    Returns
    -------
    Callable
        ``sigma(r)`` - velocity dispersion at radius *r* (km/s).
    """
    if grid_r is None:
        grid_r = np.logspace(-1, 2, 16)

    try:
        df_host = agama.DistributionFunction(
            type='quasispherical', potential=pot_for_dynFric_sigma,
        )
        grid_sig = agama.GalaxyModel(pot_for_dynFric_sigma, df_host).moments(
            np.column_stack((grid_r, grid_r * 0, grid_r * 0)),
            dens=False, vel=False, vel2=True,
        )[:, 0] ** 0.5
        logspl = agama.Spline(np.log(grid_r), np.log(grid_sig))
        return lambda r: np.exp(logspl(np.log(r)))

    except Exception:
        warnings.warn(
            "Could not compute velocity dispersion from quasispherical DF; "
            "falling back to Jeans equation.",
            RuntimeWarning,
        )
        from nbody_streams._chandrasekhar import _jeans_sigma_r
        return _jeans_sigma_r(pot_for_dynFric_sigma, t_eval=0.0, grid_r=grid_r)


# ---------------------------------------------------------------------------
# Dynamical friction
# ---------------------------------------------------------------------------

def _dynamical_friction_acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    pot_host,
    mass: float,
    sigma_r_func: Callable,
    t: float = 0,
    coulomb_mode: str = 'variable',
    fixed_ln_lambda: float = 3.0,
    core_gamma: float = 0.0,
    r_core: float = 1.0,
    backend=None,
) -> np.ndarray:
    """Compute Chandrasekhar dynamical-friction acceleration.

    Parameters
    ----------
    pos, vel : np.ndarray, shape ``(3,)``
        Position and velocity of the satellite.
    pot_host : agama.Potential
        Host potential (for local density).
    mass : float
        Satellite mass (M_sun).
    sigma_r_func : Callable
        ``sigma(r)`` returned by :func:`_compute_vel_disp_from_Potential`.
    t : float
        Evaluation time (Gyr).
    coulomb_mode : ``'fixed'`` or ``'variable'``
        How to compute the Coulomb logarithm.
    fixed_ln_lambda : float
        Used when *coulomb_mode* = ``'fixed'``.
    core_gamma : float
        Power-law index for core-stalling suppression (0 = standard cusp).
    r_core : float
        Core radius (kpc) for the suppression factor.
    backend : optional
        Backend object (``fast_sims._backend``) that evaluates *pot_host*;
        ``None`` for an ``agama.Potential``.

    Returns
    -------
    np.ndarray, shape ``(3,)``
        Dynamical-friction acceleration vector.
    """
    r = np.linalg.norm(pos)
    v = np.linalg.norm(vel)

    if r < 1e-6 or v < 1e-6:
        return np.zeros_like(vel)

    G = agama.G if backend is None else backend.G
    rho = pot_host.density(pos, t=t) if backend is None else backend.density1(pot_host, pos, t)
    sig = sigma_r_func(r)
    X = v / (np.sqrt(2) * sig)

    # Coulomb logarithm
    if coulomb_mode == 'fixed':
        ln_lambda = fixed_ln_lambda
    else:
        b_max = r
        b_min = G * mass / (v**2)
        Lambda = b_max / (b_min + 1e-9)
        ln_lambda = np.log(np.maximum(Lambda, 1.1))

    # Chandrasekhar formula
    term_bracket = special.erf(X) - 2.0 / np.sqrt(np.pi) * X * np.exp(-X**2)
    force_magnitude = (
        4 * np.pi * G**2 * mass * rho * ln_lambda * term_bracket
    ) / v**2

    # Core stalling (Read+2006, Petts+2016)
    if core_gamma > 0:
        suppression = np.minimum(1.0, (r / r_core)**core_gamma)
        force_magnitude *= suppression

    return -(vel / v) * force_magnitude


# ---------------------------------------------------------------------------
# Orbit integration with dynamical friction
# ---------------------------------------------------------------------------

def _integrate_orbit_with_dynamical_friction(
    ic: np.ndarray,
    pot_host,
    mass: float,
    time_total: float,
    time_end: float,
    pot_for_dynFric_sigma=None,
    trajsize: int = 0,
    backend=None,
    frictionless: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a satellite orbit with optional dynamical friction.

    Dynamical friction is turned off when *mass* = 0.

    Parameters
    ----------
    ic : np.ndarray, shape ``(6,)``
        Initial phase-space position ``[x, y, z, vx, vy, vz]``.
    pot_host : agama.Potential
        Host galaxy potential.
    mass : float
        Fixed satellite mass (M_sun).  Set to 0 to disable friction.
    time_total : float
        Integration duration (Gyr).
    time_end : float
        Present-day epoch (Gyr).
    pot_for_dynFric_sigma : agama.Potential, optional
        Potential for the velocity-dispersion profile.
    trajsize : int
        Number of trajectory points (0 = all adaptive steps).
    backend : optional
        Backend object (``fast_sims._backend``) that evaluates *pot_host*;
        ``None`` for an ``agama.Potential``.
    frictionless : (times, orbit), optional
        The orbit without friction, when the caller has it already; its
        times are the ones the result is sampled at.

    Returns
    -------
    times : np.ndarray
        Time array.
    orbit : np.ndarray, shape ``(len(times), 6)``
        Trajectory.
    """
    if frictionless is not None:
        time_sat, orbit_sat = frictionless
    else:
        time_sat, orbit_sat = _agama_orbit(
            ic=ic, potential=pot_host,
            time=-time_total, timestart=time_end, trajsize=trajsize,
        )

    if mass == 0:
        return time_sat, orbit_sat

    sigma_r_func = _compute_vel_disp_from_Potential(pot_for_dynFric_sigma)

    def equations_of_motion(t: float, xv: np.ndarray) -> np.ndarray:
        pos, vel = xv[:3], xv[3:6]
        force = (pot_host.force(pos, t=t) if backend is None
                 else backend.force1(pot_host, pos, t))
        acc = force + _dynamical_friction_acceleration(
            pos, vel, pot_host, mass, sigma_r_func, t=t, backend=backend,
        )
        return np.hstack((vel, acc))

    sol = solve_ivp(
        equations_of_motion,
        [time_end, time_end - time_total], ic,
        method='DOP853', dense_output=True,
        rtol=1e-8, atol=1e-10,
    )

    return time_sat, sol.sol(time_sat).T


# ---------------------------------------------------------------------------
# Progenitor potential builders
# ---------------------------------------------------------------------------

def _get_prog_GalaxyModel(
    initmass: float,
    scaleradius: float,
    prog_pot_kind: str,
    return_DistribFunc: bool = True,
    **kwargs: Any,
) -> tuple | Any:
    """Create a satellite potential (and optionally its DF).

    Parameters
    ----------
    initmass : float
        Initial satellite mass (M_sun).
    scaleradius : float
        Scale radius (kpc).
    prog_pot_kind : ``'King'``, ``'Plummer'``, or ``'Plummer_withRcut'``
        Profile type.
    return_DistribFunc : bool
        If *True*, return ``(pot, df)``; otherwise just ``pot``.
    **kwargs
        Extra parameters (e.g. ``W0``, ``trunc`` for King).

    Returns
    -------
    pot_sat : agama.Potential
    df_sat : agama.DistributionFunction  *(only when return_DistribFunc=True)*
    """
    kind = prog_pot_kind.lower()

    if kind == 'plummer':
        pot_sat = agama.Potential(
            type='Plummer', mass=initmass, scaleRadius=scaleradius,
        )
    elif kind == 'plummer_withrcut':
        pot_sat = agama.Potential(
            type='Spheroid', mass=initmass, scaleRadius=scaleradius,
            outerCutoffRadius=4 * scaleradius,
            gamma=0, beta=5, alpha=2, cutoffStrength=3,
        )
    elif kind == 'king':
        W0 = kwargs.get('W0', 3)
        trunc = kwargs.get('trunc', 1)
        pot_sat = agama.Potential(
            type='King', mass=initmass,
            scaleRadius=scaleradius, W0=W0, trunc=trunc,
        )
    else:
        raise ValueError(f"Unsupported progenitor potential kind: {prog_pot_kind}")

    if return_DistribFunc:
        return pot_sat, agama.DistributionFunction(
            type='quasispherical', potential=pot_sat,
        )
    return pot_sat


def _find_prog_pot_Nparticles(
    xv: np.ndarray,
    prog: np.ndarray,
    masses: np.ndarray | None = None,
    **potential_kwargs,
) -> tuple[Any, np.ndarray]:
    """Build a progenitor potential from an N-particle snapshot.

    Parameters
    ----------
    xv : np.ndarray, shape ``(N, 6)``
        Phase-space coordinates.
    prog : np.ndarray, shape ``(6,)``
        COM phase-space of the progenitor.
    masses : np.ndarray, shape ``(N,)``, optional
        Particle masses (uniform if *None*).
    **potential_kwargs
        Forwarded to ``agama.Potential``.

    Returns
    -------
    pot_sat : agama.Potential
        Monopole potential built from the particles.
    prog : np.ndarray, shape ``(6,)``
        Progenitor phase-space (unchanged).
    """
    xv = np.asarray(xv)
    if xv.ndim != 2 or xv.shape[1] != 6:
        raise ValueError(f"xv must have shape (N, 6), got {xv.shape}")

    N = len(xv)
    if masses is None:
        masses = np.ones(N) / N
    else:
        masses = np.asarray(masses)
        if len(masses) != N:
            raise ValueError(
                f"masses length ({len(masses)}) != particle count ({N})"
            )

    xv_rel = xv - prog

    pot_params = {
        'type': 'multipole',
        'particles': (xv_rel[:, :3], masses),
        'symmetry': 's',
    }
    pot_params.update(potential_kwargs)

    pot_sat = agama.Potential(**pot_params)
    return pot_sat, prog


# ---------------------------------------------------------------------------
# Perturber potential builder (shared by spray & restricted)
# ---------------------------------------------------------------------------

def _validate_perturber(add_perturber: dict) -> tuple[np.ndarray, float]:
    """Check the ``add_perturber`` dict; returns ``(w_subhalo_impact, time_impact)``."""
    required_keys = ['w_subhalo_impact', 'time_impact']
    for key in required_keys:
        if key not in add_perturber:
            raise KeyError(f"add_perturber must contain '{key}' key.")

    w_subhalo_impact = np.asarray(add_perturber['w_subhalo_impact'])
    if w_subhalo_impact.ndim != 1 or w_subhalo_impact.shape[0] != 6:
        raise ValueError(
            f"w_subhalo_impact must be shape (6,), got {w_subhalo_impact.shape}"
        )
    if not np.all(np.isfinite(w_subhalo_impact)):
        raise ValueError("w_subhalo_impact must contain only finite values.")

    time_impact = add_perturber['time_impact']
    if not isinstance(time_impact, (int, float)) or not np.isfinite(time_impact):
        raise TypeError("time_impact must be a finite scalar (Gyr).")
    return w_subhalo_impact, time_impact


def _perturber_scale_table(
    add_perturber: dict,
    time_total: float,
    time_end: float,
    t_window: float | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """``[t, mass scale, radius scale]`` table that switches the perturber's
    mass on and off; see :func:`_create_perturber_potential` for *t_window*."""
    time_impact = add_perturber['time_impact']
    t_start = time_end - time_total  # simulation start time

    eps = 1e-5  # sharp step without cubic spline ringing

    if t_window is None:
        # Default: mass on throughout the full integration
        scale_table = np.array([
            [t_start,  1.0, 1.0],
            [time_end, 1.0, 1.0],
        ])
        if verbose:
            print(
                f"Perturber mass={add_perturber['mass']:.2e} M_sun "
                f"ON for full integration (impact at t={time_impact:.3f})."
            )
    else:
        # Window mode: mass on within [t_impact - t_window/2, t_impact + t_window/2],
        # clipped to the simulation bounds [t_start, time_end].
        # If the window edge falls outside the simulation range the corresponding
        # transition is dropped and the mass stays on/off through that boundary.
        t_on  = time_impact - t_window / 2.0
        t_off = time_impact + t_window / 2.0
        # An edge within 2*eps of a boundary is treated as on it: the
        # transition knots would otherwise fall outside [t_start, time_end]
        # and Agama rejects a non-monotonic scale table.
        on_at_start = t_on - 2 * eps <= t_start
        on_at_end   = t_off + 2 * eps >= time_end

        rows = []
        if on_at_start:
            # Turn-on is at or before sim start — mass on from the beginning
            rows.append([t_start, 1.0, 1.0])
        else:
            rows += [
                [t_start,      0.0, 1.0],
                [t_on - 2*eps, 0.0, 1.0],
                [t_on - eps,   0.0, 1.0],  # repeated knot -> no spline ringing
                [t_on,         1.0, 1.0],
                [t_on + eps,   1.0, 1.0],
            ]

        if on_at_end:
            # Turn-off is at or beyond sim end — mass stays on until the end
            rows.append([time_end, 1.0, 1.0])
        else:
            rows += [
                [t_off - eps,   1.0, 1.0],
                [t_off,         0.0, 1.0],
                [t_off + eps,   0.0, 1.0],  # repeated knot -> no spline ringing
                [t_off + 2*eps, 0.0, 1.0],
                [time_end,      0.0, 1.0],
            ]

        scale_table = np.array(rows)

        if verbose:
            on_str  = f"t_start ({t_start:.3f})" if on_at_start else f"{t_on:.3f}"
            off_str = f"t_end ({time_end:.3f})"  if on_at_end   else f"{t_off:.3f}"
            print(
                f"Perturber mass={add_perturber['mass']:.2e} M_sun "
                f"ON in window [{on_str}, {off_str}] "
                f"(impact at t={time_impact:.3f})."
            )
    return scale_table


def _create_perturber_potential(
    add_perturber: dict,
    pot_host,
    time_total: float,
    time_end: float,
    t_window: float | None = None,
    trunc_nfw: bool = True,
    verbose: bool = False,
) -> Any:
    """Build a moving NFW perturber potential on a self-consistent orbit.

    The perturber is always rewound from its impact phase-space to the
    simulation start, then integrated forward to present day — so the full
    trajectory is available regardless of *t_window*.

    By default the subhalo mass is on for the **entire** integration.  If
    *t_window* is supplied, the mass is instead active only within a window of
    full width *t_window* centred on ``time_impact``, i.e. the mass is on
    from ``time_impact - t_window/2`` to ``time_impact + t_window/2`` and zero
    outside that interval.

    Parameters
    ----------
    add_perturber : dict
        Must contain ``'mass'``, ``'scaleRadius'``, ``'w_subhalo_impact'``,
        and ``'time_impact'``.
    pot_host : agama.Potential
        Host potential for the perturber orbit.
    time_total, time_end : float
        Simulation time span and end epoch (kpc/(km/s) ~Gyr).
    t_window : float, optional
        Full duration of the mass-on window (same units as *time_impact*).
        The mass turns on at ``time_impact - t_window/2`` and off at
        ``time_impact + t_window/2``.  Both edges are clipped to the
        simulation bounds ``[time_end - time_total, time_end]``:
        if the turn-on edge falls before the simulation start the mass is
        on from the very beginning; if the turn-off edge falls at or beyond
        ``time_end`` the mass stays on for the remainder of the simulation
        (no turn-off transition is added).  If *None* (default) the mass is
        on for the entire integration.
    trunc_nfw : bool
        Whether to use Agama style truncated at 10 rs NFW profile.
    verbose : bool
        Print status messages.

    Returns
    -------
    pot_perturber_moving : agama.Potential
        Time-dependent NFW potential centred on the perturber trajectory.
    """
    w_subhalo_impact, time_impact = _validate_perturber(add_perturber)

    t_start = time_end - time_total  # simulation start time

    # Always integrate the full orbit: rewind from impact to sim start, then forward.
    w_subhalo_init = _agama_orbit(
        potential=pot_host,
        ic=w_subhalo_impact,
        time=t_start - time_impact,   # negative -> rewind
        timestart=time_impact,
        trajsize=1,
    )[1][0]
    traj_perturber = np.column_stack(_agama_orbit(
        potential=pot_host,
        ic=w_subhalo_init,
        time=time_total,
        timestart=t_start,
        trajsize=0,
    ))

    scale_table = _perturber_scale_table(
        add_perturber, time_total, time_end, t_window=t_window, verbose=verbose,
    )

    nfw_params = dict(
        mass=add_perturber['mass'],
        scaleRadius=add_perturber['scaleRadius'],
        center=traj_perturber,
        scale=scale_table,
    )

    if trunc_nfw:
        return agama.Potential(type='spheroid',
            outerCutOffRadius=15*add_perturber['scaleRadius'],
            gamma=1, beta=3, cutoffStrength=4,
            **nfw_params)

    return agama.Potential(type='nfw', **nfw_params)
