"""Where the fast stream generators do their potential and orbit work.

The drivers in :mod:`spray` and :mod:`restricted` are written once, against
the few operations collected here, and run on either backend:

* :class:`_CPUBackend`: ``agama.Potential`` and ``agama.orbit`` (the original
  code path; results unchanged).
* :class:`_GPUBackend`: :func:`~nbody_streams.agama_helper.PotentialGPU` and
  :func:`nbody_streams.orbit`.  Nothing but the progenitor profile tables
  (King, cut-off Spheroid) goes through Agama.  The single orbits of a
  stream (its progenitor, a perturber) are integrated in the same
  ``PotentialGPU`` on one CPU thread, by the host build of the orbit kernel
  (``agama_helper._orbit_host``): on a GPU thread such an orbit takes
  seconds in an expensive host.

The backend follows from the host potential: an ``agama.Potential`` host runs
on the CPU and a ``PotentialGPU`` host on the GPU.

Private: not part of the public API.
"""
from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np

from .._constants import G_DEFAULT
from ._common import (
    AGAMA_AVAILABLE,
    _agama_orbit,
    _create_perturber_potential,
    _get_prog_GalaxyModel,
    _integrate_orbit_with_dynamical_friction,
    _perturber_scale_table,
    _validate_perturber,
)

# Agama's G for (Msun, kpc, km/s); the GPU backend must not need Agama for it.
_G_KPC_KMS_MSUN = G_DEFAULT

# The GPU backend integrates single orbits on the CPU when the host build of
# the orbit kernel is available.  False (or NBODY_STREAMS_CPU_ORBITS=0 in the
# environment) keeps them on the GPU.
_CPU_ORBITS = os.environ.get("NBODY_STREAMS_CPU_ORBITS", "1") != "0"


def _is_gpu_potential(pot) -> bool:
    try:
        from ..agama_helper._potential import _GPUPotBase
    except ImportError:
        return False
    return isinstance(pot, _GPUPotBase)


def _select_backend(pot_host, backend: str = "auto"):
    """Backend object for *pot_host*.

    ``backend='auto'`` picks the GPU for a ``PotentialGPU`` host and the CPU
    for anything else.  ``'cpu'`` / ``'gpu'`` insist, and raise when the host
    is of the other kind (a host potential is not converted between the two:
    a time-dependent ``agama.Potential`` has no GPU equivalent that could be
    built from the object alone).
    """
    key = str(backend).lower()
    if key not in ("auto", "cpu", "gpu"):
        raise ValueError(f"backend must be 'auto', 'cpu' or 'gpu', got {backend!r}.")
    on_gpu = _is_gpu_potential(pot_host)
    if key == "gpu" and not on_gpu:
        raise TypeError(
            "backend='gpu' needs a PotentialGPU host (nbody_streams.agama_helper."
            f"PotentialGPU), got {type(pot_host).__name__}. Build the host with "
            "PotentialGPU(...) from the same parameters or coefficient files.")
    if key == "cpu" and on_gpu:
        raise TypeError(
            "backend='cpu' needs an agama.Potential host, got a PotentialGPU object.")
    if on_gpu:
        return _GPUBackend()
    if not AGAMA_AVAILABLE:
        raise ImportError(
            "Agama is required for the CPU backend of fast_sims. "
            "Install with: pip install agama")
    return _CPUBackend()


# ---------------------------------------------------------------------------
# CPU: Agama
# ---------------------------------------------------------------------------

class _CPUBackend:
    name = "cpu"
    xp = np                         # array module the particles live in

    @staticmethod
    def to_host(a):
        return np.asarray(a)

    @property
    def G(self) -> float:
        import agama
        return agama.G

    def composite(self, *pots):
        import agama
        return agama.Potential(*pots)

    def moving(self, pot, center, scale=None):
        import agama
        kw: dict = dict(potential=pot, center=center)
        if scale is not None:
            kw['scale'] = scale
        return agama.Potential(**kw)

    def progenitor(self, initmass, scaleradius, kind, **kwargs):
        return _get_prog_GalaxyModel(initmass, scaleradius, kind,
                                     return_DistribFunc=False, **kwargs)

    def perturber(self, add_perturber, pot_host, time_total, time_end, verbose=False):
        return _create_perturber_potential(
            add_perturber, pot_host, time_total, time_end,
            t_window=add_perturber.get('time_window', None),
            trunc_nfw=add_perturber.get('trunc_nfw', True),
            verbose=verbose,
        )

    def orbit(self, **kwargs: Any):
        """``(times, trajectories)`` as ``agama.orbit(separateTime=True)``."""
        return _agama_orbit(**kwargs)

    def orbit_sampled(self, potential, ic, timestart, time, save_times,
                      accuracy, verbose=False):
        """Orbits sampled at the common absolute times *save_times*:
        ``(N, S, 6)``, NaN outside each orbit's own time span."""
        import agama
        result = agama.orbit(
            potential=potential, ic=ic, timestart=timestart, time=time,
            dtype=object,           # Agama's trajectory interpolators
            accuracy=accuracy, verbose=verbose,
        )
        return np.stack([orb(save_times) for orb in result], axis=0)

    def force_deriv(self, pot, pos, t):
        """Force derivatives in Agama's ``der`` order
        ``[dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]``."""
        return pot.eval(pos, der=True, t=t)

    # -- single points (dynamical friction) ----------------------------------
    def force1(self, pot, pos, t):
        return pot.force(pos, t=t)

    def density1(self, pot, pos, t):
        return pot.density(pos, t=t)

    # -- restricted N-body ---------------------------------------------------
    def progenitor_orbit(self, ic, pot, time_total, time_end, forward, step_size,
                         dyn_mass=0.0, pot_sigma=None):
        """Progenitor trajectory in forward-time order and the times at which
        the satellite potential is updated: ``(times, orbit, edges)``.

        The trajectory is sampled at the integrator's own steps and the
        potential is updated every *step_size* of them.
        """
        if forward:
            times, orbit = _agama_orbit(
                ic=ic, potential=pot, time=time_total,
                timestart=time_end - time_total, trajsize=0,
            )
        else:
            times, orbit = _integrate_orbit_with_dynamical_friction(
                ic, pot, dyn_mass, time_total, time_end, pot_sigma,
            )
            times, orbit = times[::-1], orbit[::-1]
        edges = np.asarray(times[::step_size])
        if edges[-1] != times[-1]:
            edges = np.append(edges, times[-1])
        return times, orbit, edges

    def fit_satellite(self, pos, masses):
        """Spherical (l = 0) Multipole of the particles around the origin."""
        import agama
        return agama.Potential(type='multipole', particles=(pos, masses), symmetry='s')

    def potential(self, pot, pos):
        return pot.potential(pos)

    def integrate_chunk(self, pot, xv, t_begin, t_end, sample_times, trajsize,
                        accuracy, verbose=False):
        """Advance all particles from *t_begin* to *t_end*.

        Returns ``(xv_end, times, traj)``: the trajectory on *trajsize*
        regular times of the chunk (the driver interpolates it to the save
        times afterwards; *sample_times* is not used on this backend).
        """
        times, traj = _agama_orbit(
            ic=xv, potential=pot, trajsize=trajsize, verbose=verbose,
            time=t_end - t_begin, timestart=t_begin, accuracy=accuracy,
        )
        return traj[:, -1], times[0], traj


# ---------------------------------------------------------------------------
# GPU: PotentialGPU + nbody_streams.orbit
# ---------------------------------------------------------------------------

class _GPUBackend:
    name = "gpu"
    G = _G_KPC_KMS_MSUN

    @property
    def xp(self):
        from ..agama_helper._cupy import cp
        return cp

    @staticmethod
    def to_host(a):
        from ..agama_helper._cupy import cp
        return cp.asnumpy(a)

    # Finite-difference step of force_deriv(), as a fraction of the distance
    # from the origin.  The 4th-order formula leaves a truncation error of
    # ~(h/L)^4 (L: the scale on which the force varies; a disc 0.2 kpc thick
    # at r = 20 kpc has L/r = 1e-2) and a rounding error of ~eps * r / h for
    # a force of relative error eps: 1e-16 in double, ~1e-7 for
    # precision='float32' components, hence their longer step.  Both errors
    # are then ~1e-8 of the tensor in double and ~1e-4 in single precision.
    _FD_REL = {"float64": 1e-4, "float32": 1e-3}
    # Samples of a perturber trajectory per radian of its fastest motion: the
    # cubic Hermite interpolation of the centre is then good to ~1e-8 of the
    # orbit's radius.
    _TRAJ_RAD = 0.05
    _TRAJ_MIN, _TRAJ_MAX = 2001, 400001

    def __init__(self) -> None:
        from ..agama_helper._cupy import require_cupy
        require_cupy("the GPU backend of fast_sims")
        self._tables: dict = {}

    # -- kernel tables, built once per potential ---------------------------
    def tables(self, pot, host=False):
        from ..agama_helper._orbit import _Tables
        hit = self._tables.get((id(pot), host))
        if hit is None:                             # pot: keeps id() valid
            hit = self._tables[id(pot), host] = (pot, _Tables(pot, host=host))
        return hit[1]

    # -- where an orbit call runs --------------------------------------------
    @staticmethod
    def on_cpu() -> bool:
        """Whether single orbits run on the CPU."""
        if not _CPU_ORBITS:
            return False
        from ..agama_helper import _orbit_host
        return _orbit_host.library() is not None

    def _orbit(self, pot, ic, time, timestart, trajsize=1, accuracy=1e-8, **kwargs):
        """``_orbit_impl`` in *pot*: one orbit (*ic* of shape (6,)) on a CPU
        thread when that is available, anything else on the GPU."""
        from ..agama_helper._orbit import _orbit_impl
        host = np.ndim(ic) == 1 and self.on_cpu()
        return _orbit_impl(pot, ic, time, timestart, trajsize, accuracy,
                           _tables=self.tables(pot, host), _host=host, **kwargs)

    # -- potentials ---------------------------------------------------------
    def composite(self, *pots):
        from ..agama_helper._potential import CompositePotentialGPU
        flat: list = []
        for p in pots:
            # one flat list: the integration kernel limits how deep Composite
            # nodes may nest
            flat.extend(p._components if isinstance(p, CompositePotentialGPU) else [p])
        return CompositePotentialGPU(flat)

    def moving(self, pot, center, scale=None):
        from ..agama_helper import PotentialGPU
        return PotentialGPU(pot, center=np.asarray(center, dtype=np.float64),
                            scale=None if scale is None else np.asarray(scale, dtype=np.float64))

    def progenitor(self, initmass, scaleradius, kind, **kwargs):
        from ..agama_helper import PotentialGPU
        from ..agama_helper._potential import MultipolePotentialGPU
        if kind.lower() == 'plummer':
            return PotentialGPU(type='Plummer', mass=initmass, scaleRadius=scaleradius)
        if not AGAMA_AVAILABLE:
            raise ImportError(
                f"The {kind!r} progenitor profile is tabulated by Agama, which is not "
                "installed. prog_pot_kind='Plummer' needs no Agama on the GPU backend.")
        # King and the cut-off Plummer are spherical models that Agama itself
        # represents as an l = 0 Multipole: take over that table
        pot = _get_prog_GalaxyModel(initmass, scaleradius, kind,
                                    return_DistribFunc=False, **kwargs)
        return MultipolePotentialGPU.from_agama(pot)

    def perturber(self, add_perturber, pot_host, time_total, time_end, verbose=False):
        from ..agama_helper import PotentialGPU
        w_impact, time_impact = _validate_perturber(add_perturber)
        t_start = time_end - time_total
        # rewind from the impact to the start, then forwards over the whole run
        w_init = self.orbit(potential=pot_host, ic=w_impact,
                            time=t_start - time_impact, timestart=time_impact,
                            trajsize=1)[1][0]
        times, traj, _ = self.dense_orbit(pot_host, w_init, time_total, t_start)
        scale_table = _perturber_scale_table(
            add_perturber, time_total, time_end,
            t_window=add_perturber.get('time_window', None), verbose=verbose)
        params = dict(mass=add_perturber['mass'],
                      scaleRadius=add_perturber['scaleRadius'],
                      center=np.column_stack([times, traj]), scale=scale_table)
        if add_perturber.get('trunc_nfw', True):
            return PotentialGPU(type='Spheroid',
                                outerCutoffRadius=15 * add_perturber['scaleRadius'],
                                gamma=1, beta=3, cutoffStrength=4, **params)
        return PotentialGPU(type='NFW', **params)

    # -- orbits -------------------------------------------------------------
    def orbit(self, potential, ic, time, timestart=0.0, trajsize=1, accuracy=1e-8,
              verbose=False, output_times=None, **kwargs: Any):
        if kwargs:
            raise TypeError(f"Unsupported orbit arguments on the GPU backend: {sorted(kwargs)}")
        times, traj, _ = self._orbit(potential, ic, time, timestart, trajsize, accuracy,
                                     output_times=output_times)
        return times, traj

    def dense_orbit(self, pot, ic, time, timestart, method="dprkn8", accuracy=1e-8):
        """One orbit sampled finely enough for a centre table: at least
        ``1 / _TRAJ_RAD`` points per radian of its fastest motion.  Returns
        ``(times, trajectory, nsteps)`` in the order of integration."""
        npts = self._TRAJ_MIN
        while True:
            times, traj, info = self._orbit(pot, ic, time, timestart, npts, accuracy,
                                            method=method)
            rate = np.linalg.norm(traj[:, 3:6], axis=1) / np.maximum(
                np.linalg.norm(traj[:, :3], axis=1), 1e-300)
            need = int(np.ceil(abs(time) * float(rate.max()) / self._TRAJ_RAD)) + 1
            if need <= npts or npts >= self._TRAJ_MAX:
                return times, traj, int(info["nsteps"][0])
            npts = min(max(need, 2 * npts), self._TRAJ_MAX)

    def orbit_sampled(self, potential, ic, timestart, time, save_times,
                      accuracy, verbose=False):
        return self.orbit(potential=potential, ic=ic, time=time, timestart=timestart,
                          accuracy=accuracy, output_times=save_times)[1]

    # -- single points (dynamical friction) ----------------------------------
    def force1(self, pot, pos, t):
        cp = self.xp
        xyz = cp.asarray(np.asarray(pos, dtype=np.float64).reshape(1, 3))
        return cp.asnumpy(pot.force(xyz, t=float(t)))[0]

    def density1(self, pot, pos, t):
        cp = self.xp
        xyz = cp.asarray(np.asarray(pos, dtype=np.float64).reshape(1, 3))
        return float(cp.asnumpy(pot.density(xyz, t=float(t))).ravel()[0])

    # -- restricted N-body ---------------------------------------------------
    def progenitor_orbit(self, ic, pot, time_total, time_end, forward, step_size,
                         dyn_mass=0.0, pot_sigma=None):
        """Progenitor trajectory in forward-time order and the times at which
        the satellite potential is updated: ``(times, orbit, edges)``.

        The trajectory is a dense table (see :meth:`dense_orbit`), integrated
        with 'dprkn8' like every other orbit of this backend.  The number of
        updates follows the CPU rule, one per *step_size* steps of the
        'dop853' integrator at Agama's default accuracy: the same orbit is
        integrated a second time with 'dop853' for its step count alone.
        ('dprkn8' takes a different number of steps; counting those would
        change the number of updates at a given *step_size*, and with it the
        mass-loss history.)  Where the orbit has to run on a GPU thread
        (:meth:`on_cpu` is false) it is integrated once, with 'dop853', for
        both.  The updates are spaced evenly in
        the progenitor's orbital phase (``int |v| / r dt``), which is where
        an adaptive integrator puts its steps: closer together near
        pericentre.  In an ``Evolving`` host the steps also end on the
        snapshot times, so there are more of them, and more updates, than
        Agama's integrator would give.
        """
        t0, T = (time_end - time_total, time_total) if forward else (time_end, -time_total)
        if self.on_cpu():
            times, orbit, _ = self.dense_orbit(pot, ic, T, t0)
            with warnings.catch_warnings():
                # only the step count is used, not the accuracy of this orbit
                warnings.simplefilter("ignore", RuntimeWarning)
                nsteps = int(self._orbit(pot, ic, T, t0, method="dop853")[2]["nsteps"][0])
        else:
            times, orbit, nsteps = self.dense_orbit(pot, ic, T, t0, method="dop853")
        if not forward:
            if dyn_mass != 0:
                _, orbit = _integrate_orbit_with_dynamical_friction(
                    ic, pot, dyn_mass, time_total, time_end, pot_sigma,
                    backend=self, frictionless=(times, orbit),
                )
            times, orbit = times[::-1], orbit[::-1]
        rate = np.linalg.norm(orbit[:, 3:6], axis=1) / np.maximum(
            np.linalg.norm(orbit[:, :3], axis=1), 1e-300)
        phase = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(times))])
        n_chunks = max(1, int(np.ceil(nsteps / step_size)))
        edges = np.interp(np.linspace(0.0, phase[-1], n_chunks + 1), phase, times)
        edges[0], edges[-1] = times[0], times[-1]
        return times, orbit, edges

    def fit_satellite(self, pos, masses):
        """Spherical (l = 0) Multipole of the particles around the origin."""
        from ..agama_helper import fit_multipole_gpu
        from ..agama_helper._potential import MultipolePotentialGPU
        return MultipolePotentialGPU(fit_multipole_gpu(pos, masses, lmax=0, symmetry='s'))

    def potential(self, pot, pos):
        return pot.potential(pos)

    def integrate_chunk(self, pot, xv, t_begin, t_end, sample_times, trajsize,
                        accuracy, verbose=False):
        """Advance all particles from *t_begin* to *t_end*.

        Returns ``(xv_end, times, samples)``: the particles at the
        *sample_times* inside the chunk, taken from the integrator's dense
        output (*trajsize* is not used on this backend).  Everything stays
        on the GPU.
        """
        from ..agama_helper._orbit import _orbit_impl
        cp = self.xp
        ts = np.asarray(sample_times, dtype=np.float64)
        # the last output time is the end of the chunk: the state to go on from
        out_t = ts if ts.size and ts[-1] >= t_end else np.append(ts, t_end)
        _, traj, _ = _orbit_impl(pot, xv, t_end - t_begin, t_begin, 1, accuracy,
                                 output_times=out_t)
        return cp.ascontiguousarray(traj[:, -1]), ts, traj[:, :ts.size]

    # -- force derivatives --------------------------------------------------
    def force(self, pot, pos, t):
        """Force at points *pos* (N, 3) and times *t* (scalar or (N,)), as the
        integration kernel evaluates it; a CuPy array."""
        from ..agama_helper._cupy import cp
        from ..agama_helper._orbit import _THREADS, _get_module
        tab = self.tables(pot)
        xyz = cp.ascontiguousarray(cp.asarray(pos, dtype=cp.float64).reshape(-1, 3))
        n = xyz.shape[0]
        tt = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(t, dtype=cp.float64), (n,)))
        phi = cp.empty(n, dtype=cp.float64)
        force = cp.empty((n, 3), dtype=cp.float64)
        if n:
            _get_module().get_function("orbit_probe")(
                ((n + _THREADS - 1) // _THREADS,), (_THREADS,),
                (xyz, tt) + tab.args() + (np.int32(0), phi, force, np.int32(n)))
        return force

    def force_deriv(self, pot, pos, t):
        """Force derivatives in Agama's ``der`` order
        ``[dFx/dx, dFy/dy, dFz/dz, dFx/dy, dFy/dz, dFz/dx]``.

        ``PotentialGPU.forceDeriv`` takes one time for all points, and the
        release points of a stream each have their own.  The derivatives are
        therefore 4th-order central differences of the force the integration
        kernel evaluates, which takes a time per point (12 force evaluations
        per point, one launch).
        """
        from ..agama_helper._cupy import cp
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        n = pos.shape[0]
        t = np.broadcast_to(np.asarray(t, dtype=np.float64), (n,))
        tab = self.tables(pot)
        f32 = any(tab.f32_leaves.values())
        rel = self._FD_REL["float32" if f32 else "float64"]
        h = rel * np.maximum(np.linalg.norm(pos, axis=1), 1e-6)

        shifts = (2.0, 1.0, -1.0, -2.0)
        pts = np.empty((3, 4, n, 3))
        for j in range(3):
            for k, s in enumerate(shifts):
                pts[j, k] = pos
                pts[j, k, :, j] += s * h
        F = cp.asnumpy(self.force(pot, pts.reshape(-1, 3), np.tile(t, 12)))
        F = F.reshape(3, 4, n, 3)
        # J[n, i, j] = dF_i / dx_j
        J = (-F[:, 0] + 8.0 * F[:, 1] - 8.0 * F[:, 2] + F[:, 3]) / (12.0 * h[None, :, None])
        J = np.transpose(J, (1, 2, 0))
        J = 0.5 * (J + np.transpose(J, (0, 2, 1)))      # the exact tensor is symmetric
        return np.column_stack([J[:, 0, 0], J[:, 1, 1], J[:, 2, 2],
                                J[:, 0, 1], J[:, 1, 2], J[:, 2, 0]])
