"""Where the fast stream generators do their potential and orbit work.

The drivers in :mod:`spray` and :mod:`restricted` are written once, against
the few operations collected here, and run on either backend:

* :class:`_CPUBackend`: ``agama.Potential`` and ``agama.orbit`` (the original
  code path; results unchanged).
* :class:`_GPUBackend`: :func:`~nbody_streams.agama_helper.PotentialGPU` and
  :func:`nbody_streams.orbit`.  Nothing but the progenitor profile tables
  (King, cut-off Spheroid) goes through Agama.

The backend follows from the host potential: an ``agama.Potential`` host runs
on the CPU and a ``PotentialGPU`` host on the GPU.

Private: not part of the public API.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._common import (
    AGAMA_AVAILABLE,
    _agama_orbit,
    _create_perturber_potential,
    _get_prog_GalaxyModel,
    _perturber_scale_table,
    _validate_perturber,
)

# Agama's G for (Msun, kpc, km/s); the GPU backend must not need Agama for it.
_G_KPC_KMS_MSUN = 4.30091727067736e-06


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


# ---------------------------------------------------------------------------
# GPU: PotentialGPU + nbody_streams.orbit
# ---------------------------------------------------------------------------

class _GPUBackend:
    name = "gpu"
    G = _G_KPC_KMS_MSUN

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
    def tables(self, pot):
        from ..agama_helper._orbit import _Tables
        hit = self._tables.get(id(pot))
        if hit is None:
            hit = self._tables[id(pot)] = (pot, _Tables(pot))   # pot: keeps id() valid
        return hit[1]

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
        npts = self._TRAJ_MIN
        while True:
            times, traj = self.orbit(potential=pot_host, ic=w_init, time=time_total,
                                     timestart=t_start, trajsize=npts)
            rate = np.linalg.norm(traj[:, 3:6], axis=1) / np.maximum(
                np.linalg.norm(traj[:, :3], axis=1), 1e-300)
            need = int(np.ceil(time_total * float(rate.max()) / self._TRAJ_RAD)) + 1
            if need <= npts or npts >= self._TRAJ_MAX:
                break
            npts = min(max(need, 2 * npts), self._TRAJ_MAX)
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
        from ..agama_helper._orbit import _orbit_impl
        if kwargs:
            raise TypeError(f"Unsupported orbit arguments on the GPU backend: {sorted(kwargs)}")
        times, traj, _ = _orbit_impl(
            potential, ic, time, timestart, trajsize, accuracy,
            output_times=output_times, _tables=self.tables(potential))
        return times, traj

    def orbit_sampled(self, potential, ic, timestart, time, save_times,
                      accuracy, verbose=False):
        return self.orbit(potential=potential, ic=ic, time=time, timestart=timestart,
                          accuracy=accuracy, output_times=save_times)[1]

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
