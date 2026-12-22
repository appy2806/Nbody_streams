"""Non-finite initial conditions or particles stop a run with FloatingPointError."""
import numpy as np
import pytest

from nbody_streams import run_simulation, Species


def _xv(n=64, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 6))


def test_nonfinite_initial_conditions_raise():
    xv = _xv()
    xv[3, 0] = np.nan
    with pytest.raises(FloatingPointError, match="row 3"):
        run_simulation(xv, [Species.star(N=64, mass=1.0, softening=0.1)],
                       time_start=0.0, time_end=0.1, dt=0.01, architecture="cpu",
                       method="direct", save_snapshots=False, verbose=False)


def test_particles_going_nonfinite_raise(tmp_path):
    # An external force that returns NaN after the first step poisons the run.
    def bad_force(pos, t):
        a = np.zeros_like(pos)
        if t > 0.015:
            a[0, 0] = np.nan
        return a

    class Bad:
        def force(self, pos, t=0.0):
            return bad_force(np.asarray(pos), t)

    with pytest.raises(FloatingPointError, match="non-finite"):
        run_simulation(_xv(), [Species.star(N=64, mass=1.0, softening=0.1)],
                       time_start=0.0, time_end=0.1, dt=0.01, architecture="cpu",
                       method="direct", external_potential=Bad(), output_dir=str(tmp_path),
                       snapshots=5, verbose=False)
