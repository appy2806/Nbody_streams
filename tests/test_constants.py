"""The package has one gravitational constant."""
import inspect
import re
from pathlib import Path

import pytest

import nbody_streams as nbs
from nbody_streams._constants import G_DEFAULT


def test_every_default_is_the_same_G():
    funcs = [nbs.run_simulation, nbs.run_nbody_cpu, nbs.run_nbody_gpu, nbs.make_plummer_sphere,
             nbs.compute_nbody_forces_cpu, nbs.compute_nbody_forces_gpu,
             nbs.compute_nbody_potential_cpu, nbs.compute_nbody_potential_gpu]
    if hasattr(nbs, "run_nbody_gpu_tree"):
        funcs += [nbs.run_nbody_gpu_tree, nbs.tree_gravity_gpu]
    for f in funcs:
        assert inspect.signature(f).parameters["G"].default == G_DEFAULT, f.__name__
    assert nbs.G_DEFAULT == nbs.NBODY_UNITS["G"] == G_DEFAULT


def test_G_is_assigned_in_one_file_only():
    root = Path(nbs.__file__).parent
    pattern = re.compile(r"=\s*(float\()?4\.30\d*e-0?6")
    hits = {p.name for p in root.rglob("*.py") if "tests" not in p.parts
            for line in p.read_text().splitlines() if pattern.search(line) and "G = 4.30092e-6" not in line}
    assert hits == {"_constants.py"}


def test_G_is_agamas():
    agama = pytest.importorskip("agama")
    agama.setUnits(mass=1, length=1, velocity=1)
    assert G_DEFAULT == agama.G
