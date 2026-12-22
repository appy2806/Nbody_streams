"""read_hdf5_parallel and gizmo_parallel_read return exactly what plain h5py returns."""
import os
import tempfile

import h5py
import numpy as np
import pytest

import nbody_streams as nbs
from nbody_streams import _parallel_h5 as ph


@pytest.fixture
def blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(ph, "_SMALL", 10)          # force the helper processes on small data
    monkeypatch.setattr(ph, "_BLOCK", 700)
    rng = np.random.default_rng(0)
    files = []
    for i, n in enumerate((2503, 1201)):
        f = tmp_path / f"snap.{i}.hdf5"
        with h5py.File(f, "w") as h:
            g = h.create_group("PartType0")
            g.create_dataset("Coordinates", data=rng.normal(size=(n, 3)), chunks=(256, 1),
                             compression="gzip", shuffle=True)
            g.create_dataset("Metallicity", data=rng.random((n, 11)).astype("f4"), chunks=(300, 4),
                             compression="gzip")
            g.create_dataset("Masses", data=rng.random(n).astype("f4"))           # contiguous
            g.create_dataset("ParticleIDs", data=np.arange(n, dtype="u8"), chunks=(100,))
            if i == 1:
                h.create_dataset("PartType5/Masses", data=np.ones(20))            # one block only
        files.append(f)
    return files


def plain(files, name, cols=None):
    out = []
    for f in files:
        with h5py.File(f) as h:
            if name in h:
                out.append(h[name][()] if cols is None else h[name][:, cols])
    return np.concatenate(out)


@pytest.mark.parametrize("workers", (1, 3))
def test_identical_to_h5py(blocks, workers):
    want = {"PartType0/Coordinates": None, "PartType0/Metallicity": [0, 1, 5, 10],
            "PartType0/Masses": None, "PartType0/ParticleIDs": None, "PartType5/Masses": None}
    got = nbs.read_hdf5_parallel(blocks, want, workers=workers)
    for k, c in want.items():
        ref = plain(blocks, k, c)
        assert got[k].dtype == ref.dtype
        np.testing.assert_array_equal(got[k], ref)


def test_names_only_and_single_file(blocks):
    got = nbs.read_hdf5_parallel(blocks[0], ["PartType0/Masses"], workers=2)
    np.testing.assert_array_equal(got["PartType0/Masses"], plain(blocks[:1], "PartType0/Masses"))


def test_errors_and_cleanup(blocks):
    shm = "/dev/shm" if os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
    left = lambda: {f for f in os.listdir(shm) if f.startswith("nbs_h5_")}
    before = left()
    with pytest.raises(KeyError):
        nbs.read_hdf5_parallel(blocks, ["PartType0/Nope"], workers=1)
    with pytest.raises(ValueError):
        nbs.read_hdf5_parallel(blocks, {"PartType0/Masses": [0]}, workers=1)
    with pytest.raises(OSError):
        nbs.read_hdf5_parallel(blocks, {"PartType0/Metallicity": [0, 99]}, workers=2)
    assert left() <= before


def test_wrapped_file_behaves_like_h5py(blocks):
    with ph._Pool(2) as pool, ph._H5py(pool).File(blocks[0], "r") as f, h5py.File(blocks[0]) as h:
        g, r = f["PartType0"], h["PartType0"]
        assert list(g.keys()) == list(r.keys()) and "Masses" in g and len(g) == len(r)
        for k, v in g.items():
            assert v.shape == r[k].shape and v.dtype == r[k].dtype
            a = np.zeros(v.shape, v.dtype)
            a[:] = v                                   # how gizmo_analysis reads
            np.testing.assert_array_equal(a, r[k][()])
        ix = np.array([1, 4])
        np.testing.assert_array_equal(g["Metallicity"][:, ix], r["Metallicity"][:, ix])
        np.testing.assert_array_equal(g["Coordinates"][5:9], r["Coordinates"][5:9])


def test_gizmo_is_restored():
    gizmo_io = pytest.importorskip("gizmo_analysis.gizmo_io")
    with pytest.raises(RuntimeError, match="stop"):
        with nbs.gizmo_parallel_read(1):
            assert gizmo_io.h5py is not h5py
            raise RuntimeError("stop")
    assert gizmo_io.h5py is h5py
