"""Parallel reading of compressed HDF5 snapshots (GIZMO / FIRE, or any chunked file).

Reading such a snapshot is limited by decompression, which HDF5 does on one core, and h5py
holds a global lock, so threads do not help.  Here helper processes each read a chunk-aligned
block into shared memory.  Values are identical to plain h5py.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

__all__ = ["read_hdf5_parallel", "gizmo_parallel_read"]

_WORKER = Path(__file__).with_name("_h5_worker.py")
_SMALL = 2_000_000          # below this many elements a plain read is as fast
_BLOCK = 2_000_000          # elements per job


def _default_workers() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, min(16, n or 1))


class _Pool:
    """Helper processes fed over pipes.  A context manager."""

    def __init__(self, workers: int | None = None):
        n = _default_workers() if workers is None else int(workers)
        if n < 1:
            raise ValueError("workers must be >= 1")
        self._procs = [subprocess.Popen([sys.executable, str(_WORKER)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True) for _ in range(n)]
        self._idle: queue.Queue = queue.Queue()
        for p in self._procs:
            self._idle.put(p)
        self._threads = ThreadPoolExecutor(n)
        self._dir = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._threads.shutdown(wait=True)
        for p in self._procs:
            p.stdin.close()
        for p in self._procs:
            p.wait()
            p.stdout.close()

    def _run(self, job):
        p = self._idle.get()
        try:
            p.stdin.write(json.dumps(job) + "\n")
            p.stdin.flush()
            msg = p.stdout.readline()
        finally:
            self._idle.put(p)
        if msg == "":
            raise RuntimeError("an HDF5 helper process died")
        if msg.strip():
            raise OSError(f"{job['file']}:{job['dset']}: {msg.strip()}")

    def read(self, parts, cols=None) -> np.ndarray:
        """Concatenate datasets along axis 0.  ``parts``: list of open h5py datasets of equal
        dtype and trailing shape; ``cols``: list of columns of a 2-D dataset, or None."""
        d0 = parts[0]
        if any(d.dtype != d0.dtype or d.shape[1:] != d0.shape[1:] for d in parts):
            raise ValueError(f"{d0.name}: dtype or shape differs between files")
        n = sum(d.shape[0] for d in parts)
        two = d0.ndim == 2
        if cols is not None and not two:
            raise ValueError(f"{d0.name}: columns requested of a {d0.ndim}-D dataset")
        use = list(range(d0.shape[1])) if two and cols is None else cols
        shape = (n, len(use)) if two else (n,) + d0.shape[1:]
        size = int(np.prod(shape, dtype=np.int64))
        if size == 0 or (size < _SMALL and len(parts) == 1) or d0.dtype.hasobject:
            get = (lambda d: d[()]) if cols is None else (lambda d: d[:, use])
            return np.concatenate([get(d) for d in parts]) if len(parts) > 1 else get(d0)

        fd, shm = tempfile.mkstemp(prefix="nbs_h5_", dir=self._dir)
        try:
            os.ftruncate(fd, size * d0.dtype.itemsize)
            os.close(fd)
            jobs, lo = [], 0
            for d in parts:
                # one column per job where the file stores columns in separate chunks
                w = (d.chunks[1] if d.chunks else len(use)) if two else 1
                groups = [(c, use[c:c + w]) for c in range(0, len(use), w)] if two else [None]
                step = max(1, _BLOCK // max(1, w * int(np.prod(d.shape[1 + two:]))))
                if d.chunks:
                    step = max(1, round(step / d.chunks[0])) * d.chunks[0]
                for g in groups:
                    for r in range(0, d.shape[0], step):
                        e = min(r + step, d.shape[0])
                        jobs.append(dict(file=d.file.filename, dset=d.name, shm=shm,
                                         dtype=d.dtype.str, shape=shape, rows=(r, e, lo + r),
                                         cols=g))
                lo += d.shape[0]
            list(self._threads.map(self._run, jobs))
            return np.fromfile(shm, d0.dtype).reshape(shape)
        finally:
            os.unlink(shm)


def read_hdf5_parallel(files, datasets, workers: int | None = None) -> dict[str, np.ndarray]:
    """Read datasets from one HDF5 file, or from the blocks of a multi-file snapshot.

    Parameters
    ----------
    files : path or sequence of paths
        Blocks are concatenated in the order given.  A block without a dataset is skipped.
    datasets : sequence of str, or dict
        Dataset names, e.g. ``"PartType4/Coordinates"``.  A dict maps each name to a list of
        increasing columns, or to None for all of them.
    workers : int, optional
        Helper processes.  Default: the available cores, at most 16.

    Returns
    -------
    dict of ndarray
        Raw values as stored: no unit conversion.

    Examples
    --------
    >>> d = read_hdf5_parallel(sorted(glob("snapdir_600/*.hdf5")),
    ...                        {"PartType4/Coordinates": None, "PartType4/Metallicity": [0, 1]})
    """
    files = [files] if isinstance(files, (str, os.PathLike)) else list(files)
    wanted = dict(datasets) if isinstance(datasets, dict) else dict.fromkeys(
        [datasets] if isinstance(datasets, str) else datasets)
    handles = []
    try:
        for f in files:
            handles.append(h5py.File(f, "r"))
        out = {}
        with _Pool(workers) as pool:
            for name, cols in wanted.items():
                parts = [h[name] for h in handles if name in h]
                if not parts:
                    raise KeyError(f"{name} is in none of the {len(files)} files")
                out[name] = pool.read(parts, None if cols is None else [int(c) for c in cols])
        return out
    finally:
        for h in handles:
            h.close()


# ---------------------------------------------------------------- gizmo_analysis
class _Dataset:
    """An h5py dataset whose full reads go through the pool; all else is passed on."""

    def __init__(self, dset, pool):
        self._d, self._pool = dset, pool

    def __getattr__(self, name):
        return getattr(self._d, name)

    def __len__(self):
        return len(self._d)

    def __array__(self, dtype=None, copy=None):
        a = self._pool.read([self._d]) if self._d.ndim in (1, 2) else self._d[()]
        return a if dtype is None else a.astype(dtype, copy=False)

    def __getitem__(self, key):
        if (self._d.ndim == 2 and isinstance(key, tuple) and len(key) == 2
                and isinstance(key[0], slice) and key[0] == slice(None)
                and isinstance(key[1], (list, np.ndarray))):
            c = np.asarray(key[1])
            if c.ndim == 1 and c.size and c.dtype.kind in "iu" and c[0] >= 0 and np.all(np.diff(c) > 0):
                return self._pool.read([self._d], c.tolist())
        return self._d[key]


class _Group:
    def __init__(self, group, pool):
        self._g, self._pool = group, pool

    def __getattr__(self, name):
        return getattr(self._g, name)

    def __getitem__(self, key):
        return _wrap(self._g[key], self._pool)

    def __contains__(self, key):
        return key in self._g

    def __iter__(self):
        return iter(self._g)

    def __len__(self):
        return len(self._g)

    def values(self):
        return [self[k] for k in self._g]

    def items(self):
        return [(k, self[k]) for k in self._g]


class _File(_Group):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._g.close()


def _wrap(obj, pool):
    if isinstance(obj, h5py.Dataset):
        return _Dataset(obj, pool)
    return _Group(obj, pool) if isinstance(obj, h5py.Group) else obj


class _H5py:
    """Stands in for the ``h5py`` module: read-only files are wrapped, the rest is h5py."""

    def __init__(self, pool):
        self._pool = pool

    def __getattr__(self, name):
        return getattr(h5py, name)

    def File(self, name, mode="r", *args, **kwargs):
        f = h5py.File(name, mode, *args, **kwargs)
        return _File(f, self._pool) if mode == "r" else f


@contextmanager
def gizmo_parallel_read(workers: int | None = None):
    """Make ``gizmo_analysis`` read snapshots in parallel inside a ``with`` block.

    Calls to ``gizmo_analysis`` stay as they are, and so do their results (units, hosts,
    derived properties): only the reading of datasets changes.  The installed package is not
    modified, and reading is back to normal after the block.  Not for use from several threads
    at once.

    Parameters
    ----------
    workers : int, optional
        Helper processes.  Default: the available cores, at most 16.

    Examples
    --------
    >>> import gizmo_analysis as gizmo
    >>> with gizmo_parallel_read():
    ...     part = gizmo.io.Read.read_snapshots(["star", "gas"], "index", 600, sim_dir)
    """
    from gizmo_analysis import gizmo_io

    original = gizmo_io.h5py
    with _Pool(workers) as pool:
        gizmo_io.h5py = _H5py(pool)
        try:
            yield
        finally:
            gizmo_io.h5py = original
