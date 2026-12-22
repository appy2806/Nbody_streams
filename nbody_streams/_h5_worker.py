"""Helper process of ``_parallel_h5``: reads blocks of HDF5 datasets into a shared file.

Run as a plain script (never imported by the package), so that starting it costs only
``import h5py`` and it inherits no CUDA, agama or numba state.  One JSON job per line on
stdin; one line back per job, empty on success or the error text.
"""
import json
import sys

import h5py
import numpy as np


def main():
    name, handle = None, None
    for line in sys.stdin:
        try:
            j = json.loads(line)
            if j["file"] != name:
                if handle is not None:
                    handle.close()
                handle, name = h5py.File(j["file"], "r"), j["file"]
            out = np.memmap(j["shm"], np.dtype(j["dtype"]), "r+", shape=tuple(j["shape"]))
            r0, r1, lo = j["rows"]
            d = handle[j["dset"]]
            if j["cols"] is None:
                out[lo:lo + r1 - r0] = d[r0:r1]
            else:
                c0, cols = j["cols"]
                out[lo:lo + r1 - r0, c0:c0 + len(cols)] = d[r0:r1, cols]
            del out
            msg = ""
        except Exception as exc:                                  # reported to the parent
            msg = repr(exc).replace("\n", " ")
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
