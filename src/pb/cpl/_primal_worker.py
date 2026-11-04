"""Subprocess boundary for an optional, potentially aborting native backend."""
from pathlib import Path
import resource
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from .primal import _native_path


def main():
    directory, library, max_iter = sys.argv[1:]
    directory = Path(directory)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    X = np.load(directory/"X.npy", mmap_mode="r")
    with np.load(directory/"target.npz") as a:
        yp, weights = a["yp"], a["weights"]
    with threadpool_limits(limits=1):
        coef, bias, radii, loss = _native_path(X, yp, weights, library, int(max_iter))
    np.savez_compressed(directory/"path.npz", coef=coef, bias=bias, radii=radii, loss=loss)


if __name__ == "__main__":
    main()
