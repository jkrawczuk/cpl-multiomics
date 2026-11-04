"""Experimental scikit-learn CPL backed by a separately built PRIMAL library.

The native PSM engine is optional and never imported by ordinary classifiers.
A child process contains native aborts. Nonfinite paths and candidates without
an independently checked global certificate are rejected. PRIMAL has failed
our full-LGG benchmark; this adapter is retained for reproducible investigation.
Native source/adapter licensing is documented in native/LICENSE (GPL-3.0).
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from ._base import _BaseCPL
from ._certificate import certificate, independent_dual


def _native_path(X, yp, weights, library_path, max_iter):
    """Worker-only native call; outputs rows of coefficients, intercepts, radii."""
    import ctypes
    library = ctypes.CDLL(str(library_path))
    function = library.WeightedSparseSVM_api
    di = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dd = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [di, di, dd, dd, dd, di, dd, di, dd, dd, dd, dd]
    function.restype = None
    count = np.zeros(1, dtype=np.int32)
    radii = np.zeros(max_iter)
    coef = np.zeros((max_iter, X.shape[1]))
    loss = np.zeros(max_iter)
    bias = np.zeros(max_iter)
    function(np.array([len(yp)], dtype=np.int32), np.array([X.shape[1]], dtype=np.int32),
             np.ascontiguousarray(X), np.ascontiguousarray(yp), np.ascontiguousarray(weights),
             np.array([max_iter], dtype=np.int32), np.array([0.]), count, radii, coef, loss, bias)
    size = int(count[0])
    if not 0 < size <= max_iter:
        raise RuntimeError("PRIMAL returned an invalid path size")
    return coef[:size], bias[:size], radii[:size], loss[:size]


def _run_native(X, yp, weights, library, max_iter, timeout):
    # Input artifacts are private, temporary and removed on success or failure.
    with tempfile.TemporaryDirectory(prefix="cpl-primal-") as directory:
        directory = Path(directory)
        np.save(directory/"X.npy", X)
        np.savez(directory/"target.npz", yp=yp, weights=weights)
        command = [sys.executable, "-m", "pb.cpl._primal_worker", str(directory),
                   str(library), str(max_iter)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("PRIMAL worker exceeded time_limit; no certified model") from error
        if result.returncode:
            raise RuntimeError(f"PRIMAL worker failed ({result.returncode}); no certified model: "
                               + result.stderr[-1500:])
        with np.load(directory/"path.npz") as path:
            return tuple(path[key].copy() for key in ("coef", "bias", "radii", "loss"))


class PrimalCPL(_BaseCPL):
    """PRIMAL path plus independent HiGHS dual certification, with no fallback.

    library_path must point to the separately built weighted entrypoint (or be
    supplied through CPL_PRIMAL_LIBRARY). max_iter bounds native path nodes.
    time_limit bounds the native subprocess, including serialization/loading;
    it does not bound independent HiGHS certification. native_seconds_ measures
    the worker round trip including parent-side input serialization and cleanup;
    certification_seconds_ is reported separately.
    """
    def __init__(self, C=1., class_weight_mode="balanced", library_path=None,
                 max_iter=300, time_limit=600., gap_tolerance=1e-8):
        super().__init__(C=C, class_weight_mode=class_weight_mode)
        self.library_path = library_path
        self.max_iter = max_iter
        self.time_limit = time_limit
        self.gap_tolerance = gap_tolerance

    def fit(self, X, y, sample_weight=None):
        X, yp, weights = self._prepare_fit(X, y, sample_weight)
        self.certified_ = False
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.time_limit) or self.time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")
        if not np.isfinite(self.gap_tolerance) or self.gap_tolerance <= 0:
            raise ValueError("gap_tolerance must be positive and finite")
        location = self.library_path or os.environ.get("CPL_PRIMAL_LIBRARY")
        if not location or not Path(location).is_file():
            raise ImportError("PRIMAL is optional: build the weighted library with make primal-build "
                              "and supply library_path or CPL_PRIMAL_LIBRARY")
        started = time.perf_counter()
        coef, bias, radii, loss = _run_native(X, yp, weights, Path(location).resolve(),
                                            self.max_iter, self.time_limit)
        self.native_seconds_ = time.perf_counter() - started
        self.path_nodes_ = len(radii)
        self.path_hit_limit_ = self.path_nodes_ >= self.max_iter
        if (coef.ndim != 2 or coef.shape != (len(radii), X.shape[1]) or len(radii) == 0
            or bias.shape != radii.shape or loss.shape != radii.shape):
            raise RuntimeError("PRIMAL returned an invalid path shape; no certified model")
        if not all(np.isfinite(a).all() for a in (coef, bias, radii, loss)):
            self.nonfinite_output_ = True
            raise RuntimeError("PRIMAL returned nonfinite path values; no certified model")
        objectives = []
        for w, b in zip(coef, bias):
            objectives.append(float(np.abs(w).sum()+self.C*weights@np.maximum(0, 1-yp*(X@w+b))))
        selected = int(np.argmin(objectives))
        w, b = coef[selected], float(bias[selected])
        started = time.perf_counter()
        raw_dual = independent_dual(X, yp, self.C*weights)
        dual, info, valid = certificate(X, yp, self.C*weights, w, b, raw_dual, self.gap_tolerance)
        self.certification_seconds_ = time.perf_counter() - started
        self.certificate_ = info
        self.selected_path_index_ = selected
        if not valid:
            raise RuntimeError("PRIMAL path contains no certified C optimum (relative gap "
                               f"{info['relative_gap']:.3g}); no fitted model accepted")
        self._finish_fit(X, yp, weights, w, b, self.path_nodes_)
        self.dual_ = dual
        self.certified_ = True
        return self
