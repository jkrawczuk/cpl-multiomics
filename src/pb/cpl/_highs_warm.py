"""Incremental restricted LP using the HiGHS binding bundled with pinned SciPy.

This private boundary is tested against SciPy 1.16.3 / HiGHS 1.8.0. It is
not a general-purpose linprog replacement. No process-global solver patching
or scheduler resets are performed.
"""
import time

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeResult


def _load_core():
    try:
        from scipy.optimize._highspy import _core
    except ImportError as error:
        raise ImportError(
            'WarmStartColumnGenerationCPL requires the bundled HiGHS binding '
            'from the project-pinned SciPy 1.16.3'
        ) from error
    return _core


class _WarmHighsLP:
    """One native solver per fit; append signed feature pairs between rounds."""

    def __init__(self, history, threads=None):
        self.core = _load_core()
        self.highs = self.core._Highs()
        self.history = history
        self.matrix = None
        self.cost = None
        self.lower = None
        self.upper = None
        self.rhs = None
        self._check(self.highs.setOptionValue('output_flag', False))
        self._check(self.highs.setOptionValue('log_to_console', False))
        self._check(self.highs.setOptionValue('simplex_strategy', 1))
        if threads is not None:
            self._check(self.highs.setOptionValue('threads', int(threads)))

    def _check(self, status, *, allow_warning=False):
        if allow_warning and status == self.core.HighsStatus.kWarning:
            return
        if status != self.core.HighsStatus.kOk:
            raise RuntimeError('Incremental HiGHS API failed: ' + str(status))

    def __call__(self, c, *, A_ub, b_ub, bounds, method, options):
        started = time.perf_counter()
        m = A_ub.shape[0]
        if (len(c)-m-1) % 2 or method not in ('highs-ds', 'highs-ipm'):
            raise ValueError('Invalid restricted CPL LP structure')
        q = (len(c)-m-1)//2
        # The parent uses [w+,w-,b,slacks]. Keep stable native column positions
        # [b,slacks,w0+,w0-,...] so additions never move existing columns.
        order = np.r_[2*q, np.arange(2*q+1, len(c)),
                      np.column_stack([np.arange(q), q+np.arange(q)]).ravel()].astype(int)
        matrix = sparse.csc_matrix(A_ub[:, order])
        cost = np.asarray(c, dtype=float)[order]
        inf = self.core.kHighsInf
        lower = np.array([-inf if bounds[i][0] is None else bounds[i][0] for i in order], dtype=float)
        upper = np.array([inf if bounds[i][1] is None else bounds[i][1] for i in order], dtype=float)
        rhs = np.asarray(b_ub, dtype=float)
        h = self.highs
        options = dict(options)
        self._check(h.setOptionValue('solver', 'ipm' if method == 'highs-ipm' else 'simplex'))
        self._check(h.setOptionValue('presolve', 'on' if options.pop('presolve', True) else 'off'))
        for key, value in options.items():
            # HiGHS accumulates native runtime across repeated run() calls.
            # The parent supplies remaining wall time, not a lifetime deadline.
            if key == 'time_limit':
                value += h.getRunTime()
            self._check(h.setOptionValue(key, value))
        reused = self.matrix is not None
        basis_before = bool(h.getBasis().valid) if reused else False
        column_add_warning = False
        if reused:
            n = self.matrix.shape[1]
            if (matrix.shape[1] < n or (matrix[:, :n] != self.matrix).nnz
                or not np.array_equal(cost[:n], self.cost)
                or not np.array_equal(lower[:n], self.lower)
                or not np.array_equal(upper[:n], self.upper)
                or not np.array_equal(rhs, self.rhs)):
                raise ValueError('Existing restricted LP changed during warm start')
            extra = sparse.csc_matrix(matrix[:, n:])
            if extra.shape[1]:
                status = h.addCols(extra.shape[1], cost[n:], lower[n:], upper[n:],
                                   extra.nnz, extra.indptr.astype(np.int32),
                                   extra.indices.astype(np.int32), extra.data)
                # HiGHS may warn when dropping coefficients below its native
                # small-matrix threshold. Acceptance still requires the parent's
                # unchanged certificate on the ORIGINAL full input matrix.
                column_add_warning = status == self.core.HighsStatus.kWarning
                self._check(status, allow_warning=True)
        else:
            lp = self.core.HighsLp()
            lp.num_col_, lp.num_row_ = len(c), m
            lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower, upper
            lp.row_lower_, lp.row_upper_ = np.full(m, -inf), rhs
            lp.a_matrix_.format_ = self.core.MatrixFormat.kColwise
            lp.a_matrix_.start_ = matrix.indptr.astype(np.int32)
            lp.a_matrix_.index_ = matrix.indices.astype(np.int32)
            lp.a_matrix_.value_ = matrix.data
            self._check(h.passModel(lp))
        if method == 'highs-ipm':
            # Preserve the parent's explicit polishing step, with no stale basis.
            self._check(h.clearSolver())
        basis_at_run = bool(h.getBasis().valid)
        solve_started = time.perf_counter()
        status = h.run()
        if status == self.core.HighsStatus.kError:
            raise RuntimeError('Incremental HiGHS failed to run')
        solution, info = h.getSolution(), h.getInfo()
        model_status = h.getModelStatus()
        x = np.empty(len(c))
        x[order] = solution.col_value
        self.history.append({
            'round': len(self.history)+1, 'active_columns': q,
            'column_add_warning': column_add_warning,
            'basis_reused': bool(reused and basis_before and basis_at_run and method == 'highs-ds'),
            'method': method, 'simplex_iterations': int(info.simplex_iteration_count),
            'ipm_iterations': int(info.ipm_iteration_count),
            'call_seconds': time.perf_counter()-started,
            'native_run_seconds': time.perf_counter()-solve_started,
        })
        self.matrix, self.cost = matrix, cost
        self.lower, self.upper, self.rhs = lower, upper, rhs
        return OptimizeResult(
            success=model_status == self.core.HighsModelStatus.kOptimal,
            x=x, message=h.modelStatusToString(model_status),
            nit=int(info.simplex_iteration_count),
            ineqlin=OptimizeResult(marginals=np.asarray(solution.row_dual)),
        )
