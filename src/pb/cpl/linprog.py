"""Complete CPL LP solved by SciPy/HiGHS, with sparse or dense constraints.

Objective: ||w||_1 + C * sum(sample_weight * hinge), with a free intercept.
The dense format preserves the small-problem reference formulation; the sparse
format avoids quadratic storage of the absolute-value blocks but is still a
full LP. Neither format performs external feature selection.

Formulation derived from the project's original MIT-licensed CPL implementation
(source commit a4879ce681fa4ac8da9f4a0668b720f39e6e41a3).
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from ._base import _BaseCPL
from ._certificate import certificate


def build_constraints(X, y_pm):
    X = sparse.csr_matrix(X, dtype=np.float64)
    m, p = X.shape
    eye = sparse.eye(p, format="csr")
    margin = sparse.hstack([-X.multiply(y_pm[:, None]), sparse.csr_matrix(-y_pm[:, None]),
                            -sparse.eye(m, format="csr"), sparse.csr_matrix((m, p))], format="csr")
    positive = sparse.hstack([eye, sparse.csr_matrix((p, 1+m)), -eye], format="csr")
    negative = sparse.hstack([-eye, sparse.csr_matrix((p, 1+m)), -eye], format="csr")
    A = sparse.vstack([margin, positive, negative], format="csc")
    A.eliminate_zeros()
    return A, np.r_[-np.ones(m), np.zeros(2*p)]


class LinprogCPL(_BaseCPL):
    """Full linear program; ``storage`` selects sparse or dense assembly.

    Default class weights sum to one. Explicit sample_weight replaces them and
    is not rescaled. Binary labels may be strings or numbers. decision_function
    is a signed margin; this classifier does not expose calibrated probabilities.
    """
    def __init__(self, C=1., class_weight_mode="balanced", storage="sparse",
                 time_limit=None, gap_tolerance=1e-8):
        super().__init__(C=C, class_weight_mode=class_weight_mode)
        self.storage = storage
        self.time_limit = time_limit
        self.gap_tolerance = gap_tolerance

    def fit(self, X, y, sample_weight=None):
        X, yp, weights = self._prepare_fit(X, y, sample_weight)
        self.certified_ = False
        if self.storage not in ("dense", "sparse"):
            raise ValueError("storage must be dense or sparse")
        if self.time_limit is not None and (not np.isfinite(self.time_limit) or self.time_limit <= 0):
            raise ValueError("time_limit must be positive and finite")
        if not np.isfinite(self.gap_tolerance) or self.gap_tolerance <= 0:
            raise ValueError("gap_tolerance must be positive and finite")
        m, p = X.shape
        A, rhs = build_constraints(X, yp)
        self.lp_statistics_ = {"rows": A.shape[0], "columns": A.shape[1], "nonzeros": int(A.nnz),
            "constraint_storage_bytes": int(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes),
            "equivalent_dense_bytes": int(A.shape[0]*A.shape[1]*8), "storage": self.storage}
        if self.storage == "dense":
            # Retain the original reference's interleaved positive/negative rows.
            order = np.r_[np.arange(m), np.column_stack([m+np.arange(p), m+p+np.arange(p)]).ravel()]
            A, rhs = A[order].toarray(), rhs[order]
            self.lp_statistics_["constraint_storage_bytes"] = A.nbytes
        objective = np.r_[np.zeros(p+1), self.C*weights, np.ones(p)]
        bounds = [(None, None)]*(p+1) + [(0, None)]*(m+p)
        options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
        if self.time_limit is not None:
            options["time_limit"] = self.time_limit
        result = linprog(objective, A_ub=A, b_ub=rhs, bounds=bounds, method="highs", options=options)
        if not result.success:
            raise RuntimeError("linprog failed: " + result.message)
        w, b = result.x[:p], float(result.x[p])
        dual, info, valid = certificate(X, yp, self.C*weights, w, b,
                                         -np.asarray(result.ineqlin.marginals[:m]), self.gap_tolerance)
        self.certificate_ = info
        if not valid:
            raise RuntimeError("Full LP returned no certified optimum")
        self._finish_fit(X, yp, weights, w, b, int(result.nit))
        self.dual_ = dual
        self.certified_ = True
        self.l1_norm_raw_ = float(result.x[p+1+m:].sum())
        self.max_constraint_violation_ = float(np.maximum(A@result.x-rhs, 0).max())
        return self
