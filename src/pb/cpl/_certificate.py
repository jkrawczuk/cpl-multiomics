"""Full-input dual witnesses; no screening or stochastic optimization."""
import numpy as np
from scipy.optimize import linprog
from ._base import correlations


def certificate(X, yp, cap, w, b, raw_dual, gap_tolerance=1e-8):
    dual = np.clip(raw_dual, 0, cap)
    pos = yp > 0
    left, right = float(dual[pos].sum()), float(dual[~pos].sum())
    if left > right:
        dual[pos] *= right / left
    elif right > left:
        dual[~pos] *= left / right
    corr = correlations(X, yp * dual)
    scale = max(1., float(np.abs(corr).max(initial=0))) * (1 + 1e-12)
    dual /= scale
    primal = float(np.abs(w).sum() + cap @ np.maximum(0, 1 - yp * (X @ w + b)))
    lower = float(dual.sum())
    gap = (primal - lower) / max(1., abs(primal))
    info = {"primal_objective": primal, "dual_lower_bound": lower,
            "absolute_gap": primal - lower, "relative_gap": gap,
            "max_abs_dual_correlation": float(np.abs(corr).max(initial=0) / scale),
            "intercept_dual_residual": float(abs(yp @ dual)),
            "dual_box_violation": float(max(np.maximum(-dual, 0).max(initial=0),
                                             np.maximum(dual-cap, 0).max(initial=0))),
            "gap_tolerance": gap_tolerance, "full_feature_count": X.shape[1],
            "all_features_checked": True}
    valid = (-gap_tolerance <= gap <= gap_tolerance
             and info["intercept_dual_residual"] <= 1e-8)
    return dual, info, valid


def independent_dual(X, yp, cap, gap_tolerance=1e-8):
    """Certify a PRIMAL candidate using an independently priced dual LP.

    This check uses HiGHS and its time is separate from native PRIMAL time.
    Only a feasible lower bound is returned; acceptance also needs the primal gap.
    """
    active = []
    mask = np.zeros(X.shape[1], dtype=bool)
    for _ in range(X.shape[1] + 1):
        Z = (yp[:, None] * X[:, active]).T
        result = linprog(-np.ones(len(yp)), A_ub=np.r_[Z, -Z] if len(active) else None,
                         b_ub=np.ones(2 * len(active)) if len(active) else None,
                         A_eq=yp[None, :], b_eq=[0.], bounds=list(zip(np.zeros(len(yp)), cap)),
                         method="highs-ds", options={"dual_feasibility_tolerance": 1e-9,
                                                     "primal_feasibility_tolerance": 1e-9})
        if not result.success:
            raise RuntimeError("Independent PRIMAL dual check failed: " + result.message)
        corr = np.abs(correlations(X, yp * result.x))
        violated = np.flatnonzero((~mask) & (corr > 1 + 1e-9))
        if not len(violated):
            return result.x
        ranked = violated[np.lexsort((violated, -corr[violated]))][:32]
        active.extend(ranked.tolist())
        mask[ranked] = True
    raise RuntimeError("Independent dual check failed to converge")
