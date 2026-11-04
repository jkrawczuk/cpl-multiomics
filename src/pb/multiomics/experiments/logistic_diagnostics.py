"""Independent optimality diagnostics for L1 logistic with penalized intercept."""
import numpy as np
from scipy.special import expit, xlogy
from pb.cpl.column_generation import correlations

def logistic_certificate(X, y, w, b, cap, *, return_dual=False):
    """Feasible entropy dual bound, including the penalized synthetic intercept."""
    signed=2*np.asarray(y)-1
    margin=signed*(X@w+b)
    alpha=cap*expit(-margin)
    corr=correlations(X,signed*alpha)
    intercept_corr=float(signed@alpha)
    scale=max(1.,float(np.abs(corr).max()),abs(intercept_corr))*(1+1e-12)
    feasible=alpha/scale
    q=feasible/cap
    dual=float(-np.sum(cap*(xlogy(q,q)+xlogy(1-q,1-q))))
    primal=float(np.abs(w).sum()+abs(b)+cap@np.logaddexp(0,-margin))
    gradient=-corr
    active=w!=0
    residual=np.where(active,np.abs(gradient+np.sign(w)),np.maximum(np.abs(gradient)-1,0))
    b_residual=abs(-intercept_corr+np.sign(b)) if b!=0 else max(0,abs(intercept_corr)-1)
    info={'primal_objective':primal,'dual_lower_bound':dual,
            'relative_gap':(primal-dual)/max(1,abs(primal)),
            'raw_max_abs_dual_correlation':max(float(np.abs(corr).max()),abs(intercept_corr)),
            'feasible_max_abs_dual_correlation':max(float(np.abs(corr).max()),abs(intercept_corr))/scale,
            'maximum_KKT_residual':max(float(residual.max()),float(b_residual)),
            'certified_at_relative_gap_1e-8':bool(-1e-8<=(primal-dual)/max(1,abs(primal))<=1e-8),
            'intercept_penalty':'abs(b); synthetic constant feature, intercept_scaling=1'}
    return (info,feasible) if return_dual else info


def replay_logistic_dual(w,b,score,yp,cap,dual,max_correlation):
    if (not np.isfinite(dual).all() or np.any(dual<0) or np.any(dual>cap+1e-12)
        or max_correlation>1+1e-8 or abs(yp@dual)>1+1e-8):
        raise AssertionError('Invalid saved logistic dual')
    primal=float(np.abs(w).sum()+abs(b)+cap@np.logaddexp(0,-yp*score))
    q=dual/cap
    lower=float(-np.sum(cap*(xlogy(q,q)+xlogy(1-q,1-q))))
    gap=(primal-lower)/max(1,abs(primal))
    if not -1e-8<=gap<=1e-8:raise AssertionError('Saved logistic model is not certified')
    return primal,float(gap)
