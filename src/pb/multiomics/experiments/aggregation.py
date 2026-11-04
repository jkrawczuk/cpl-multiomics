"""Predeclared late integration of independent binary CPL models; no SGD."""
import numpy as np
from scipy.optimize import linprog


def signed_votes(scores):
    return np.where(np.asarray(scores)>=0,1.,-1.)


def fit_vote_weights(votes,y,C=16.):
    """Nonnegative L1 + balanced hinge LP, with fixed zero intercept."""
    votes=np.asarray(votes,dtype=float);y=np.asarray(y)
    if votes.ndim!=2 or len(y)!=len(votes) or set(np.unique(y))!={0,1}:
        raise ValueError('Invalid binary OOF voting problem')
    if not np.isfinite(votes).all() or not np.isfinite(C) or C<=0:
        raise ValueError('Invalid values or vote regularization')
    m,p=votes.shape;yp=2*y-1.
    cap=C*np.where(y==1,.5/(y==1).sum(),.5/(y==0).sum())
    result=linprog(np.r_[np.ones(p),cap],A_ub=np.c_[-yp[:,None]*votes,-np.eye(m)],
                   b_ub=-np.ones(m),bounds=(0,None),method='highs-ds',
                   options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success:raise RuntimeError('Vote LP failed: '+result.message)
    w=result.x[:p];dual=np.clip(-result.ineqlin.marginals,0,cap)
    corr=votes.T@(yp*dual)
    dual/=max(1.,float(corr.max(initial=0)))*(1+1e-12)
    primal=float(w.sum()+cap@np.maximum(0,1-yp*(votes@w)))
    lower=float(dual.sum());gap=(primal-lower)/max(1.,abs(primal))
    if not -1e-8<=gap<=1e-8:raise RuntimeError('Vote LP global certificate failed')
    return w,{'primal_objective':primal,'dual_lower_bound':lower,'relative_gap':gap,
              'max_dual_correlation':float((votes.T@(yp*dual)).max(initial=0)),
              'C_vote':C,'intercept':0.,'certified':True},dual


def aggregate(scores,l1_norms,method,tie_index=0,weights=None):
    scores=np.asarray(scores);votes=signed_votes(scores)
    if scores.ndim!=2 or not 0<=tie_index<scores.shape[1]:raise ValueError('Invalid score matrix')
    fallback=False
    if method=='late_majority':value=votes.mean(axis=1)
    elif method=='late_margin':
        norms=np.asarray(l1_norms)
        # A zero-normal model has no separating direction; retain its hard vote
        # in majority voting, but assign no geometric-margin evidence.
        normalized=np.divide(scores,norms[None,:],out=np.zeros_like(scores,dtype=float),where=norms[None,:]>0)
        value=normalized.mean(axis=1)
    elif method=='late_learned':
        weights=np.asarray(weights)
        if weights.shape!=(scores.shape[1],) or np.any(weights<0):raise ValueError('Invalid vote weights')
        if weights.sum()==0:value=votes.mean(axis=1);fallback=True
        else:value=votes@(weights/weights.sum())
    else:raise ValueError('Unknown aggregation')
    prediction=(value>0).astype(np.int8)
    ties=value==0
    prediction[ties]=(scores[ties,tie_index]>=0).astype(np.int8)
    return prediction,value,{'ties':int(ties.sum()),'zero_weight_fallback':fallback}
