"""Explicit, cloneable linear classifiers and their numerical diagnostics."""
import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.linear_model import LogisticRegression
from pb.cpl import ColumnGenerationCPL, LinprogCPL, PrimalCPL, WarmStartColumnGenerationCPL
from pb.cpl._base import normalized_weights
from .logistic_diagnostics import logistic_certificate


def make_estimator(spec=None):
    """Accept a sklearn estimator or a JSON name/parameters description.

    Supported models have C, linear coefficients and an independently checkable
    objective. No stochastic-gradient solver or uncertified fallback is added.
    """
    if spec is None:
        model = ColumnGenerationCPL(C=1,class_weight_mode='balanced',batch_size=32,
                                    max_rounds=1000,time_limit=1800)
    elif isinstance(spec,dict):
        name = spec.get('name','cpl')
        parameters = dict(spec.get('parameters',{}))
        defaults = {'class_weight_mode':'balanced'}
        if name == 'cpl':
            model = ColumnGenerationCPL(**{**defaults,'batch_size':32,'max_rounds':1000,
                                           'time_limit':1800,**parameters})
        elif name == 'cpl-warm':
            model = WarmStartColumnGenerationCPL(**{**defaults,'batch_size':32,'max_rounds':1000,
                                                    'time_limit':1800,**parameters})
        elif name == 'linprog':
            model = LinprogCPL(**{**defaults,**parameters})
        elif name == 'primal':
            model = PrimalCPL(**{**defaults,**parameters})
        elif name == 'logistic':
            model = LogisticRegression(**{'penalty':'l1','solver':'liblinear','tol':1e-12,
                'max_iter':10000,'random_state':20261031,'fit_intercept':True,
                'intercept_scaling':1,**parameters})
        else:
            raise ValueError(f'Unknown estimator: {name}')
    else:
        model = clone(spec)
    if not is_classifier(model) or not isinstance(model,(ColumnGenerationCPL,LinprogCPL,PrimalCPL,LogisticRegression)):
        raise ValueError('Runner supports certified linear CPL or L1 LIBLINEAR logistic estimators')
    if isinstance(model,LogisticRegression):
        if (model.penalty!='l1' or model.solver!='liblinear' or not model.fit_intercept
            or model.intercept_scaling!=1 or model.class_weight is not None):
            raise ValueError('Logistic certificate requires L1/liblinear, penalized intercept scaling=1 and class_weight=None')
    return model


def estimator_signature(spec=None):
    model = make_estimator(spec)
    return {'class':type(model).__module__+'.'+type(model).__name__,
            'parameters':{k:(str(v) if hasattr(v,'__fspath__') else v)
                          for k,v in model.get_params(deep=False).items() if k!='C'}}


def is_cpl(model):
    return isinstance(model,(ColumnGenerationCPL,LinprogCPL,PrimalCPL))


def check_fitted(model,X,y,score):
    """Return a feasible dual witness and independent diagnostic record."""
    if not is_cpl(model):
        cap=model.C*normalized_weights(2*y-1.,'balanced')
        info,dual=logistic_certificate(X,y,model.coef_[0],float(model.intercept_[0]),cap,return_dual=True)
        if not info['certified_at_relative_gap_1e-8']:
            raise RuntimeError('Logistic fit failed independent relative-gap threshold 1e-8')
        return dual,info,{'relative_gap':info['relative_gap'],
                         'max_dual_correlation':info['feasible_max_abs_dual_correlation']}
    yp=2*y-1.;cap=model.C*model.sample_weight_
    primal=float(np.abs(model.coef_[0]).sum()+cap@np.maximum(0,1-yp*score))
    maximum=0.
    for start in range(0,X.shape[1],4096):
        maximum=max(maximum,float(np.abs(X[:,start:start+4096].T@(yp*model.dual_)).max(initial=0)))
    gap=(primal-model.dual_.sum())/max(1.,abs(primal))
    if maximum>1+1e-8 or abs(yp@model.dual_)>1e-8 or not -1e-8<=gap<=1e-8:
        raise RuntimeError('Independent CPL certificate check failed')
    if np.any(model.dual_<0) or np.any(model.dual_>cap+1e-12):
        raise RuntimeError('Independent dual box check failed')
    return model.dual_,model.certificate_,{'relative_gap':float(gap),'max_dual_correlation':maximum}
