"""CPL solved by exact column generation with a full-feature dual certificate.

No stochastic initialization or feature screening. Every feature is priced in
every round; a restricted LP is solved to optimality, and termination requires
global dual feasibility and a primal-dual gap within explicit tolerances.
"""
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ._base import _BaseCPL, correlations, normalized_weights


class ColumnGenerationCPL(_BaseCPL):
    def __init__(self,C=1.,class_weight_mode='balanced',batch_size=32,
                 pricing_tolerance=1e-8,gap_tolerance=1e-8,max_rounds=1000,time_limit=None):
        super().__init__(C=C,class_weight_mode=class_weight_mode)
        self.batch_size=batch_size
        self.pricing_tolerance=pricing_tolerance
        self.gap_tolerance=gap_tolerance
        self.max_rounds=max_rounds
        self.time_limit=time_limit

    def _create_lp_solver(self):
        """Create a per-fit LP solver; default keeps the original SciPy path."""
        return linprog

    def fit(self,X,y,sample_weight=None):
        started=time.perf_counter()
        X,y_pm,weights=self._prepare_fit(X,y,sample_weight)
        self.certified_=False
        if (not isinstance(self.batch_size, (int,np.integer)) or self.batch_size<1
            or not isinstance(self.max_rounds, (int,np.integer)) or self.max_rounds<1
            or not np.isfinite(self.pricing_tolerance) or self.pricing_tolerance<=0
            or not np.isfinite(self.gap_tolerance) or self.gap_tolerance<=0):
            raise ValueError('Invalid optimization parameters')
        if self.time_limit is not None and (not np.isfinite(self.time_limit) or self.time_limit<=0):
            raise ValueError('time_limit must be positive and finite')
        solve_lp=self._create_lp_solver()
        m,p=X.shape
        cap=self.C*weights
        active=[]
        active_mask=np.zeros(p,dtype=bool)
        self.history_=[]
        numerical_polishing=False
        for iteration in range(self.max_rounds):
            q=len(active)
            Z=y_pm[:,None]*X[:,active]
            A=sparse.hstack([-sparse.csc_matrix(Z),sparse.csc_matrix(Z),
                             sparse.csc_matrix(-y_pm[:,None]),-sparse.eye(m,format='csc')],format='csc')
            objective=np.concatenate([np.ones(2*q),[0.],cap])
            bounds=[(0,None)]*(2*q)+[(None,None)]+[(0,None)]*m
            tolerance=1e-10 if numerical_polishing else 1e-9
            options={'dual_feasibility_tolerance':tolerance,'primal_feasibility_tolerance':tolerance}
            if numerical_polishing:
                options['presolve']=False
                options['ipm_optimality_tolerance']=1e-12
            if self.time_limit is not None:
                remaining=self.time_limit-(time.perf_counter()-started)
                if remaining<=0:raise RuntimeError('Column generation time limit: no certified optimum')
                options['time_limit']=remaining
            result=solve_lp(objective,A_ub=A,b_ub=-np.ones(m),bounds=bounds,
                           method='highs-ipm' if numerical_polishing else 'highs-ds',options=options)
            if not result.success:
                raise RuntimeError('Restricted LP failed; no certified optimum: '+result.message)
            w=np.zeros(p)
            w[active]=result.x[:q]-result.x[q:2*q]
            b=float(result.x[2*q])
            scores=X@w+b
            hinge=np.maximum(0,1-y_pm*scores)
            primal=float(np.abs(w).sum()+cap@hinge)
            raw_dual=-np.asarray(result.ineqlin.marginals)
            pricing=correlations(X,y_pm*raw_dual)
            # Conservative feasible dual: clip to boxes, balance class masses
            # for the free intercept, then rescale using ALL feature constraints.
            dual=np.clip(raw_dual,0,cap)
            positive=y_pm>0
            pos_sum=float(dual[positive].sum());neg_sum=float(dual[~positive].sum())
            if pos_sum>neg_sum:dual[positive]*=neg_sum/pos_sum
            elif neg_sum>pos_sum:dual[~positive]*=pos_sum/neg_sum
            dual_correlations=correlations(X,y_pm*dual)
            scale=max(1.,float(np.abs(dual_correlations).max(initial=0)))*(1.+1e-12)
            dual/=scale
            dual_correlations/=scale
            lower=float(dual.sum())
            gap=primal-lower
            max_pricing=float(np.abs(pricing).max(initial=0))
            violations=np.flatnonzero((~active_mask)&(np.abs(pricing)>1+self.pricing_tolerance))
            self.history_.append({'round':iteration+1,'active_columns':q,'numerical_polishing':numerical_polishing,
                                  'primal':primal,'dual_lower_bound':lower,'gap':gap,
                                  'max_abs_raw_dual_correlation':max_pricing,
                                  'violating_omitted_columns':len(violations),
                                  'elapsed_seconds':time.perf_counter()-started})
            gap_limit=self.gap_tolerance*max(1.,abs(primal))
            if not len(violations) and max_pricing<=1+self.pricing_tolerance and -gap_limit<=gap<=gap_limit:
                if abs(y_pm@dual)>1e-8 or np.any(dual<0) or np.any(dual>cap+1e-12):
                    raise RuntimeError('Dual feasibility validation failed')
                self._finish_fit(X,y_pm,weights,w,b,iteration+1)
                self.dual_=dual;self.active_features_=np.array(active,dtype=int)
                self.certificate_={'primal_objective':primal,'dual_lower_bound':lower,
                                   'absolute_gap':gap,'relative_gap':gap/max(1.,abs(primal)),
                                   'max_abs_dual_correlation':float(np.abs(dual_correlations).max(initial=0)),
                                   'intercept_dual_residual':float(abs(y_pm@dual)),
                                   'dual_box_violation':float(max(np.maximum(-dual,0).max(initial=0),np.maximum(dual-cap,0).max(initial=0))),
                                   'pricing_tolerance':self.pricing_tolerance,
                                   'gap_tolerance':self.gap_tolerance,'full_feature_count':p,
                                   'active_feature_count':q,'rounds':iteration+1,
                                   'all_features_checked':True,'numerical_polishing':numerical_polishing,
                                   'polishing_method':'highs-ipm' if numerical_polishing else None}
                self.certified_=True
                return self
            if not len(violations):
                if not numerical_polishing:
                    numerical_polishing=True
                    continue  # same mathematical LP, tighter solve; acceptance tolerances unchanged
                raise RuntimeError('No improving columns, but global certificate failed after polishing')
            ranked=violations[np.lexsort((violations,-np.abs(pricing[violations])))]
            additions=ranked[:self.batch_size]
            active.extend(additions.tolist())
            active_mask[additions]=True
        raise RuntimeError('Column generation round limit: no certified optimum')
