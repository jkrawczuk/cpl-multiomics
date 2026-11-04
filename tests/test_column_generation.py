import unittest
import numpy as np
from numpy.testing import assert_allclose

from pb.cpl import LinprogCPL
from pb.cpl.column_generation import ColumnGenerationCPL


class ColumnGenerationTests(unittest.TestCase):
    def test_matches_full_lp_with_certificate(self):
        for seed in range(4):
            rng=np.random.default_rng(seed)
            X=rng.normal(size=(30,24))
            y=np.array([0]*10+[1]*20)
            X[:,:5]+=(2*y[:,None]-1)*.6
            for mode in ('balanced','uniform'):
                for C in (1.,4.,16.,64.):
                    full=LinprogCPL(storage="dense", C=C,class_weight_mode=mode).fit(X,y)
                    cg=ColumnGenerationCPL(C=C,class_weight_mode=mode,batch_size=3).fit(X,y)
                    assert_allclose(cg.objective_,full.objective_,atol=1e-7,rtol=1e-8)
                    self.assertTrue(cg.certified_)
                    self.assertLessEqual(cg.certificate_['max_abs_dual_correlation'],1+1e-10)
                    self.assertLessEqual(cg.certificate_['relative_gap'],1e-8)
                    self.assertEqual(cg.certificate_['full_feature_count'],24)

    def test_custom_weights_degeneracy_and_free_intercept(self):
        rng=np.random.default_rng(89)
        X=rng.normal(size=(24,12))+3
        X[:,1]=X[:,0];X[:,2]=0
        y=np.array([-1.]*8+[1.]*16)
        weights=np.linspace(.1,2.,24);weights[0]=0
        full=LinprogCPL(storage="dense", C=4).fit(X,y,sample_weight=weights)
        cg=ColumnGenerationCPL(C=4,batch_size=2).fit(X,y,sample_weight=weights)
        assert_allclose(cg.objective_,full.objective_,atol=1e-7)
        self.assertLess(cg.certificate_['intercept_dual_residual'],1e-10)

    def test_limit_does_not_return_uncertified_model(self):
        X=np.array([[-2.,-1.],[-1.,-2.],[1.,2.],[2.,1.]])
        cg=ColumnGenerationCPL(C=64,max_rounds=1,batch_size=1)
        with self.assertRaisesRegex(RuntimeError,'no certified optimum'):
            cg.fit(X,[0,0,1,1])
        self.assertFalse(cg.certified_)

    def test_numerical_polishing_keeps_acceptance_tolerance(self):
        from unittest.mock import patch
        from scipy.optimize import linprog
        import copy
        X=np.array([[-2.],[-1.],[1.],[2.]])
        y=np.array([0,0,1,1]);calls=[]
        def noisy_solver(*args,**kwargs):
            calls.append(dict(kwargs['options']))
            result=linprog(*args,**kwargs)
            if len(calls)==2:
                result=copy.deepcopy(result)
                result.ineqlin.marginals*=1+5e-8
            return result
        with patch('pb.cpl.column_generation.linprog',side_effect=noisy_solver):
            model=ColumnGenerationCPL(C=16,batch_size=1).fit(X,y)
        self.assertTrue(model.certified_)
        self.assertTrue(model.certificate_['numerical_polishing'])
        self.assertEqual(calls[-1]['dual_feasibility_tolerance'],1e-10)
        self.assertFalse(calls[-1]['presolve'])
        self.assertEqual(calls[-1]['ipm_optimality_tolerance'],1e-12)
        self.assertLessEqual(model.certificate_['relative_gap'],1e-8)


if __name__=='__main__':unittest.main()
