import unittest
import numpy as np
from pb.multiomics.experiments.logistic_diagnostics import logistic_certificate


class LogisticCertificateTests(unittest.TestCase):
    def test_analytic_sparse_optimum(self):
        X=np.array([[-2.],[2.]])
        y=np.array([0,1]);cap=np.array([8.,8.])
        result=logistic_certificate(X,y,np.array([np.log(31)/2]),0.,cap)
        self.assertTrue(result['certified_at_relative_gap_1e-8'])
        self.assertLess(result['maximum_KKT_residual'],1e-12)

    def test_inaccurate_fit_is_not_certified(self):
        result=logistic_certificate(np.array([[-2.],[2.]]),np.array([0,1]),
                                    np.zeros(1),0.,np.array([8.,8.]))
        self.assertFalse(result['certified_at_relative_gap_1e-8'])
        self.assertGreater(result['relative_gap'],0.1)
        self.assertLessEqual(result['feasible_max_abs_dual_correlation'],1.)

    def test_penalized_intercept_constraint(self):
        # No informative columns; derivative at b=log(7/5) is exactly -1.
        cap=np.array([4.,8.]);y=np.array([0,1])
        result=logistic_certificate(np.zeros((2,1)),y,np.zeros(1),np.log(7/5),cap)
        self.assertTrue(result['certified_at_relative_gap_1e-8'])
        self.assertLess(result['maximum_KKT_residual'],1e-12)
