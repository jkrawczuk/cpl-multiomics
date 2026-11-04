import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pb.cpl.linprog import LinprogCPL, build_constraints


class SparseLPTests(unittest.TestCase):
    def test_same_objective_constraints_and_bounds_as_dense(self):
        from scipy.optimize import linprog
        rng = np.random.default_rng(34)
        X = rng.normal(size=(12,7))
        y = np.tile([0,1],6)
        captured = {}
        def dense_solver(c, **kwargs):
            captured.update(c=c, **kwargs)
            return linprog(c, **kwargs)
        with patch('pb.cpl.linprog.linprog', side_effect=dense_solver):
            LinprogCPL(storage="dense", C=16).fit(X,y)
        other={}
        def sparse_solver(c,**kwargs):
            other.update(c=c,**kwargs)
            return linprog(c,**kwargs)
        with patch('pb.cpl.linprog.linprog',side_effect=sparse_solver):
            LinprogCPL(C=16).fit(X,y)
        A,rhs=other['A_ub'],other['b_ub']
        # Row order differs only by a permutation of the absolute-value blocks.
        dense_rows = sorted((tuple(row),b) for row,b in zip(captured['A_ub'],captured['b_ub']))
        sparse_rows = sorted((tuple(row),b) for row,b in zip(A.toarray(),rhs))
        self.assertEqual(dense_rows, sparse_rows)
        assert_array_equal(other['c'],captured['c'])
        self.assertEqual(other['bounds'],captured['bounds'])

    def test_optimum_and_feasibility_including_degenerate_features(self):
        rng = np.random.default_rng(51)
        for degenerate in (False, True):
            X = rng.normal(size=(40,18))
            if degenerate:
                X[:,1] = X[:,0]
                X[:,2] = 0
            y = np.array([0]*10+[1]*30)
            X[:,:5] += (2*y[:,None]-1)*.5
            for mode in ('balanced','uniform'):
                for C in (4,16,64):
                    dense = LinprogCPL(storage="dense", C=C,class_weight_mode=mode).fit(X,y)
                    sparse = LinprogCPL(C=C,class_weight_mode=mode).fit(X,y)
                    assert_allclose(sparse.objective_, dense.objective_, atol=1e-8, rtol=1e-8)
                    self.assertLess(sparse.max_constraint_violation_, 1e-7)
                    self.assertLessEqual(np.max(np.abs(sparse.w_)-sparse.u_),1e-7)


if __name__=='__main__':unittest.main()
