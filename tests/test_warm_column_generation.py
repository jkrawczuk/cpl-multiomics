import copy
import pickle
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone, is_classifier

from pb.cpl import ColumnGenerationCPL, LinprogCPL, WarmStartColumnGenerationCPL
from pb.cpl._highs_warm import _WarmHighsLP
from pb.multiomics.experiments.estimators import make_estimator, check_fitted, estimator_signature


class WarmColumnGenerationTests(unittest.TestCase):
    def data(self, seed=19):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(32, 28))
        y = np.array([0]*12+[1]*20)
        X[:, :4] += (2*y[:, None]-1)*.7
        return X, y

    def test_full_lp_parity_and_independent_certificate(self):
        for seed in (19, 27):
            X, y = self.data(seed)
            for mode in ('balanced', 'uniform'):
                for C in (1, 4, 16, 64):
                    with self.subTest(seed=seed, mode=mode, C=C):
                        full = LinprogCPL(C=C, class_weight_mode=mode).fit(X, y)
                        warm = WarmStartColumnGenerationCPL(C=C, class_weight_mode=mode, batch_size=3).fit(X, y)
                        assert_allclose(warm.objective_, full.objective_, atol=1e-7, rtol=1e-8)
                        self.assertTrue(warm.certified_)
                        self.assertEqual(warm.certificate_['full_feature_count'], X.shape[1])
                        self.assertEqual(len(warm.lp_history_), warm.n_iter_)
                        self.assertFalse(warm.lp_history_[0]['basis_reused'])
                        self.assertTrue(all(r['basis_reused'] for r in warm.lp_history_[1:]))
                        check_fitted(warm, X, y, warm.decision_function(X))

    def test_degenerate_columns_custom_weights_and_labels(self):
        X, y = self.data()
        X[:, 1] = X[:, 0]
        X[:, 2] = 0
        weights = np.linspace(0, 2, len(y))
        labels = np.where(y, 'G3', 'G2')
        full = LinprogCPL(C=4).fit(X, labels, sample_weight=weights)
        warm = WarmStartColumnGenerationCPL(C=4, batch_size=2).fit(X, labels, sample_weight=weights)
        assert_allclose(warm.objective_, full.objective_, atol=1e-7)
        assert_array_equal(warm.sample_weight_, weights)
        self.assertTrue(is_classifier(warm))
        assert_array_equal(warm.predict(X), warm.classes_[(warm.decision_function(X)>=0).astype(int)])

    def test_clone_pickle_and_fresh_solver_on_refit(self):
        X, y = self.data()
        model = WarmStartColumnGenerationCPL(C=16, batch_size=2)
        self.assertEqual(clone(model).get_params(), model.get_params())
        model.fit(X, y)
        reference = model.decision_function(X).copy()
        restored = pickle.loads(pickle.dumps(model))
        assert_array_equal(restored.decision_function(X), reference)
        model.fit(X, y)
        self.assertFalse(model.lp_history_[0]['basis_reused'])
        assert_allclose(model.decision_function(X), reference, atol=1e-10)
        with self.assertRaises(ValueError): model.fit(X, np.zeros(len(y)))
        self.assertFalse(hasattr(model, 'coef_'))

    def test_limits_and_invalid_parameters_do_not_return_model(self):
        X, y = self.data()
        for parameters in ({'threads':0}, {'threads':True}, {'threads':1.5}, {'batch_size':0}, {'time_limit':0}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                WarmStartColumnGenerationCPL(**parameters).fit(X, y)
        limited = WarmStartColumnGenerationCPL(C=64, max_rounds=1, batch_size=1)
        with self.assertRaisesRegex(RuntimeError, 'no certified optimum'):
            limited.fit(X, y)
        self.assertFalse(limited.certified_)
        self.assertFalse(hasattr(limited, 'coef_'))

    def test_polishing_keeps_global_acceptance_tolerances(self):
        X = np.array([[-2.], [-1.], [1.], [2.]])
        y = np.array([0, 0, 1, 1])
        original = _WarmHighsLP.__call__
        calls = []
        def noisy(solver, *args, **kwargs):
            calls.append(kwargs['method'])
            result = original(solver, *args, **kwargs)
            if len(calls)==2:
                result = copy.deepcopy(result)
                result.ineqlin.marginals *= 1+5e-8
            return result
        with patch.object(_WarmHighsLP, '__call__', noisy):
            model = WarmStartColumnGenerationCPL(C=16, batch_size=1).fit(X, y)
        self.assertTrue(model.certified_)
        self.assertEqual(calls[-1], 'highs-ipm')
        self.assertTrue(model.certificate_['numerical_polishing'])
        self.assertFalse(model.lp_history_[-1]['basis_reused'])
        self.assertLessEqual(model.certificate_['relative_gap'], 1e-8)

    def test_small_column_coefficients_warn_but_still_require_certificate(self):
        X = np.array([[-2.], [-1.], [1.], [1e-10]])
        y = np.array([0, 0, 1, 1])
        warm = WarmStartColumnGenerationCPL(C=16, batch_size=1).fit(X, y)
        full = LinprogCPL(C=16).fit(X, y)
        self.assertTrue(any(r['column_add_warning'] for r in warm.lp_history_))
        self.assertTrue(warm.certified_)
        assert_allclose(warm.objective_, full.objective_, atol=1e-8)
        check_fitted(warm, X, y, warm.decision_function(X))

    def test_runner_opt_in_and_cold_default(self):
        warm = make_estimator({'name':'cpl-warm'})
        self.assertIsInstance(warm, WarmStartColumnGenerationCPL)
        self.assertEqual(warm.batch_size, 32)
        self.assertIs(type(make_estimator()), ColumnGenerationCPL)
        self.assertIs(type(make_estimator({'name':'cpl'})), ColumnGenerationCPL)
        self.assertEqual(estimator_signature({'name':'cpl-warm'})['parameters']['batch_size'],32)
        X, y = self.data()
        warm.fit(X, y)
        check_fitted(warm, X, y, warm.decision_function(X))


if __name__ == '__main__':
    unittest.main()
