import types
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pb.cpl import LinprogCPL, ColumnGenerationCPL, PrimalCPL, WarmStartColumnGenerationCPL


def models():
    return [LinprogCPL(C=16, storage='dense'), LinprogCPL(C=16), ColumnGenerationCPL(C=16), WarmStartColumnGenerationCPL(C=16)]


class ClassifierAPITests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(51)
        self.X=rng.normal(size=(40,8))
        self.y=np.tile([0,1],20)
        self.X[:,:4]+=(2*self.y[:,None]-1)*1.5

    def test_clone_labels_attributes_and_signed_decision(self):
        labels=np.where(self.y,'grade-III','grade-II')
        for model in models():
            with self.subTest(model=type(model).__name__,params=model.get_params()):
                self.assertTrue(is_classifier(model))
                self.assertEqual(clone(model).get_params(),model.get_params())
                with self.assertRaises(NotFittedError):model.predict(self.X)
                self.assertIs(model.fit(self.X,labels),model)
                self.assertEqual(model.coef_.shape,(1,8))
                self.assertEqual(model.intercept_.shape,(1,))
                self.assertEqual(model.n_features_in_,8)
                scores=model.decision_function(self.X)
                np.testing.assert_array_equal(model.predict(self.X),model.classes_[(scores>=0).astype(int)])
                self.assertTrue(model.certified_)
                self.assertGreater(model.score(self.X,labels),.8)
                with self.assertRaises(ValueError):model.predict(self.X[:,:7])

    def test_pipeline_and_grid_search(self):
        for model in models():
            pipeline=make_pipeline(StandardScaler(),model)
            name=list(pipeline.named_steps)[-1]
            search=GridSearchCV(pipeline,{f'{name}__C':[4,16]},scoring='balanced_accuracy',cv=2)
            search.fit(self.X,self.y)
            self.assertEqual(search.predict(self.X).shape,(40,))
            self.assertTrue(search.best_estimator_[-1].certified_)

    def test_failed_refit_clears_old_classifier(self):
        for model in models():
            model.fit(self.X,self.y)
            with self.assertRaises(ValueError):model.fit(self.X,np.zeros(len(self.y)))
            with self.assertRaises(NotFittedError):model.predict(self.X)

    def test_custom_weights_keep_the_published_objective(self):
        weights=np.linspace(0.,2.,len(self.y))
        values=[]
        for model in models():
            model.fit(self.X,self.y,sample_weight=weights)
            np.testing.assert_array_equal(model.sample_weight_,weights)
            yp=2*self.y-1
            objective=np.abs(model.coef_).sum()+16*weights@np.maximum(0,1-yp*model.decision_function(self.X))
            np.testing.assert_allclose(model.objective_,objective,atol=1e-8)
            values.append(objective)
        np.testing.assert_allclose(values,values[0],atol=1e-7)

    def test_direct_parity_with_historical_source_without_importing_layers(self):
        repo=Path(os.environ.get('CPL_SOURCE_REPO',str(Path(__file__).resolve().parents[2]/'complex-layers-paper')))
        path=repo/'src/edu/but/cpl/cpl_lp.py'
        if not path.exists():self.skipTest('Historical source checkout not available')
        original=types.ModuleType('historical_cpl_reference')
        exec(compile(path.read_text(),str(path),'exec'),original.__dict__)
        for C in [4,16,64]:
            for mode in ['uniform','balanced']:
                reference=original.CPL_LP(C=C,class_weight_mode=mode).fit(self.X,self.y)
                for model in [LinprogCPL(C=C,storage='dense',class_weight_mode=mode),
                              ColumnGenerationCPL(C=C,class_weight_mode=mode)]:
                    model.fit(self.X,self.y)
                    np.testing.assert_allclose(model.objective_,reference.F,atol=1e-7,rtol=1e-8)


class PrimalAPITests(unittest.TestCase):
    def test_optional_library_does_not_load_on_import_or_clone(self):
        model=PrimalCPL(library_path='/nonexistent/cpl-primal-library')
        self.assertTrue(is_classifier(model))
        self.assertEqual(clone(model).get_params(),model.get_params())
        with self.assertRaises(ImportError):model.fit([[-1.],[1.]],[0,1])
        with self.assertRaises(NotFittedError):model.predict([[1.]])

    def test_nonfinite_output_is_rejected_and_failed_refit_clears_state(self):
        X=np.array([[-2.],[-1.],[1.],[2.]])
        y=np.array([0,0,1,1])
        good=(np.array([[1.]]),np.zeros(1),np.ones(1),np.zeros(1))
        bad=(np.array([[np.nan]]),np.zeros(1),np.ones(1),np.zeros(1))
        with tempfile.NamedTemporaryFile() as library:
            model=PrimalCPL(C=16,library_path=library.name)
            with patch('pb.cpl.primal._run_native',return_value=good):model.fit(X,y)
            self.assertTrue(model.certified_)
            with patch('pb.cpl.primal._run_native',return_value=bad):
                with self.assertRaisesRegex(RuntimeError,'nonfinite'):model.fit(X,y)
            self.assertFalse(model.certified_)
            with self.assertRaises(NotFittedError):model.predict(X)

    def test_finite_suboptimal_path_is_rejected(self):
        with tempfile.NamedTemporaryFile() as library:
            model=PrimalCPL(C=16,library_path=library.name)
            path=(np.zeros((1,1)),np.zeros(1),np.zeros(1),np.ones(1))
            with patch('pb.cpl.primal._run_native',return_value=path):
                with self.assertRaisesRegex(RuntimeError,'no certified C optimum'):
                    model.fit([[-2.],[-1.],[1.],[2.]],[0,0,1,1])
            with self.assertRaises(NotFittedError):model.predict([[1.]])

    def test_real_native_small_problem_and_global_certificate(self):
        library=Path('/private/tmp/cpl-primal-full-build/libpsm-weighted.dylib')
        if not library.exists():self.skipTest('Optional PRIMAL native library not built')
        rng=np.random.default_rng(20261031)
        X=rng.normal(size=(16,12));y=np.r_[np.zeros(8),np.ones(8)]
        model=PrimalCPL(C=16,library_path=str(library),max_iter=3000).fit(X,y)
        reference=LinprogCPL(C=16).fit(X,y)
        np.testing.assert_allclose(model.objective_,reference.objective_,atol=1e-7)
        self.assertTrue(model.certified_)
        self.assertLessEqual(model.certificate_['relative_gap'],1e-8)


if __name__=='__main__':unittest.main()
