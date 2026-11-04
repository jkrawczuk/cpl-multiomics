import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pb.cpl import ColumnGenerationCPL
from pb.multiomics.preprocessing.selection import OmicsFeatureSelector
from pb.multiomics.preprocessing.scaling import scale_omics
from pb.multiomics.experiments.splits import inner_splits, outer_splits, patient_groups
from pb.multiomics.artifacts.io import file_hash, save_json


class SelectorTests(unittest.TestCase):
    def test_pipeline_support_and_cloning(self):
        rng=np.random.default_rng(82);y=np.tile([0,1],20)
        X=rng.normal(size=(40,8));X[:,:3]+=(2*y[:,None]-1)*1.5
        for method in ['variance','anova']:
            selector=OmicsFeatureSelector(k=3,method=method)
            self.assertEqual(clone(selector).get_params(),selector.get_params())
            with self.assertRaises(NotFittedError):selector.get_support()
            pipeline=make_pipeline(selector,StandardScaler(),ColumnGenerationCPL(C=16))
            pipeline.fit(X,np.where(y,'case','control'))
            self.assertEqual(selector.get_support().sum(),3)
            self.assertEqual(selector.transform(X).shape,(40,3))
            self.assertGreater(pipeline.score(X,np.where(y,'case','control')),.8)

    def test_matrix_mode_matches_regular_fit_without_using_heldout_rows(self):
        rng=np.random.default_rng(83);X=rng.normal(size=(40,12));train=np.arange(30)
        y=np.tile([0,1],15);pool=np.array([1,3,4,6,8,10])
        for method in ['variance','anova']:
            a=OmicsFeatureSelector(k=3,method=method).fit(X[train][:,pool],y)
            b=OmicsFeatureSelector(k=3,method=method).fit_from_matrix(X.T,pool,train,y)
            np.testing.assert_allclose(a.scores_,b.eligible_scores_,atol=0)
            np.testing.assert_array_equal(np.sort(pool[a.get_support(indices=True)]),b.get_support(indices=True))
            changed=X.copy();changed[30:]=np.nan
            c=OmicsFeatureSelector(k=3,method=method).fit_from_matrix(changed.T,pool,train,y)
            np.testing.assert_array_equal(c.get_support(),b.get_support())
            np.testing.assert_allclose(c.eligible_scores_,b.eligible_scores_,atol=0)

    def test_source_index_ties_cap_and_failed_refit(self):
        X=np.zeros((4,12));pool=np.array([3,1,2,0]);train=np.arange(10)
        selector=OmicsFeatureSelector(k=2,method='variance').fit_from_matrix(X,pool,train)
        np.testing.assert_array_equal(selector.get_support(indices=True),[0,1])
        selector.set_params(k=100).fit_from_matrix(X,pool,train)
        self.assertEqual(selector.get_support().sum(),4)
        selector.set_params(method='anova')
        with self.assertRaises(ValueError):selector.fit_from_matrix(X,pool,train)
        with self.assertRaises(NotFittedError):selector.get_support()
        with self.assertRaises(ValueError):OmicsFeatureSelector(k=0).fit(X.T)


class ScalingAndSplitTests(unittest.TestCase):
    def test_scaling_preserves_training_constant_and_heldout_independence(self):
        rng=np.random.default_rng(84);modalities=('mrna','methylation','mirna')
        matrices={m:rng.normal(size=(5,12)) for m in modalities}
        matrices['mrna'][0,:8]=3
        pool={m:np.arange(5) for m in modalities};train=np.arange(8);test=np.arange(8,12)
        a=scale_omics(matrices,pool,train,test)
        altered={m:X.copy() for m,X in matrices.items()}
        for X in altered.values():X[:,8:]+=1e6
        b=scale_omics(altered,pool,train,test)
        np.testing.assert_array_equal(a.means,b.means)
        np.testing.assert_array_equal(a.scales,b.scales)
        np.testing.assert_array_equal(a.X_train,b.X_train)
        self.assertEqual(a.scales[0],1.)
        self.assertEqual(a.X_train.shape,(8,15))
        self.assertEqual(scale_omics(matrices,pool,train,np.array([],dtype=int)).X_test.shape,(0,15))

    def test_group_and_stratified_partitions_are_reproducible(self):
        y=np.tile([0,1],20);ids=[f'TCGA-{i//4:02d}-{i:04d}' for i in range(40)]
        config={'seed':20261025,'inner_folds':2,'outer_folds':2,'outer_repeats':2}
        a=outer_splits(y,config);b=outer_splits(y,config)
        for left,right in zip(a,b):
            np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])
        config['group_mode']='tissue_source_site';config['outer_repeats']=1
        groups=patient_groups(config,ids)
        for train,test in outer_splits(y,config,groups):
            self.assertFalse(set(groups[train])&set(groups[test]))
            for fit,valid in inner_splits(train,y,config,0,groups):
                self.assertFalse(set(groups[train[fit]])&set(groups[train[valid]]))

    def test_artifact_hash_and_failed_json_write_preserve_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.json';save_json(path,{'status':'complete'})
            original=path.read_bytes();self.assertEqual(file_hash(path),hashlib.sha256(original).hexdigest())
            with self.assertRaises(ValueError):save_json(path,{'value':float('nan')})
            self.assertEqual(path.read_bytes(),original)

if __name__=='__main__':unittest.main()
