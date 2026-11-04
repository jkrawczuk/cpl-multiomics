import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataset_fixtures import write_metadata
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from sklearn.feature_selection import f_classif
from pb.multiomics.preprocessing.selection import rank_features,selected_indices
from pb.multiomics.experiments.preselection import run_fold
from pb.multiomics.experiments.single import fold_worker


class PreselectionTests(unittest.TestCase):
    def test_scores_match_independent_ANOVA_and_variance(self):
        rng=np.random.default_rng(71);X=rng.normal(size=(37,19));y=np.array([0]*15+[1]*22)
        X[:15,:4]+=2
        for method in ('variance','anova'):
            score,order=rank_features(X.T,np.arange(X.shape[1]),np.arange(len(y)),y,method,chunk_size=5)
            expected=X.var(axis=0) if method=='variance' else f_classif(X,y)[0]
            assert_allclose(score,expected,atol=1e-11,rtol=1e-10)
            assert_array_equal(order,np.lexsort((np.arange(X.shape[1]),-expected)))

    def test_selection_ignores_heldout_values_and_labels_and_handles_ties(self):
        rng=np.random.default_rng(72);matrix=rng.normal(size=(20,40));train=np.arange(30);y=np.tile([0,1],15)
        for method in ('variance','anova'):
            before=rank_features(matrix,np.arange(20),train,y,method)
            changed=matrix.copy();changed[:,30:]+=1e6
            after=rank_features(changed,np.arange(20),train,y,method)
            assert_allclose(before[0],after[0],atol=0);assert_array_equal(before[1],after[1])
        score,order=rank_features(np.zeros((4,30)),np.array([3,1,2,0]),train,y,'variance')
        assert_array_equal(selected_indices(np.array([3,1,2,0]),order,2),[0,1])
        assert_array_equal(selected_indices(np.array([3,1,2,0]),order,100),[0,1,2,3])
        with self.assertRaises(ValueError):rank_features(matrix,np.arange(20),train,np.tile([0,1],20),'anova')

    def test_paired_pipeline_same_splits_and_full_objective_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();qc=root/'qc';qc.mkdir();ref=root/'reference'
            rng=np.random.default_rng(73);y=np.tile([0,1],20);np.save(data/'labels.npy',y)
            for m in ('mrna','methylation','mirna'):
                X=rng.normal(size=(8,40));X[:3]+=(2*y-1)*1.4;np.save(data/f'{m}.npy',X)
            pool={m:np.arange(8) for m in ('mrna','methylation','mirna')}
            np.savez_compressed(qc/'feature-indices.npz',**pool)
            write_metadata(data)
            config={'qc_pool':str(qc),'seed':3,'inner_folds':2,'outer_folds':2,'C_grid':[4.,16.],'C_vote':16.}
            ref.mkdir();(ref/'config.json').write_text(json.dumps(config))
            with contextlib.redirect_stdout(io.StringIO()):
                fold_worker((str(data),str(ref),config,0,np.arange(30),np.arange(30,40)))
                run_fold(data,ref,root/'filtered','anova',3,0)
            folder=root/'filtered/folds/outer_000';r=json.loads((folder/'result.json').read_text())
            self.assertEqual(r['input_features_by_modality'],{m:3 for m in pool})
            self.assertEqual([a['input_features'] for a in r['rows']],[3,3,3,9])
            for row in r['fixed_C_rows']:
                self.assertLessEqual(row['full_training_objective'],row['selected_training_objective']+1e-7)
            self.assertTrue(r['all_CPL_certified'])
            from pb.multiomics.experiments.verification.preselection import verify_fold
            checked=verify_fold(folder,ref,data,{'reference_config':config,'k_per_modality':3,'selector':'anova'})
            self.assertEqual(checked['models_replayed'],r['base_CPL_fits'])
            self.assertEqual(json.loads((folder/'split.json').read_text()),json.loads((ref/'folds/outer_000/split.json').read_text()))
            selection=json.loads((folder/'selection.json').read_text())
            y[30:]=1-y[30:];np.save(data/'labels.npy',y)
            # The changed cohort needs its own full reference; stale references
            # must now fail instead of being silently reused.
            flipped_ref=root/'flipped-reference';flipped_ref.mkdir()
            (flipped_ref/'config.json').write_text(json.dumps(config))
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):run_fold(data,ref,root/'stale','anova',3,0)
                fold_worker((str(data),str(flipped_ref),config,0,np.arange(30),np.arange(30,40)))
                run_fold(data,flipped_ref,root/'flipped','anova',3,0)
            assert selection==json.loads((root/'flipped/folds/outer_000/selection.json').read_text())
            with np.load(folder/'test_predictions.npz') as a,np.load(root/'flipped/folds/outer_000/test_predictions.npz') as b:
                for name in a.files:
                    if name!='y':assert_allclose(a[name],b[name],atol=1e-10)

if __name__=='__main__':unittest.main()
