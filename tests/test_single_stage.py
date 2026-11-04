import json
from pathlib import Path
import tempfile
import unittest
from dataset_fixtures import write_metadata
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from pb.multiomics.experiments.aggregation import aggregate,fit_vote_weights,signed_votes
from pb.multiomics.experiments.single import fold_worker
from pb.multiomics.preprocessing.scaling import scale_omics


class SingleStageTests(unittest.TestCase):
    def test_aggregation_normalization_ties_and_zero_direction(self):
        scores=np.array([[2.,-.5,-.5],[-2.,.5,.5],[0.,0.,0.]])
        pred,value,_=aggregate(scores,np.array([2.,1.,1.]),'late_margin',tie_index=1)
        assert_array_equal(pred,[0,1,1])
        pred2,value2,_=aggregate(scores*np.array([3.,5.,7.]),np.array([6.,5.,7.]),'late_margin',tie_index=1)
        assert_allclose(value,value2);assert_array_equal(pred,pred2)
        _,zero,_=aggregate(np.array([[1.,2.,3.]]),[0.,0.,0.],'late_margin')
        assert_allclose(zero,[0])
        a,_,d=aggregate(scores,[2,1,1],'late_learned',weights=np.zeros(3))
        b,_,_=aggregate(scores,[2,1,1],'late_majority')
        assert_array_equal(a,b);self.assertTrue(d['zero_weight_fallback'])

    def test_nonnegative_weight_LP_global_certificate(self):
        y=np.tile([0,1],12);good=2*y-1.;bad=-good
        votes=np.column_stack([good,bad,np.ones(len(y))])
        w,certificate,dual=fit_vote_weights(votes,y,C=16)
        self.assertTrue(np.all(w>=0));self.assertGreater(w[0],0)
        self.assertLessEqual(certificate['relative_gap'],1e-8)
        self.assertLessEqual(certificate['max_dual_correlation'],1+1e-8)
        assert_array_equal((votes@w>=0).astype(int),y)
        self.assertEqual(len(dual),len(y))

    def test_full_pool_scaling_uses_training_and_keeps_tiny_variance(self):
        rng=np.random.default_rng(12);matrices={m:rng.normal(size=(8,20)) for m in ('mrna','methylation','mirna')}
        for X in matrices.values():X[6]*=1e-14;X[7,:14]=1.
        indices={m:np.arange(8) for m in matrices}
        with tempfile.TemporaryDirectory() as tmp:
            split=scale_omics(matrices,indices,np.arange(14),np.arange(14,20))
            X,Xt,views=split.X_train,split.X_test,split.views
            self.assertEqual(X.shape,(14,24));self.assertEqual(Xt.shape,(6,24))
            assert_allclose(X[:,6].std(),1.,atol=1e-12)
            assert_allclose(X[:,7],0.,atol=1e-12)
            for raw in matrices.values():raw[:,14:]+=1000
            changed=scale_omics(matrices,indices,np.arange(14),np.arange(14,20)).X_train
            assert_allclose(X,changed,atol=0)

    def test_nested_OOF_weights_and_replay_independent_of_outer_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);processed=root/'data';processed.mkdir();qc=root/'qc';qc.mkdir()
            rng=np.random.default_rng(4);y=np.tile([0,1],20)
            np.save(processed/'labels.npy',y)
            for m in ('mrna','methylation','mirna'):
                raw=rng.normal(size=(8,40));raw[:4]+=(2*y-1)*1.2
                np.save(processed/f'{m}.npy',raw)
            np.savez_compressed(qc/'feature-indices.npz',**{m:np.arange(8) for m in ('mrna','methylation','mirna')})
            write_metadata(processed)
            config={'qc_pool':str(qc),'seed':3,'inner_folds':2,'outer_folds':2,
                    'C_grid':[4.,16.],'C_vote':16.}
            train=np.arange(30);test=np.arange(30,40)
            fold_worker((str(processed),str(root/'one'),config,0,train,test))
            folder=root/'one/folds/outer_000'
            selection=json.loads((folder/'selection.json').read_text())
            with np.load(folder/'oof.npz') as a:
                self.assertTrue(np.isfinite(a['scores']).all());assert_array_equal(a['train'],train)
                w,_,_=fit_vote_weights(signed_votes(a['scores']),y[train])
                assert_allclose(w,a['weights'])
            with np.load(folder/'outer_scaling.npz') as a:
                raw=np.concatenate([np.load(processed/f'{m}.npy').T for m in ('mrna','methylation','mirna')],axis=1)
                X=(raw[test]-a['means'])/a['scales']
            C=selection['selected_C']['early_all']
            with np.load(folder/f'outer_early_all_C{C:g}.npz') as a:
                actual=X[:,a['indices']]@a['coef']+a['intercept']
            with np.load(folder/'test_predictions.npz') as a:assert_allclose(actual,a['early_all_score'],atol=1e-10)
            from pb.multiomics.experiments.verification.single import verify_fold
            checked=verify_fold(folder,processed,{m:np.arange(8) for m in ('mrna','methylation','mirna')},config)
            self.assertEqual(checked['status'],'passed')
            self.assertEqual(checked['models_replayed'],20)
            y[test]=1-y[test];np.save(processed/'labels.npy',y)
            fold_worker((str(processed),str(root/'two'),config,0,train,test))
            second=json.loads((root/'two/folds/outer_000/selection.json').read_text())
            self.assertEqual(selection,second)
            with np.load(folder/'test_predictions.npz') as a,np.load(root/'two/folds/outer_000/test_predictions.npz') as b:
                for k in a.files:
                    if k not in ('y',):assert_allclose(a[k],b[k],atol=1e-10)
            result=json.loads((folder/'result.json').read_text())
            self.assertTrue(result['all_CPL_certified']);self.assertEqual(len(result['rows']),8)

if __name__=='__main__':unittest.main()
