import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from pb.cpl import ColumnGenerationCPL
from pb.multiomics.data.dataset import MultiOmicsDataset
from pb.multiomics.data import MODALITIES
from pb.multiomics.artifacts.io import file_hash
from pb.multiomics.experiments.estimators import make_estimator
from pb.multiomics.experiments.single import fold_worker
from pb.multiomics.experiments.preselection import run_fold
from pb.multiomics.experiments.verification.single import verify_fold as verify_full
from pb.multiomics.experiments.verification.preselection import verify_fold as verify_selected
from dataset_fixtures import write_metadata


def make_cohort(root):
    data=root/'data';data.mkdir();qc=root/'qc';qc.mkdir()
    rng=np.random.default_rng(91);y=np.tile([0,1],20);np.save(data/'labels.npy',y)
    for m in MODALITIES:
        matrix=rng.normal(size=(8,40));matrix[:3]+=(2*y-1)*1.4
        np.save(data/f'{m}.npy',matrix)
    write_metadata(data)
    pool={m:np.arange(8,dtype=np.int32) for m in MODALITIES}
    np.savez_compressed(qc/'feature-indices.npz',**pool)
    return data,qc,pool


class DatasetTests(unittest.TestCase):
    def test_common_loader_preserves_identity_pool_order_and_memory_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,qc,pool=make_cohort(Path(tmp))
            dataset=MultiOmicsDataset.from_directory(data,qc)
            self.assertEqual(dataset.modalities,MODALITIES)
            self.assertEqual(dataset.n_patients,40)
            self.assertEqual(dataset.feature_counts,{m:8 for m in MODALITIES})
            self.assertIsInstance(dataset.matrices['methylation'],np.memmap)
            self.assertFalse(dataset.labels.flags.writeable)
            for m in MODALITIES:np.testing.assert_array_equal(dataset.feature_indices[m],pool[m])
            copy=dataset.with_labels(1-dataset.labels,transformation='software-test')
            np.testing.assert_array_equal(dataset.labels,1-copy.labels)
            self.assertEqual(dataset.patient_ids,copy.patient_ids)
            self.assertNotEqual(dataset.fingerprint,copy.fingerprint)
            self.assertIs(copy.matrices['mrna'],dataset.matrices['mrna'])

    def test_rejects_misaligned_patient_feature_and_pool_metadata(self):
        X={'rna':np.ones((3,4))};y=np.array([0,1,0,1]);ids=('a','b','c','d');features={'rna':('x','y','z')}
        for kwargs in [dict(patient_ids=('a','a','b','c')),dict(labels=y[:3]),
                       dict(feature_ids={'rna':('x','x','z')}),dict(feature_indices={'rna':np.array([0,3])}),
                       dict(groups=np.zeros(3))]:
            values=dict(matrices=X,labels=y,patient_ids=ids,feature_ids=features);values.update(kwargs)
            with self.assertRaises(ValueError):MultiOmicsDataset(**values)

    def test_loader_never_fabricates_missing_metadata_and_verifies_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,qc,_=make_cohort(Path(tmp))
            manifest=json.loads((data/'manifest.json').read_text())
            manifest['labels_sha256']=file_hash(data/'labels.npy')
            (data/'manifest.json').write_text(json.dumps(manifest))
            y=np.load(data/'labels.npy');np.save(data/'labels.npy',1-y)
            with self.assertRaisesRegex(ValueError,'Hash mismatch'):
                MultiOmicsDataset.from_directory(data,qc,verify_hashes=True)
            (data/'patient_ids.json').unlink()
            with self.assertRaises(FileNotFoundError):MultiOmicsDataset.from_directory(data,qc)


class SharedRunnerTests(unittest.TestCase):
    def test_estimator_objects_are_cloned_and_unsupported_solvers_rejected(self):
        model=ColumnGenerationCPL(C=7)
        copy=make_estimator(model)
        self.assertIsNot(model,copy);self.assertEqual(copy.C,7)
        self.assertIsInstance(make_estimator({'name':'logistic'}),LogisticRegression)
        with self.assertRaises(ValueError):make_estimator({'name':'logistic','parameters':{'solver':'saga'}})
        with self.assertRaises(ValueError):make_estimator({'name':'unknown'})

    def test_runner_uses_dataset_modalities_and_rejects_incorrect_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();qc=root/'qc';qc.mkdir()
            rng=np.random.default_rng(92);y=np.tile([0,1],15);np.save(data/'labels.npy',y)
            modalities={};pool={}
            for name in ['rna','protein']:
                X=rng.normal(size=(6,30));X[:3]+=(2*y-1)*1.2
                np.save(data/f'{name}.npy',X);pool[name]=np.arange(6)
                (data/f'{name}.features.json').write_text(json.dumps([f'{name}-{i}' for i in range(6)]))
                modalities[name]={'features':6}
            (data/'patient_ids.json').write_text(json.dumps([f'patient-{i}' for i in range(30)]))
            (data/'manifest.json').write_text(json.dumps({'modalities':modalities,'cohort_patients':30}))
            np.savez_compressed(qc/'feature-indices.npz',**pool)
            config={'qc_pool':str(qc),'seed':3,'inner_folds':2,'outer_folds':2,'C_grid':[16.],'C_vote':16.}
            full=root/'full';full.mkdir();(full/'config.json').write_text(json.dumps(config))
            with contextlib.redirect_stdout(io.StringIO()):
                fold_worker((str(data),str(full),config,0,np.arange(20),np.arange(20,30)))
                run_fold(data,full,root/'selected','variance',3,0)
            self.assertEqual(verify_full(full/'folds/outer_000',data,pool,config)['models_replayed'],9)
            checked=verify_selected(root/'selected/folds/outer_000',full,data,
                                    {'reference_config':config,'k_per_modality':3,'selector':'variance'})
            self.assertEqual(checked['models_replayed'],9)
            from pb.multiomics.experiments.runner import run_inner_cv
            from pb.multiomics.artifacts.resources import ResourceLog
            folder=root/'bad';folder.mkdir();logger=ResourceLog(folder)
            try:
                dataset=MultiOmicsDataset.from_directory(data,qc)
                with self.assertRaisesRegex(ValueError,'Outer patient leakage'):
                    run_inner_cv(dataset,np.arange(20),np.arange(19,30),[],[16.],folder,logger)
            finally:logger.close()

    def test_logistic_full_and_preselection_share_replay_and_isolate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,qc,pool=make_cohort(root)
            config={'qc_pool':str(qc),'seed':3,'inner_folds':2,'outer_folds':2,
                    'C_grid':[4.,16.],'C_vote':16.,'estimator':{'name':'logistic'}}
            full=root/'full';full.mkdir();(full/'config.json').write_text(json.dumps(config))
            train=np.arange(30);test=np.arange(30,40)
            with contextlib.redirect_stdout(io.StringIO()):
                fold_worker((str(data),str(full),config,0,train,test))
                run_fold(data,full,root/'selected','anova',3,0)
            result=json.loads((full/'folds/outer_000/result.json').read_text())
            self.assertTrue(result['all_models_certified'])
            self.assertNotIn('base_CPL_fits',result)
            checked=verify_full(full/'folds/outer_000',data,pool,config)
            self.assertEqual(checked['models_replayed'],20)
            selected=verify_selected(root/'selected/folds/outer_000',full,data,
                                    {'reference_config':config,'k_per_modality':3,'selector':'anova'})
            self.assertGreaterEqual(selected['models_replayed'],20)
            # A completed fold may not be reused by another model or selection.
            wrong={**config,'estimator':{'name':'cpl'}}
            with self.assertRaises(ValueError):fold_worker((str(data),str(full),wrong,0,train,test))
            with self.assertRaises(ValueError):run_fold(data,full,root/'selected','variance',3,0)
            # Changing held-out labels does not affect training or C selection.
            y=np.load(data/'labels.npy');y[test]=1-y[test];np.save(data/'labels.npy',y)
            with self.assertRaises(ValueError):fold_worker((str(data),str(full),config,0,train,test))
            with self.assertRaises(ValueError):run_fold(data,full,root/'selected','anova',3,0)
            changed=root/'changed'
            with contextlib.redirect_stdout(io.StringIO()):fold_worker((str(data),str(changed),config,0,train,test))
            a=json.loads((full/'folds/outer_000/selection.json').read_text())
            b=json.loads((changed/'folds/outer_000/selection.json').read_text())
            self.assertEqual(a,b)
            with np.load(full/'folds/outer_000/test_predictions.npz') as a,np.load(changed/'folds/outer_000/test_predictions.npz') as b:
                for name in a.files:
                    if name!='y':np.testing.assert_array_equal(a[name],b[name])

if __name__=='__main__':unittest.main()
