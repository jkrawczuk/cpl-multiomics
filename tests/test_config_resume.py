"""Resume entry points must validate completed folds before skipping them."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset_fixtures import write_metadata
from pb.multiomics.artifacts.io import file_hash, save_json
from pb.multiomics.data import MODALITIES
from pb.multiomics.experiments.config import ExperimentConfig
from pb.multiomics.experiments.single import run, fold_worker
from pb.multiomics.experiments.preselection import run_case, run_fold
from pb.multiomics.experiments.splits import outer_splits


def settings(qc="qc"):
    return {"qc_pool": str(qc), "seed": 3, "inner_folds": 2, "outer_folds": 2,
            "outer_repeats": 1, "C_grid": [16.], "C_vote": 16.}


def snapshot(folder):
    return {str(p.relative_to(folder)): file_hash(p) for p in folder.rglob("*") if p.is_file()}


class ConfigurationTests(unittest.TestCase):
    def test_preserves_original_config_without_inserting_defaults(self):
        config=settings(); del config["outer_repeats"]
        config["provenance_note"]="synthetic example"
        validated=ExperimentConfig.from_mapping(config)
        self.assertEqual(validated.outer_repeats,1)
        self.assertEqual(validated.to_dict(),config)
        copy=validated.to_dict();copy["C_grid"].append(64.)
        self.assertEqual(validated.C_grid,(16.,))
        for path in Path("configs").glob("single-full-*.json"):
            self.assertEqual(ExperimentConfig.from_mapping(json.loads(path.read_text())).to_dict(),json.loads(path.read_text()))

    def test_rejects_invalid_or_unsupported_controls_before_creating_output(self):
        invalid=[{"seed":True},{"inner_folds":1},{"outer_repeats":0},
                 {"C_grid":[]},{"C_grid":[16.,16.]},{"C_grid":[1.,1.0000001]},
                 {"C_grid":[float("nan")]},{"C_grid":[True]},{"C_vote":0},
                 {"qc_pool":""},{"group_shuffle":True},{"neurons":True},{"permute_labels":True},{"feature_budget":100},
                 {"variance_ranking":True},{"aggregation":["late_majority"]},
                 {"group_mode":"unknown"},{"group_mode":"tissue_source_site","outer_repeats":2},
                 {"estimator":{"name":"logistic","parameters":{"solver":"saga"}}}]
        for changes in invalid:
            with self.subTest(changes=changes),self.assertRaises((ValueError,TypeError)):
                ExperimentConfig.from_mapping({**settings(),**changes})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/"config.json";output=root/"output"
            save_json(config,{**settings(),"C_vote":-1})
            with self.assertRaises(ValueError):run(config,root/"missing-data",output)
            self.assertFalse(output.exists())
            for workers,max_outer in [(0,None),(1,0),(True,None)]:
                with self.assertRaises(ValueError):run(config,root/"missing-data",output,workers,max_outer)


class ResumeEntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name);self.data=self.root/"data";self.data.mkdir()
        self.qc=self.root/"qc";self.qc.mkdir()
        y=np.tile([0,1],20);rng=np.random.default_rng(302)
        np.save(self.data/"labels.npy",y)
        for name in MODALITIES:
            matrix=rng.normal(size=(6,len(y)));matrix[:2]+=(2*y-1)*1.7
            np.save(self.data/f"{name}.npy",matrix)
        write_metadata(self.data)
        # Include immutable source hashes, so a changed matrix cannot hide behind
        # an unchanged manifest and the fingerprint's trusted matrix hash.
        manifest=json.loads((self.data/"manifest.json").read_text())
        for name in MODALITIES:manifest["modalities"][name]["matrix_sha256"]=file_hash(self.data/f"{name}.npy")
        manifest["labels_sha256"]=file_hash(self.data/"labels.npy")
        manifest["patient_ids_sha256"]=file_hash(self.data/"patient_ids.json")
        save_json(self.data/"manifest.json",manifest)
        np.savez_compressed(self.qc/"feature-indices.npz",**{m:np.arange(6) for m in MODALITIES})
        save_json(self.qc/"manifest.json",{
            "data_manifest_sha256":file_hash(self.data/"manifest.json"),
            "feature_indices_archive_sha256":file_hash(self.qc/"feature-indices.npz")})
        self.config=settings(self.qc)
        self.config.update(dataset_manifest_sha256=file_hash(self.data/"manifest.json"),
                           qc_manifest_sha256=file_hash(self.qc/"manifest.json"))
        self.config_path=self.root/"input.json";save_json(self.config_path,self.config)
        self.full=self.root/"full";self.full.mkdir();save_json(self.full/"config.json",self.config)
        self.train,self.test=outer_splits(y,self.config)[0]
        self.folder=self.full/"folds/outer_000"
        with contextlib.redirect_stdout(io.StringIO()):
            fold_worker((str(self.data),str(self.full),self.config,0,self.train,self.test))
        save_json(self.full/"verification.json",{"status":"passed","synthetic_fixture":True})

    def resume_full(self):
        return run(self.config_path,self.data,self.full,workers=1,max_outer=1)

    def test_completed_full_fold_is_checked_without_training_or_rewriting_it(self):
        before=snapshot(self.folder)
        with patch("pb.multiomics.experiments.single.ProcessPoolExecutor") as executor:
            self.resume_full()
            executor.return_value.__enter__.return_value.submit.assert_not_called()
        self.assertEqual(snapshot(self.folder),before)
        # Historical folds have no estimator signature: compare saved evidence,
        # leave them historical, and do not attach a new signature on resume.
        (self.folder/"estimator.json").unlink()
        before=snapshot(self.folder)
        self.resume_full()
        self.assertEqual(snapshot(self.folder),before)

    def test_rejects_changed_split_model_voting_and_labels_before_launch(self):
        mutations=[("split.json",lambda x:x["test"].reverse()),
                   ("estimator.json",lambda x:x["estimator"].update({"class":"other.Model"})),
                   ("selection.json",lambda x:x.update({"C_vote":64.}))]
        for filename,mutate in mutations:
            path=self.folder/filename;original=path.read_bytes()
            value=json.loads(original);mutate(value);save_json(path,value)
            before=snapshot(self.full)
            with self.subTest(filename=filename),patch("pb.multiomics.experiments.single.ProcessPoolExecutor") as executor:
                with self.assertRaises(ValueError):self.resume_full()
                executor.assert_not_called()
                self.assertEqual(snapshot(self.full),before)
            path.write_bytes(original)
        original=(self.data/"labels.npy").read_bytes()
        y=np.load(self.data/"labels.npy");y[0]=1-y[0];np.save(self.data/"labels.npy",y)
        with self.assertRaises(ValueError):self.resume_full()
        (self.data/"labels.npy").write_bytes(original)
        matrix=np.load(self.data/"mrna.npy");matrix[0,0]+=1;np.save(self.data/"mrna.npy",matrix)
        with self.assertRaisesRegex(ValueError,"hash mismatch"):self.resume_full()

    def test_missing_model_checkpoint_cannot_be_skipped(self):
        record=json.loads((self.folder/"fit_records.json").read_text())[0]
        model=self.folder/f"{record['stage']}_{record['view']}_C{record['C']:g}.npz"
        model.unlink()
        with patch("pb.multiomics.experiments.single.ProcessPoolExecutor") as executor:
            with self.assertRaisesRegex(ValueError,"Incomplete or uncertified checkpoint"):
                self.resume_full()
            executor.assert_not_called()

    def test_completed_preselection_checks_itself_and_reference_before_skip(self):
        selected=self.root/"selected"
        with contextlib.redirect_stdout(io.StringIO()):run_fold(self.data,self.full,selected,"variance",3,0)
        folder=selected/"folds/outer_000";before=snapshot(folder)
        with patch("pb.multiomics.experiments.preselection.ProcessPoolExecutor") as executor:
            run_case(self.data,self.full,selected,"variance",3,1,max_outer=1)
            executor.return_value.__enter__.return_value.submit.assert_not_called()
        self.assertEqual(snapshot(folder),before)
        header=json.loads((folder/"estimator.json").read_text());header["selection"]["k"]=4
        save_json(folder/"estimator.json",header);before=snapshot(selected)
        with patch("pb.multiomics.experiments.preselection.ProcessPoolExecutor") as executor:
            with self.assertRaises(ValueError):run_case(self.data,self.full,selected,"variance",3,1,max_outer=1)
            executor.assert_not_called()
        self.assertEqual(snapshot(selected),before)
        # A new output must also reject a corrupt full-feature reference.
        split=json.loads((self.folder/"split.json").read_text());split["train"].reverse()
        save_json(self.folder/"split.json",split)
        fresh=self.root/"new-selected"
        with self.assertRaises(ValueError):run_case(self.data,self.full,fresh,"variance",3,1,max_outer=1)
        self.assertFalse(fresh.exists())


if __name__=="__main__":unittest.main()
