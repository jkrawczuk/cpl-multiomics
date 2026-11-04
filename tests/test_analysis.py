"""Data-defined views, read-only analysis and optimization-independent checks."""
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from pb.multiomics.analysis.single import summarize as summarize_full
from pb.multiomics.analysis.preselection import summarize as summarize_selected, sensitivity_rows, reused_full_models
from pb.multiomics.artifacts.io import file_hash, save_json
from pb.multiomics.experiments.single import fold_worker
from pb.multiomics.experiments.preselection import run_fold
from pb.multiomics.reporting.single import table
from pb.multiomics.reporting.preselection import quality_table
from pb.multiomics.reporting.data import write_feature_qc_tables


def snapshot(root):
    return {str(p.relative_to(root)):file_hash(p) for p in root.rglob('*') if p.is_file()}


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temporary.name);data=cls.root/'data';data.mkdir();qc=cls.root/'qc';qc.mkdir()
        rng=np.random.default_rng(122);y=np.tile([0,1],20);np.save(data/'labels.npy',y)
        modalities={}
        for name in ['rna_alpha','protein']:
            X=rng.normal(size=(6,40));X[:2]+=(2*y-1)*1.8;np.save(data/f'{name}.npy',X)
            save_json(data/f'{name}.features.json',[f'{name}-{i}' for i in range(6)])
            modalities[name]={'features':6}
        save_json(data/'manifest.json',{'modalities':modalities,'cohort_patients':40})
        save_json(data/'patient_ids.json',[f'person-{i}' for i in range(40)])
        np.savez_compressed(qc/'feature-indices.npz',**{name:np.arange(6) for name in modalities})
        cls.cases={}
        for estimator in ['cpl','logistic']:
            config={'name':'synthetic-'+estimator,'qc_pool':str(qc),'seed':3,'inner_folds':2,
                    'outer_folds':2,'outer_repeats':1,'C_grid':[16.],'C_vote':16.,
                    'estimator':{'name':estimator}}
            full=cls.root/estimator;full.mkdir();save_json(full/'config.json',config)
            selected=cls.root/(estimator+'-selected')
            with contextlib.redirect_stdout(io.StringIO()):
                fold_worker((str(data),str(full),config,0,np.arange(30),np.arange(30,40)))
                run_fold(data,full,selected,'variance',3,0)
            save_json(selected/'config.json',{'reference_config':config,'expected_folds':1})
            cls.cases[estimator]={'baseline':str(full),'output':str(selected),
                                  'selector':'variance','k':3,'role':'primary','protocol':'synthetic'}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_analysis_is_read_only_and_supports_other_modalities_and_logistic(self):
        before=snapshot(self.root)
        for estimator,case in self.cases.items():
            with self.subTest(estimator=estimator):
                full=summarize_full(Path(case['baseline']))
                selected=summarize_selected(case)
                self.assertEqual(full['views'],['rna_alpha','protein','early_all'])
                self.assertEqual(full['patients'],40)
                self.assertEqual(list(selected['views']),full['views'])
                self.assertFalse(any('label' in row for row in full['metrics']))
                counts=('base_CPL_fits','new_CPL_fits','primary_CPL_fits') if estimator=='cpl' else (
                    'base_classifier_fits','new_classifier_fits','primary_classifier_fits')
                self.assertEqual(full[counts[0]],9)
                self.assertGreaterEqual(selected[counts[1]],9)
                self.assertEqual(selected['selected_cost'][counts[2]],9)
                self.assertEqual(selected['views']['early_all']['input_features_selected'],6)
                points=sensitivity_rows([selected])
                self.assertEqual(points[0]['folds'],1)
                self.assertEqual(points[0]['input_features'],6)
                self.assertEqual(reused_full_models([selected,selected]),9)
        self.assertEqual(snapshot(self.root),before)

    def test_tables_accept_raw_analysis_and_escape_modality_names(self):
        case=self.cases['cpl'];full=summarize_full(Path(case['baseline']));selected=summarize_selected(case)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'table.tex';table(full,output)
            self.assertIn(r'rna\_alpha',output.read_text())
        for language in ['en','pl']:
            text=quality_table([selected],language)
            self.assertIn(r'rna\_alpha',text)
            self.assertNotIn('miRNA',text)
            self.assertNotIn('2,000',text)
            self.assertIn('1 paired outer folds' if language=='en' else '1 sparowanych',text)

    def test_qc_table_uses_actual_cohort_without_unrelated_omics_caption(self):
        summary={'cohort_patients':40,'modalities':{'protein':{
            'source_features':6,'complete_features':6,'final_features':6,'unit':'a.u.'}}}
        prior={'modalities':{'protein':{'missing_fraction':0}}}
        with tempfile.TemporaryDirectory() as tmp:
            write_feature_qc_tables(summary,prior,tmp)
            text=(Path(tmp)/'data-table.tex').read_text()
            self.assertIn('40 pacjentów',text)
            self.assertNotIn('miRNA',text)
            self.assertNotIn('methylation-qc',text)
            self.assertFalse((Path(tmp)/'methylation-qc-table.tex').exists())


class OptimizedVerificationTests(unittest.TestCase):
    def test_bad_evidence_is_rejected_with_and_without_python_optimization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();save_json(data/'manifest.json',{})
            full=root/'full';full.mkdir();save_json(full/'config.json',{'dataset_manifest_sha256':'wrong'})
            selected=root/'selected';selected.mkdir();save_json(selected/'config.json',{
                'baseline':str(full),'baseline_config_sha256':'wrong'})
            code = """
import sys
from pathlib import Path
from pb.multiomics.experiments.verification.single import verify_run
from pb.multiomics.experiments.verification.preselection import verify_case
from pb.multiomics.experiments.verification.checks import VerificationError
root=Path(sys.argv[1])
for check in [lambda:verify_run(root/'full',root/'data'),lambda:verify_case(root/'selected',root/'data')]:
    try:check()
    except VerificationError:continue
    else:raise RuntimeError('Bad evidence was accepted')
print('rejected both')
"""
            for flags in [[],['-O']]:
                completed=subprocess.run([sys.executable,*flags,'-c',code,str(root)],text=True,capture_output=True)
                self.assertEqual(completed.returncode,0,completed.stderr)
                self.assertIn('rejected both',completed.stdout)
            self.assertFalse((full/'verification.json').exists())
            self.assertFalse((selected/'verification.json').exists())

    def test_verification_has_no_removable_assert_statements(self):
        import pb.multiomics.experiments.verification as verification
        for source in Path(verification.__file__).parent.glob('*.py'):
            self.assertFalse(any(isinstance(node,ast.Assert) for node in ast.walk(ast.parse(source.read_text()))),source)


if __name__=='__main__':unittest.main()
