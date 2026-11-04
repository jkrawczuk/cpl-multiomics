import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pb.multiomics.data.audit import (
    audit, build_cohort, fetch, index_samples, parse_clinical, parse_matrix_prefix, verify_sources,
)


class AuditTests(unittest.TestCase):
    def test_partial_gzip_and_missingness(self):
        text = ("feature\tTCGA-AA-0001-01\tTCGA-AA-0002-01\n"
                "gene1\tNA\t2.5\ngene2\t3\tinf\ngene3\t1\t4\n")
        compressed = gzip.compress(text.encode())
        samples, result = parse_matrix_prefix(compressed[:-8])
        self.assertEqual(len(samples), 2)
        self.assertEqual(result["feature_rows_inspected"], 3)
        self.assertEqual(result["missing_cells_in_prefix"], 1)
        self.assertEqual(result["nonfinite_cells_in_prefix"], 1)
        self.assertIsNone(result["total_feature_count"])
        self.assertFalse(result["full_matrix_validated"])

    def test_barcode_duplicates_and_primary_policy(self):
        index, result = index_samples(["TCGA-AA-0001-01", "TCGA-AA-0001-01A",
                                       "TCGA-AA-0002-01", "TCGA-AA-0002-11", "invalid"])
        self.assertEqual(index, {"TCGA-AA-0002": "TCGA-AA-0002-01"})
        self.assertEqual(result["ambiguous_primary_patients_excluded"], 1)
        self.assertEqual(result["invalid_tcga_sample_ids"], 1)

    def test_clinical_conflicts_and_patient_alignment(self):
        text = ("sampleID\t_PATIENT\tneoplasm_histologic_grade\n"
                "TCGA-AA-0001-01\tTCGA-AA-0001\tG2\n"
                "TCGA-AA-0002-01\tTCGA-AA-0002\tG2\n"
                "TCGA-AA-0002-01A\tTCGA-AA-0002\tG3\n"
                "TCGA-AA-0003-01\tTCGA-AA-0003\tG3\n")
        labels, summary = parse_clinical(text)
        self.assertEqual(summary["conflicting_grade_patients_excluded"], 1)
        # Different column orders must align by barcode, never by row index.
        index_a, _ = index_samples(["TCGA-AA-0003-01", "TCGA-AA-0001-01"])
        index_b, _ = index_samples(["TCGA-AA-0001-01", "TCGA-AA-0003-01"])
        cohort, summary = build_cohort({"mrna": index_a, "mirna": index_b}, labels)
        self.assertEqual([row["label"] for row in cohort], [0, 1])
        self.assertEqual(cohort[0]["mrna_sample"], cohort[0]["mirna_sample"])
        self.assertEqual(summary["eligible_patients"], 2)

    def test_cache_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "input").write_bytes(b"original")
            record = {"path": "input", "bytes_saved": 8,
                      "sha256": hashlib.sha256(b"original").hexdigest()}
            (directory / "manifest.json").write_text(json.dumps({"files": [record]}))
            verify_sources(directory)
            (directory / "input").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                verify_sources(directory)

    def test_complete_download_rejects_truncated_range(self):
        class Response:
            headers = {"Content-Range": "bytes 0-3/100", "Content-Length": "4"}
            status = 206
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, limit): return b"abcd"
            def geturl(self): return "https://example.org/data"
        with patch("pb.multiomics.data.audit.urlopen", return_value=Response()):
            with self.assertRaises(ValueError):
                fetch("https://example.org/data", 4, complete=True)

    def test_complete_offline_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            files = {
                "clinical.tsv": ("sampleID\t_PATIENT\tneoplasm_histologic_grade\n"
                                 "TCGA-AA-0001-01\tTCGA-AA-0001\tG2\n"
                                 "TCGA-AA-0002-01\tTCGA-AA-0002\tG3\n").encode(),
                "clinical.metadata.json": b'{"version":"fixture"}',
            }
            for modality in ("mrna", "methylation", "mirna"):
                files[f"{modality}.metadata.json"] = b'{"version":"fixture"}'
                files[f"{modality}.tsv.gz.prefix"] = gzip.compress(
                    b"feature\tTCGA-AA-0002-01\tTCGA-AA-0001-01\nf1\t1\t2\n")
            records = []
            for name, raw in files.items():
                (directory / name).write_bytes(raw)
                records.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(),
                                "bytes_saved": len(raw), "remote_total_bytes": len(raw)})
            (directory / "manifest.json").write_text(json.dumps({"files": records}))
            with patch("pb.multiomics.data.audit.urlopen", side_effect=AssertionError("Unexpected network")):
                cohort, summary = audit(directory)
                second_cohort, second_summary = audit(directory)
            self.assertEqual(cohort, second_cohort)
            self.assertEqual(summary, second_summary)
            self.assertEqual(summary["cohort"]["grade_counts"], {"G2": 1, "G3": 1})
            self.assertEqual(cohort[0]["mrna_sample"], "TCGA-AA-0001-01")


if __name__ == "__main__":
    unittest.main()
