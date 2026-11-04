"""Source parsing checks for the public preparation entry point."""
import importlib.util
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/data'
sys.path.insert(0, str(SCRIPTS))
import bootstrap


class PublicPreparationTests(unittest.TestCase):
    def test_matching_preserves_reference_order_and_labels(self):
        patients = ['case-c', 'case-a', 'case-b', 'case-d']
        kept, labels = bootstrap.match_cohort(patients, [0, 1, 0, 1],
                                              {'case-a', 'case-c', 'case-d'}, {'case-a', 'case-c'})
        self.assertEqual(kept, ['case-c', 'case-a'])
        np.testing.assert_array_equal(labels, [0, 1])
        with self.assertRaises(ValueError):
            bootstrap.match_cohort(['duplicate', 'duplicate'], [0, 1], set(), set())

    def test_raw_rpm_keeps_zeros_and_aligns_primary_samples(self):
        text = ('id\tTCGA-AA-0001-01A\tTCGA-AA-0002-01A\tTCGA-AA-0001-11A\n'
                'kind\treads_per_million_miRNA_mapped\treads_per_million_miRNA_mapped\treads_per_million_miRNA_mapped\n'
                'miR-a\t0\t4\t99\nmiR-b\t3\t8\t100\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.tar.gz'
            with tarfile.open(path, 'w:gz') as archive:
                content = text.encode()
                member = tarfile.TarInfo('synthetic/example.data.txt')
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            matrix, features = bootstrap.gene_rpm(path, ['TCGA-AA-0002', 'TCGA-AA-0001'])
            self.assertEqual(features, ['miR-a', 'miR-b'])
            np.testing.assert_array_equal(matrix, [[4, 0], [8, 3]])
            with self.assertRaises(ValueError):
                bootstrap.gene_rpm(path, ['TCGA-AA-9999'])


if __name__ == '__main__':
    unittest.main()
