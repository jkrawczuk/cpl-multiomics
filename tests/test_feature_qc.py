import unittest
import numpy as np
from numpy.testing import assert_array_equal
from pb.multiomics.data.feature_qc import apply_exclusions,observation_masks


class FeatureQCTests(unittest.TestCase):
    def test_overlapping_masks_removed_once(self):
        keep,stages=apply_exclusions([True,True,True,False],[
            ('mapping','mapping',[True,True,False,True]),
            ('snp','snp',[False,True,True,False])])
        self.assertEqual(stages[0]['matches_in_initial_pool'],2)
        self.assertEqual(stages[1]['matches_in_initial_pool'],2)
        self.assertEqual(stages[1]['additional_removed'],1)
        self.assertEqual(stages[1]['remaining'],0)
        assert_array_equal(keep,[False,False,False,False])

    def test_completeness_and_exactly_zero_variance(self):
        X=np.array([[0.,0.,0.],[0.,1e-15,0.],[1.,np.nan,1.],[np.inf,2.,3.],[1.,2.,3.]])
        complete,constant=observation_masks(X,chunk_size=2)
        assert_array_equal(complete,[True,True,False,False,True])
        assert_array_equal(constant,[True,False,False,False,False])


if __name__=='__main__':
    unittest.main()
