import unittest
import numpy as np
from numpy.testing import assert_allclose
from pb.multiomics.analysis.preselection import paired,holm


class PairedInferenceTests(unittest.TestCase):
    def test_corrected_variance_exceeds_independent_fold_variance(self):
        values=np.arange(-7,8)*.01
        result=paired(values,[.25]*15)
        assert_allclose(result['corrected_se'],np.sqrt((1/15+.25)*.002),atol=1e-12)
        self.assertGreater(result['corrected_se'],np.std(values,ddof=1)/np.sqrt(15))
        self.assertGreater(result['p_approx'],.999)
        zero=paired(np.zeros(15),[.25]*15)
        self.assertEqual(zero['ci95'],[0.,0.]);self.assertEqual(zero['p_approx'],1.)

    def test_Holm_adjustment_known_values(self):
        assert_allclose(holm([.03,.01,.04]),[.06,.03,.06],atol=1e-12)

if __name__=='__main__':unittest.main()
