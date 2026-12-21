import unittest
import numpy as np
from src.drift_detector import calculate_psi

class StrictMonitoringPsiTests(unittest.TestCase):
    def test_masked_boolean_and_text_samples_fail(self):
        for bad in (np.ma.array([1,2],mask=[True,False]), [True,2], ["1","2"], np.array([False,True])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                calculate_psi(bad,[1,2])
        self.assertEqual(calculate_psi([1,2],[1,2]),0)
