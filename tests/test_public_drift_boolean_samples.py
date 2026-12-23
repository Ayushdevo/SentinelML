import unittest
import numpy as np
from sentinelml.drift.psi import calculate_psi
from sentinelml.drift.ks_drift import compute_ks_drift
from sentinelml.drift.sanitizer import DataSanitizer

class PublicDriftBooleanTests(unittest.TestCase):
    def test_rejects_mixed_and_homogeneous_boolean_samples(self):
        for sample in ([True,2], (np.bool_(False), 1.5), np.array([True,False])):
            for operation in (calculate_psi, compute_ks_drift, DataSanitizer.sanitize_arrays):
                with self.subTest(sample=sample,operation=operation),self.assertRaisesRegex(ValueError,"boolean"):
                    operation(sample,[1,2])
    def test_finite_numeric_input_still_works(self):
        self.assertEqual(calculate_psi([1,2],[1,2]),0)
