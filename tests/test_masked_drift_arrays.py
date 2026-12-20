import unittest
import numpy as np
from sentinelml.drift.sanitizer import DataSanitizer
from sentinelml.drift.psi import calculate_psi


class MaskedDriftArraysTest(unittest.TestCase):
    def test_masked_outlier_cannot_create_spurious_drift(self):
        baseline = np.ma.array([1., 3., 10000.], mask=[False, False, True])
        current = np.ma.array([1., 3., -99999.], mask=[False, False, True])
        base, curr = DataSanitizer.sanitize_arrays(baseline, current)
        np.testing.assert_array_equal(base, [1.,3.])
        np.testing.assert_array_equal(curr, [1.,3.])
        self.assertEqual(calculate_psi(baseline, current), 0.)

    def test_fully_masked_distribution_is_empty(self):
        with self.assertRaisesRegex(ValueError, 'finite samples'):
            DataSanitizer.sanitize_arrays(np.ma.array([1.], mask=[True]), [1.])
