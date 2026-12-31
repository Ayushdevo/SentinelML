import unittest
from fractions import Fraction
from sentinelml.drift.sanitizer import DataSanitizer
from sentinelml.drift.psi import calculate_psi
from sentinelml.drift.ks_drift import compute_ks_drift


class StatisticalParameterTypesTest(unittest.TestCase):
    def test_huge_integers_produce_validation_errors_not_type_errors(self):
        for call in (lambda: calculate_psi([1,2],[1,2],epsilon=10**500),
                     lambda: compute_ks_drift([1,2],[1,2],threshold=10**500),
                     lambda: DataSanitizer.is_constant_feature([1,2],tolerance=10**500)):
            with self.assertRaises(ValueError):
                call()

    def test_underflowing_parameters_fail(self):
        with self.assertRaises(ValueError):
            calculate_psi([1,2],[1,2],epsilon=Fraction(1, 10**500))
        with self.assertRaises(ValueError):
            compute_ks_drift([1,2],[1,2],threshold=Fraction(1, 10**500))

    def test_representable_real_scalar_parameters_work(self):
        self.assertEqual(calculate_psi([1,2],[1,2],epsilon=Fraction(1,100)),0.)
        self.assertFalse(compute_ks_drift([1,2],[1,2],threshold=Fraction(1,20))['is_drifted'])
