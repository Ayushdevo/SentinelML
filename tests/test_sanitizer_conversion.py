import unittest

from sentinelml.drift.sanitizer import DataSanitizer


class SanitizerConversionTest(unittest.TestCase):
    def test_invalid_numeric_conversion_has_consistent_validation_error(self):
        for samples in ([1, 10**500], [object(), 2]):
            with self.subTest(samples_type=type(samples[-1])), self.assertRaisesRegex(ValueError, "real numeric"):
                DataSanitizer.sanitize_arrays(samples, [1, 2])

    def test_scalar_gives_shape_error_even_when_not_representable(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            DataSanitizer.sanitize_arrays(10**500, [1, 2])

    def test_valid_array_like_retains_finite_samples(self):
        baseline, current = DataSanitizer.sanitize_arrays([1, float("nan"), 3], (2, 4))
        self.assertEqual(baseline.tolist(), [1., 3.])
        self.assertEqual(current.tolist(), [2., 4.])
