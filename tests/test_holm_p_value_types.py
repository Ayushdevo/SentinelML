import unittest
import numpy as np
from src.drift_detector import adjust_p_values_holm


class HolmPValueTypesTest(unittest.TestCase):
    def test_non_numeric_or_masked_values_are_not_coerced(self):
        for values in ([True,.1], ['.1'], [1+2j], np.ma.array([.1],mask=True)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError,'p-values'):
                adjust_p_values_holm(values)

    def test_valid_p_values_preserve_original_order(self):
        np.testing.assert_allclose(adjust_p_values_holm([.03,.01,.02]),[.04,.03,.04])
        self.assertEqual(adjust_p_values_holm([]),[])
