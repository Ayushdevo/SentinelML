import unittest
import numpy as np
from src.model_contracts import binary_probabilities

class MaskedProbabilityTests(unittest.TestCase):
    def test_hidden_probability_is_rejected(self):
        raw = np.ma.array([[0.7, 0.3]], mask=[[False, True]])
        with self.assertRaisesRegex(ValueError, "invalid class probabilities"):
            binary_probabilities(raw, 1)

    def test_unmasked_array_is_accepted(self):
        np.testing.assert_array_equal(binary_probabilities(np.ma.array([[0.7, 0.3]]), 1), [[0.7, 0.3]])
