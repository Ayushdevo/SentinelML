import unittest
from fractions import Fraction
from src.drift_detector import classify_drift


class ClassifyDriftScalarTypesTest(unittest.TestCase):
    def test_invalid_parameters_fail_without_ambiguous_numpy_errors(self):
        for psi,p in [(True,.1),(10**500,.1),(.1,False),(.1,'0.05'),([.1],.2)]:
            with self.subTest(psi=psi,p=p), self.assertRaises(ValueError):
                classify_drift(psi,p)

    def test_real_scalar_parameters_keep_existing_bands(self):
        self.assertEqual(classify_drift(Fraction(1,100),Fraction(1,10)),'STABLE')
        self.assertEqual(classify_drift(.25,.01),'HIGH')
