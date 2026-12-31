import unittest
import numpy as np
from sentinelml.drift.psi import calculate_psi, _population_counts
from src.drift_detector import calculate_psi as monitoring_psi

class SharedPSIBinsTests(unittest.TestCase):
    def test_low_cardinality_changes_are_visible_in_public_api(self):
        reference=np.array([0]*90+[1]*9+[2])
        current=np.array([0]*90+[1]+[2]*9)
        left,right=_population_counts(reference,current,10)
        np.testing.assert_array_equal(left,[90,9,1])
        np.testing.assert_array_equal(right,[90,1,9])
        self.assertGreater(calculate_psi(reference,current),0.25)
        self.assertAlmostEqual(calculate_psi(reference,current,epsilon=1e-6), monitoring_psi(reference,current),places=12)
    def test_shared_continuous_and_constant_counts(self):
        for a,b in (([2,2],[1,3]), ([.1,.3,.7],[.2,.4,.6])):
            self.assertAlmostEqual(calculate_psi(a,b,epsilon=1e-6),monitoring_psi(a,b),places=12)
