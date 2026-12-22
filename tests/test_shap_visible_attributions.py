import unittest
import numpy as np
from sentinelml.explainability.root_cause import RootCauseExplainer

class AttributionInputTests(unittest.TestCase):
    def test_invalid_metadata_and_hidden_attributions(self):
        for features in ({"a","b"},{"a":0,"b":1},np.ma.array(["a","b"],mask=[0,1])):
            with self.assertRaises(ValueError):
                RootCauseExplainer(features)
        explainer=RootCauseExplainer(["a","b"])
        for baseline in ([[1,True]],np.ma.array([[1,2]],mask=[[0,1]])):
            with self.assertRaises(ValueError):
                explainer.rank_contributing_features(baseline,[[2,3]])
        self.assertEqual(len(explainer.rank_contributing_features([[1,2]],[[2,3]])),2)
