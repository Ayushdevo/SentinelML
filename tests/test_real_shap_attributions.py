import unittest

import numpy as np

from sentinelml.explainability.root_cause import RootCauseExplainer


class RealAttributionTests(unittest.TestCase):
    def test_invalid_attribution_dtypes_are_not_coerced_to_real_values(self):
        explainer = RootCauseExplainer(["a", "b"])
        for invalid in (
            np.array([[1+3j, 2+4j]]),
            np.array([[True, False]]),
            [["1", "2"]],
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "real numeric"):
                explainer.rank_contributing_features(invalid, [[1., 2.]])

    def test_noniterable_feature_names_have_clear_validation_error(self):
        with self.assertRaisesRegex(ValueError, "feature_names"):
            RootCauseExplainer(None)

    def test_real_integer_and_float_attributions_work(self):
        causes = RootCauseExplainer(["a", "b"]).rank_contributing_features(
            [[1, 2]], [[1., 4.]])
        self.assertEqual(causes[0]["feature"], "b")
        self.assertEqual(causes[0]["shift_magnitude"], 2.0)
