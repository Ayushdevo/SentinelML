import unittest
from sentinelml.explainability.root_cause import RootCauseExplainer

class AttributionRankingTests(unittest.TestCase):
    def test_tied_shifts_keep_original_feature_order(self):
        e=RootCauseExplainer(["one","two","three"])
        result=e.rank_contributing_features([[1,2,3]],[[3,4,4]],top_k=2)
        self.assertEqual([row["feature"] for row in result],["one","two"])
        self.assertEqual([row["rank"] for row in result],[1,2])
