import unittest
from types import SimpleNamespace

from src.model_contracts import model_feature_order


class FeatureSchemaScalarTest(unittest.TestCase):
    def test_scalar_expected_names_cannot_be_treated_as_individual_characters(self):
        for invalid in ("ab", b"ab", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Expected feature schema"):
                model_feature_order(SimpleNamespace(), invalid)

    def test_model_string_is_not_feature_name_sequence(self):
        with self.assertRaisesRegex(ValueError, "Model feature names"):
            model_feature_order(SimpleNamespace(feature_names_in_="ab"), ["a", "b"])

    def test_real_feature_names_can_be_reordered(self):
        self.assertEqual(model_feature_order(SimpleNamespace(feature_names_in_=["b", "a"]), ["a", "b"]),
                         ["b", "a"])
