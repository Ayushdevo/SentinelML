import unittest
from types import SimpleNamespace
from src.model_contracts import model_feature_order


class BlankFeatureSchemaTest(unittest.TestCase):
    def test_blank_names_cannot_enter_model_metadata(self):
        for blank in (" ", "\t", "\n"):
            with self.subTest(blank=blank), self.assertRaisesRegex(ValueError, "Expected feature schema"):
                model_feature_order(SimpleNamespace(), ["valid", blank])

    def test_names_with_internal_spaces_are_preserved(self):
        self.assertEqual(model_feature_order(SimpleNamespace(), ["total spend"]), ["total spend"])
