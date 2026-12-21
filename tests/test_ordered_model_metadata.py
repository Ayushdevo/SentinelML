import unittest
from types import SimpleNamespace
from src.model_contracts import positive_class_index, model_feature_order
import numpy as np

class ModelMetadataTests(unittest.TestCase):
    def test_class_metadata_must_be_an_ordered_visible_sequence(self):
        for labels in ({0: "no", 1: "yes"}, {0, 1}, np.ma.array([0, 1], mask=[False, True])):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                positive_class_index(SimpleNamespace(classes_=labels))
        self.assertEqual(positive_class_index(SimpleNamespace(classes_=[1, 0])), 0)

    def test_unordered_features_are_rejected(self):
        for names in ({"x", "y"}, {"x": 0, "y": 1}):
            with self.assertRaises(ValueError):
                model_feature_order(SimpleNamespace(), names)
            with self.assertRaises(ValueError):
                model_feature_order(SimpleNamespace(feature_names_in_=names), ["x", "y"])
        self.assertEqual(model_feature_order(SimpleNamespace(feature_names_in_=["y", "x"]), ["x", "y"]), ["y", "x"])
