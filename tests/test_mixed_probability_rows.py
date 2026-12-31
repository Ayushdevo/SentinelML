import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import main
from src.model_contracts import binary_probabilities


class MixedProbabilitiesTest(unittest.TestCase):
    def test_booleans_in_python_lists_are_not_numeric_probabilities(self):
        for values in ([[True, 0.0]], [[0.0, True]], [[False, 1.0]]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "invalid class probabilities"):
                binary_probabilities(values, 1)

    def test_ragged_probability_rows_are_rejected_consistently(self):
        with self.assertRaisesRegex(ValueError, "invalid class probabilities"):
            binary_probabilities([[0.5, 0.5], [1.0]], 2)

    def test_valid_numeric_probability_rows_are_preserved(self):
        self.assertEqual(binary_probabilities([[0, 1.0], [0.7, 0.3]], 2).tolist(),
                         [[0.0, 1.0], [0.7, 0.3]])

    def test_api_reports_invalid_mixed_probability_as_unavailable(self):
        model = SimpleNamespace(classes_=[0, 1], predict_proba=lambda _: [[True, 0.0]])
        with patch.object(main, "load_model", return_value=model):
            response = TestClient(main.app).post("/predict",
                json=dict.fromkeys(main.PredictionRequest.model_fields, 1.0))
        self.assertEqual(response.status_code, 503)
        self.assertIn("invalid probabilities", response.json()["detail"])
