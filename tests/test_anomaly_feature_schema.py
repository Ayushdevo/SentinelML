import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd
from src.anomaly_detector import analyze_production

class AnomalyFeatureTests(unittest.TestCase):
    def test_unexpected_fields_and_unordered_model_metadata_fail_before_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, production = root/"reference.csv", root/"production.csv"
            pd.DataFrame({"a":[1,2],"b":[3,4],"churn":[0,1]}).to_csv(reference,index=False)
            pd.DataFrame({"a":[5],"b":[6],"leaked_label":[1]}).to_csv(production,index=False)
            model = Mock(classes_=[0,1], feature_names_in_=["b","a"])
            with patch("src.anomaly_detector.REFERENCE_PATH",reference), patch("src.anomaly_detector.PRODUCTION_PATH",production), patch("src.anomaly_detector.joblib.load",return_value=model):
                with self.assertRaisesRegex(ValueError,"unexpected features"):
                    analyze_production()
                pd.DataFrame({"a":[5],"b":[6]}).to_csv(production,index=False)
                model.feature_names_in_ = {"a","b"}
                with self.assertRaisesRegex(ValueError,"feature names"):
                    analyze_production()
                model.predict_proba.assert_not_called()
