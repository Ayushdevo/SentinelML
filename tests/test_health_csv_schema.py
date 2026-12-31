import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.retraining_engine import calculate_health

class HealthCSVSchemaTests(unittest.TestCase):
    def test_duplicate_flags_cannot_silently_be_renamed_by_pandas(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"production.csv"
            path.write_text("is_anomaly,is_anomaly,high_uncertainty,prediction_risk\n0,1,0,LOW\n")
            with patch("src.retraining_engine.PRODUCTION_PATH",path), \
                 patch("src.retraining_engine.read_monitoring_report",return_value={}):
                with self.assertRaisesRegex(ValueError,"duplicate columns"):
                    calculate_health()
