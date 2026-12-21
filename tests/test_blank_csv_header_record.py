import tempfile
import unittest
from pathlib import Path
from src.drift_detector import read_drift_inputs

class CsvHeaderRecordTests(unittest.TestCase):
    def test_delimited_blank_records_cannot_be_mistaken_for_preamble(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"input.csv"
            path.write_text(",,\nfeature,churn\n1,0\n")
            with self.assertRaisesRegex(ValueError,"header"):
                read_drift_inputs(path)
            path.write_text("\n  \nfeature,churn\n1,0\n")
            self.assertEqual(read_drift_inputs(path).columns.tolist(), ["feature","churn"])
