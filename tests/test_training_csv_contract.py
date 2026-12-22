import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.train import train

class TrainingCsvContractTests(unittest.TestCase):
    def test_duplicate_headers_and_boolean_labels_fail_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"train.csv"
            with patch("src.train.DATA_PATH",path):
                path.write_text("score,score,churn\n1,2,0\n")
                with self.assertRaisesRegex(ValueError,"duplicate columns"):
                    train()
                path.write_text("score,churn\n"+"".join(f"{i},{bool(i%2)}\n" for i in range(10)))
                with self.assertRaisesRegex(ValueError,"binary classes"):
                    train()
                path.write_text("score,churn\n"+"".join(f"{bool(i%2)},{i%2}\n" for i in range(10)))
                with self.assertRaisesRegex(ValueError,"numeric"):
                    train()
