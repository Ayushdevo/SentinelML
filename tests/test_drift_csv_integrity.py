import tempfile
import unittest
from pathlib import Path

from src.drift_detector import read_drift_inputs


class DriftCSVIntegrityTest(unittest.TestCase):
    def load_csv(self, contents):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.csv"
            path.write_bytes(contents)
            return read_drift_inputs(path)

    def test_wider_rows_cannot_be_silently_interpreted_as_index(self):
        with self.assertRaisesRegex(ValueError, "header width"):
            self.load_csv(b"signal,churn\n99,1,0\n98,2,1\n")

    def test_short_rows_and_nul_bytes_rejected(self):
        for content, message in (
            (b"signal,churn\n1,0\n2\n", "header width"),
            (b"signal,churn\n1\x00garbage,0\n", "NUL"),
            (b"signal\x00garbage,churn\n1,0\n", "NUL"),
        ):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, message):
                self.load_csv(content)

    def test_quoted_fields_and_blank_lines_still_allowed(self):
        frame = self.load_csv(b'signal,churn\n"1",0\n\n2,1\n')
        self.assertEqual(frame["signal"].tolist(), [1, 2])
