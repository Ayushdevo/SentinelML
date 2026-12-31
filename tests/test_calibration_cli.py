import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from sentinelml.calibration import calibration_report
from src.evaluate_calibration import main

class CalibrationCLITests(unittest.TestCase):
    def test_boundary_uses_the_reported_lower_edge(self):
        report = calibration_report([1,1],[.3,.6],bins=10)
        self.assertEqual([row["lower"] for row in report["bins"]],[.3,.6])

    def test_csv_cli_reports_without_training_or_loading_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            csv=Path(directory)/"predictions.csv"
            csv.write_text("label,score\n0,0.2\n1,0.8\n")
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([str(csv),"--label-column","label","--probability-column","score"]),0)
            report=json.loads(output.getvalue())
            self.assertAlmostEqual(report["brier_score"],.04)
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main([str(csv)])
