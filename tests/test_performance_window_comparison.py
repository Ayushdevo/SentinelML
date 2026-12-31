import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from sentinelml.performance import compare_performance
from src.evaluate_performance import main

class PerformanceWindowTests(unittest.TestCase):
    def test_delta_and_undefined_reference_metrics(self):
        result=compare_performance([0,1],[.1,.9],[0,1],[.8,.3],threshold=.5)
        self.assertEqual(result["current_minus_reference"]["recall"],-1)
        self.assertEqual(result["current_minus_reference"]["accuracy"],-1)
        self.assertEqual(result["current_minus_reference"]["roc_auc"],-1)
        result=compare_performance([1],[.8],[0,1],[.2,.8])
        self.assertIsNone(result["current_minus_reference"]["roc_auc"])
    def test_two_csv_files_same_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            old,new=Path(folder)/"old.csv",Path(folder)/"new.csv"
            old.write_text("churn,churn_probability\n0,.4\n1,.8\n")
            new.write_text("churn,churn_probability\n0,.7\n1,.6\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(new),"--reference-csv",str(old),"--threshold",".7"]),0)
            report=json.loads(out.getvalue())
            self.assertEqual(report["reference"]["threshold"],.7)
            self.assertEqual(report["current"]["threshold"],.7)
            self.assertEqual(report["current_minus_reference"]["specificity"],-1)
