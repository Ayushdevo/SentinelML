import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from sentinelml.performance import performance_report
from src.evaluate_performance import main

class LabeledPerformanceTests(unittest.TestCase):
    def test_counts_threshold_ties_and_discrimination(self):
        report=performance_report([0,0,1,1],[.1,.5,.5,.9],threshold=.5)
        self.assertEqual([report[k] for k in ("true_positives","false_positives","false_negatives","true_negatives")],[2,1,0,1])
        self.assertEqual(report["precision"],2/3)
        self.assertEqual(report["recall"],1)
        self.assertEqual(report["balanced_accuracy"],.75)
        self.assertEqual(report["roc_auc"],.875)
    def test_undefined_values_and_invalid_inputs(self):
        result=performance_report([0,0],[.1,.2])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["roc_auc"])
        self.assertIsNone(result["average_precision"])
        for threshold in (True, -1, 2, float("nan")):
            with self.assertRaises(ValueError):
                performance_report([0,1],[.1,.9],threshold=threshold)
        with self.assertRaises(ValueError):
            performance_report([0,1],[.1,2])
    def test_cli_fixed_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"scores.csv"
            p.write_text("churn,churn_probability\n0,0.6\n1,0.9\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(p),"--threshold","0.7"]),0)
            self.assertEqual(json.loads(out.getvalue())["false_positives"],0)
