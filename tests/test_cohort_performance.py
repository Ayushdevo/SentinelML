import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from sentinelml.performance import cohort_performance_report
from src.evaluate_performance import main

class CohortPerformanceTests(unittest.TestCase):
    def test_mixed_groups_and_suppression_keep_overall_counts(self):
        report=cohort_performance_report([0,1,1,1,0],[.1,.8,.4,.9,.4],
                                         ["large","large","large","large","small"],min_group_size=2)
        self.assertEqual(report["overall"]["observations"],5)
        self.assertEqual(report["omitted_observations"],1)
        self.assertEqual(report["omitted_cohorts"],1)
        self.assertEqual(report["cohorts"][0]["metrics"]["recall"],2/3)
        self.assertNotIn("small",str(report))
    def test_reject_invalid_group_labels_and_preserve_csv_zero_padding(self):
        for bad in (["a"],["a",None],["a"," "],["a",1]):
            with self.assertRaises(ValueError):
                cohort_performance_report([0,1],[.1,.9],bad,min_group_size=2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"scores.csv"
            path.write_text("churn,churn_probability,region\n0,.1,01\n1,.9,01\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(path),"--group-column","region","--min-group-size","2"]),0)
            self.assertEqual(json.loads(out.getvalue())["cohorts"][0]["cohort"],"01")
