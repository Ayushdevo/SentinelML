import unittest
import numpy as np
from sentinelml.calibration import calibration_report

class CalibrationReportTests(unittest.TestCase):
    def test_perfect_and_inverse_probabilities(self):
        report = calibration_report([0,1],[0,1],bins=10)
        self.assertEqual(report["brier_score"],0)
        self.assertEqual(report["expected_calibration_error"],0)
        self.assertEqual([row["count"] for row in report["bins"]],[1,1])
        self.assertEqual(report["bins"][-1]["upper"],1)
        reversed_report=calibration_report([0,1],[1,0])
        self.assertEqual(reversed_report["brier_score"],1)
        self.assertEqual(reversed_report["expected_calibration_error"],1)

    def test_bin_weighting_and_malformed_inputs(self):
        report=calibration_report([0,0,1,1],[.1,.1,.1,.9],bins=2)
        self.assertAlmostEqual(report["expected_calibration_error"],(3*abs(.1-1/3)+.1)/4)
        for labels,prob in (([False,1],[.2,.8]),([0,1],[.2,True]),([0],[1,0]),
                            ([0,2],[.2,.8]),([0,1],[.2,float("nan")]),
                            ([0,1],np.ma.array([.2,.8],mask=[False,True]))):
            with self.assertRaises(ValueError):
                calibration_report(labels,prob)
