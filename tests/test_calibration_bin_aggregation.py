import json
import unittest
import numpy as np
from sentinelml.calibration import calibration_report

class AggregatedCalibrationTests(unittest.TestCase):
    def test_matches_independent_reference_for_boundaries_and_sparse_bins(self):
        rng = np.random.default_rng(201)
        labels = np.r_[0,1,1,rng.integers(0,2,size=5000)]
        probabilities = np.r_[0,1,.3,rng.random(5000)]
        for bins in (1, 10, 1000):
            result = calibration_report(labels,probabilities,bins=bins)
            expected = []
            for index in range(bins):
                lo, hi = index/bins, (index+1)/bins
                mask = (probabilities >= lo) & ((probabilities <= hi) if index == bins-1 else (probabilities < hi))
                if mask.any():
                    expected.append((lo,hi,int(mask.sum()),probabilities[mask].mean(),labels[mask].mean()))
            self.assertEqual(len(result["bins"]),len(expected))
            for row, (lo,hi,n,p,y) in zip(result["bins"],expected):
                self.assertEqual((row["lower"],row["upper"],row["count"]),(lo,hi,n))
                self.assertAlmostEqual(row["mean_probability"],p)
                self.assertAlmostEqual(row["observed_rate"],y)
            ece = sum(n*abs(p-y) for _,_,n,p,y in expected)/len(labels)
            self.assertAlmostEqual(result["expected_calibration_error"],ece)
            json.dumps(result,allow_nan=False)
