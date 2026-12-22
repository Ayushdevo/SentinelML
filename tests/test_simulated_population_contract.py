import unittest
from src.generate_data import build_dataset, create_production_data

class SimulatedPopulationTests(unittest.TestCase):
    def test_unused_columns_must_still_be_numeric_and_finite(self):
        frame=build_dataset(50)
        for bad in (frame.assign(tenure=float("nan")),frame.assign(churn=True),frame.assign(tenure="bad")):
            with self.assertRaisesRegex(ValueError,"finite and real numeric"):
                create_production_data(bad,n_samples=10)
        result=create_production_data(frame,n_samples=10)
        self.assertEqual(result.shape,(10,len(frame.columns)))
        self.assertEqual(list(result.columns),list(frame.columns))
