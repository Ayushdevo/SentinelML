import unittest

import numpy as np

from sentinelml.drift.psi import calculate_psi
from src.drift_detector import calculate_psi as pipeline_psi


class ReferenceEdgesTest(unittest.TestCase):
    def test_extreme_production_outlier_does_not_collapse_reference_bins(self):
        reference = [1e-200] * 50 + [2e-200] * 50
        production = [2e-200] * 99 + [1e308]
        for metric in (calculate_psi, pipeline_psi):
            with self.subTest(metric=metric.__module__):
                self.assertGreater(metric(reference, production), 0.25)

    def test_production_outlier_does_not_hide_shift_in_tied_distribution(self):
        reference = [0.25] * 99 + [0.5]
        production = [0.5] * 99 + [1e100]
        for metric in (calculate_psi, pipeline_psi):
            self.assertGreater(metric(reference, production), 0.25)
            self.assertEqual(metric(reference, reference), 0.0)

    def test_reference_interpolation_handles_opposite_sign_extremes(self):
        reference = np.array([-1., -0.5, 0., 0.5, 1.])
        current = np.array([-0.81, -0.11, 0.21, 0.71, 0.91])
        for metric in (calculate_psi, pipeline_psi):
            with np.errstate(over="raise", invalid="raise"):
                self.assertAlmostEqual(metric(reference * 1e308, current * 1e308),
                                       metric(reference, current))

    def test_adjacent_float_reference_values_are_not_merged(self):
        lower = 1.0
        upper = np.nextafter(lower, 2.0)
        reference = [lower] * 50 + [upper] * 50
        for metric in (calculate_psi, pipeline_psi):
            self.assertGreater(metric(reference, [upper] * 100), 0.25)
