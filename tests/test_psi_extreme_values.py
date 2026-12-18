import numpy as np
import pytest

from sentinelml.drift.psi import calculate_psi


def test_psi_distinguishes_extreme_opposite_constants():
    reference = np.full(5, 1e308)
    current = np.full(5, -1e308)
    with np.errstate(over="raise", invalid="raise"):
        value = calculate_psi(reference, current)
    assert value > 1.0
    assert np.isfinite(value)


def test_psi_extreme_magnitudes_match_rescaled_distributions():
    baseline = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    current = np.array([-0.8, -0.1, 0.2, 0.7, 0.9])
    expected = calculate_psi(baseline, current, num_buckets=4)
    with np.errstate(over="raise", invalid="raise"):
        actual = calculate_psi(baseline * 1e308, current * 1e308, num_buckets=4)
    assert actual == pytest.approx(expected)


def test_pipeline_psi_distinguishes_extreme_opposite_constants():
    from src.drift_detector import calculate_psi as pipeline_psi

    reference = np.full(5, 1e308)
    current = np.full(5, -1e308)
    with np.errstate(over="raise", invalid="raise"):
        value = pipeline_psi(reference, current)
    assert value > 1.0
    assert np.isfinite(value)


def test_pipeline_psi_matches_rescaled_distributions():
    from src.drift_detector import calculate_psi as pipeline_psi

    baseline = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    current = np.array([-0.8, -0.1, 0.2, 0.7, 0.9])
    expected = pipeline_psi(baseline, current, bins=4)
    with np.errstate(over="raise", invalid="raise"):
        actual = pipeline_psi(baseline * 1e308, current * 1e308, bins=4)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("sign", [-1, 1])
def test_outliers_cannot_hide_drift_from_a_constant_reference(sign):
    from src.drift_detector import calculate_psi as pipeline_psi

    reference = [0.25] * 100
    shifted = [0.25 + sign] * 99 + [sign * 1e6]
    mostly_unchanged = [0.25] * 99 + [sign * 1e6]
    for metric in (calculate_psi, pipeline_psi):
        assert metric(reference, shifted) > 0.25
        assert metric(reference, mostly_unchanged) < 0.10


def test_constant_reference_compares_before_rescaling_extreme_values():
    from src.drift_detector import calculate_psi as pipeline_psi

    reference = [1e-200] * 100
    current = [2e-200] * 99 + [1e308]
    for metric in (calculate_psi, pipeline_psi):
        assert metric(reference, current) > 0.25


def test_nonconstant_small_reference_is_not_collapsed_by_production_outlier():
    from src.drift_detector import calculate_psi as pipeline_psi

    reference = [1e-200] * 50 + [2e-200] * 50
    shifted = [2e-200] * 99 + [1e308]
    for metric in (calculate_psi, pipeline_psi):
        assert metric(reference, shifted) > 0.25
        assert metric(reference, reference) == pytest.approx(0.0)
