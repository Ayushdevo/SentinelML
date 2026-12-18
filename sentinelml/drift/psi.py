from numbers import Integral, Real

import numpy as np
from sentinelml.drift.sanitizer import DataSanitizer

def _constant_reference_counts(baseline, current):
    """For a constant reference, bin by its exact value, not production extremes."""
    anchor = baseline[0]
    if not np.all(baseline == anchor):
        return None
    baseline_counts = np.array([0, len(baseline), 0])
    current_counts = np.array([
        np.count_nonzero(current < anchor),
        np.count_nonzero(current == anchor),
        np.count_nonzero(current > anchor),
    ])
    return baseline_counts, current_counts


def _reference_histogram_counts(baseline, current, num_buckets):
    """Calculate shared counts without letting a production outlier set the scale."""
    combined = np.unique(np.concatenate((baseline, current)))
    if 2 <= len(combined) <= num_buckets and np.all(combined == np.floor(combined)):
        return (
            np.bincount(np.searchsorted(combined, baseline), minlength=len(combined)),
            np.bincount(np.searchsorted(combined, current), minlength=len(combined)),
        )

    # Compute edges from reference only. Scaling both distributions by a
    # production outlier can underflow every small reference value to zero.
    scale = max(1.0, np.max(np.abs(baseline)))
    scaled = baseline / scale if scale > 1e150 else baseline
    edges = np.quantile(scaled, np.linspace(0, 1, num_buckets + 1))
    if len(np.unique(edges)) < 3:
        edges = np.linspace(scaled.min(), scaled.max(), num_buckets + 1)
    if scale > 1e150:
        edges = edges * scale
    edges[0], edges[-1] = baseline.min(), baseline.max()
    edges = np.unique(edges)
    if len(edges) == 2:
        edges = np.array([-np.inf, edges[-1], np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    return np.histogram(baseline, bins=edges)[0], np.histogram(current, bins=edges)[0]


def calculate_psi(baseline: np.ndarray, current: np.ndarray, num_buckets: int = 10, epsilon: float = 1e-4) -> float:
    """Calculates the Population Stability Index between baseline and current data distributions."""
    if isinstance(num_buckets, bool) or not isinstance(num_buckets, Integral) or num_buckets < 2:
        raise ValueError("num_buckets must be an integer of at least two")
    if (isinstance(epsilon, bool) or not isinstance(epsilon, Real)
            or not np.isfinite(epsilon) or not 0 < epsilon < 1):
        raise ValueError("epsilon must be finite and strictly between zero and one")
    baseline, current = DataSanitizer.sanitize_arrays(baseline, current)

    constant_counts = _constant_reference_counts(baseline, current)
    if constant_counts is not None:
        baseline_counts, current_counts = constant_counts
    else:
        baseline_counts, current_counts = _reference_histogram_counts(baseline, current, num_buckets)

    baseline_pct = baseline_counts / len(baseline)
    current_pct = current_counts / len(current)

    baseline_pct = np.clip(baseline_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)
    baseline_pct /= baseline_pct.sum()
    current_pct /= current_pct.sum()

    log_ratio = np.log(current_pct) - np.log(baseline_pct)
    psi_value = np.sum((current_pct - baseline_pct) * log_ratio)
    return float(psi_value)
