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
        # Large opposite-sign values can overflow percentile interpolation or
        # linspace subtraction. Positive scaling preserves bucket membership.
        scale = max(np.max(np.abs(baseline)), np.max(np.abs(current)))
        if scale > 1e150:
            baseline = baseline / scale
            current = current / scale

        # Count-valued features need separate buckets even when reference
        # quantiles merge distinct observed categories.
        combined = np.unique(np.concatenate((baseline, current)))
        if 2 <= len(combined) <= num_buckets and np.all(combined == np.floor(combined)):
            baseline_counts = np.bincount(np.searchsorted(combined, baseline), minlength=len(combined))
            current_counts = np.bincount(np.searchsorted(combined, current), minlength=len(combined))
        else:
            quantiles = np.linspace(0, 100, num_buckets + 1)
            bins = np.unique(np.percentile(baseline, quantiles))
            if len(bins) < 3:
                low = min(baseline.min(), current.min())
                high = max(baseline.max(), current.max())
                if low == high:
                    return 0.0
                bins = np.unique(np.linspace(low, high, num_buckets + 1))
            if len(bins) == 2:
                bins = np.array([-np.inf, bins[-1], np.inf])
            else:
                bins[0], bins[-1] = -np.inf, np.inf
            baseline_counts, _ = np.histogram(baseline, bins=bins)
            current_counts, _ = np.histogram(current, bins=bins)

    baseline_pct = baseline_counts / len(baseline)
    current_pct = current_counts / len(current)

    baseline_pct = np.clip(baseline_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)
    baseline_pct /= baseline_pct.sum()
    current_pct /= current_pct.sum()

    log_ratio = np.log(current_pct) - np.log(baseline_pct)
    psi_value = np.sum((current_pct - baseline_pct) * log_ratio)
    return float(psi_value)
