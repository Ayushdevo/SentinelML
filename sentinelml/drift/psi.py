from numbers import Integral

import numpy as np
from sentinelml.drift.sanitizer import DataSanitizer, finite_real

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


def _interpolate_edges(left, right, fraction):
    """Interpolate finite edges without subtracting opposite-sign extremes."""
    left, right, fraction = np.broadcast_arrays(left, right, fraction)
    result = np.empty_like(fraction, dtype=float)
    same_sign = np.signbit(left) == np.signbit(right)
    result[same_sign] = (left[same_sign]
                         + (right[same_sign] - left[same_sign]) * fraction[same_sign])
    opposite = ~same_sign
    result[opposite] = (left[opposite] * (1 - fraction[opposite])
                        + right[opposite] * fraction[opposite])
    return result


def _reference_edges(reference, count):
    """Derive finite quantile boundaries solely from the reference distribution."""
    ordered = np.sort(reference)
    positions = np.linspace(0, len(ordered) - 1, count + 1)
    lower = np.floor(positions).astype(int)
    upper = np.ceil(positions).astype(int)
    edges = np.unique(_interpolate_edges(ordered[lower], ordered[upper], positions - lower))
    if len(edges) < 3:
        edges = np.unique(_interpolate_edges(ordered[0], ordered[-1], np.linspace(0, 1, count + 1)))
    if len(edges) == 2:
        return np.array([-np.inf, edges[-1], np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _population_counts(baseline, current, num_buckets):
    constant_counts = _constant_reference_counts(baseline, current)
    if constant_counts is not None:
        return constant_counts
    combined = np.unique(np.concatenate((baseline, current)))
    if (2 <= len(combined) <= num_buckets
            and np.all(np.abs(combined) <= 2**53 - 1)
            and np.all(combined == np.floor(combined))):
        return (
            np.bincount(np.searchsorted(combined, baseline), minlength=len(combined)),
            np.bincount(np.searchsorted(combined, current), minlength=len(combined)),
        )
    bins = _reference_edges(baseline, num_buckets)
    return np.histogram(baseline, bins=bins)[0], np.histogram(current, bins=bins)[0]


def calculate_psi(baseline: np.ndarray, current: np.ndarray, num_buckets: int = 10, epsilon: float = 1e-4) -> float:
    """Calculates the Population Stability Index between baseline and current data distributions."""
    if isinstance(num_buckets, bool) or not isinstance(num_buckets, Integral) or num_buckets < 2:
        raise ValueError("num_buckets must be an integer of at least two")
    if not finite_real(epsilon) or not 0 < float(epsilon) < 1:
        raise ValueError("epsilon must be finite and strictly between zero and one")
    epsilon = float(epsilon)
    baseline, current = DataSanitizer.sanitize_arrays(baseline, current)

    baseline_counts, current_counts = _population_counts(baseline, current, num_buckets)

    baseline_pct = baseline_counts / len(baseline)
    current_pct = current_counts / len(current)

    baseline_pct = np.clip(baseline_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)
    baseline_pct /= baseline_pct.sum()
    current_pct /= current_pct.sum()

    log_ratio = np.log(current_pct) - np.log(baseline_pct)
    psi_value = np.sum((current_pct - baseline_pct) * log_ratio)
    return float(psi_value)

