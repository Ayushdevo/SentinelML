"""Offline calibration diagnostics on explicitly aligned binary labels and probabilities.

This module reports descriptive metrics for supplied labeled observations. It
does not calibrate a model, establish causation, or infer future performance.
"""
from numbers import Integral

import numpy as np


def _numeric_vector(values, label):
    if np.ma.is_masked(values):
        raise ValueError(f"{label} must not contain masked observations")
    if isinstance(values, (list, tuple)) and any(
            isinstance(value, (bool, np.bool_)) for value in np.asarray(values, dtype=object).flat):
        raise ValueError(f"{label} must contain numbers, not booleans")
    result = np.asarray(values)
    if result.ndim != 1 or not len(result) or result.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a nonempty numeric vector")
    result = result.astype(float, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must be finite")
    return result


def calibration_report(labels, probabilities, bins=10):
    """Return Brier score, equal-width ECE, and nonempty reliability bins."""
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, Integral) or not 1 <= bins <= 1000:
        raise ValueError("bins must be an integer between 1 and 1000")
    y = _numeric_vector(labels, "Labels")
    p = _numeric_vector(probabilities, "Probabilities")
    if len(y) != len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError("Labels and probabilities must align with binary labels 0 or 1")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be between zero and one")
    assignments = np.minimum(np.searchsorted(np.arange(bins + 1, dtype=float) / bins, p, side="right") - 1, bins - 1)
    counts = np.bincount(assignments, minlength=bins)
    probability_sums = np.bincount(assignments, weights=p, minlength=bins)
    label_sums = np.bincount(assignments, weights=y, minlength=bins)
    reliability = []
    weighted_error = 0.0
    for index in np.flatnonzero(counts):
        count = int(counts[index])
        if count:
            mean_probability = float(probability_sums[index] / count)
            observed_rate = float(label_sums[index] / count)
            weighted_error += count * abs(mean_probability - observed_rate)
            reliability.append({"lower":int(index)/bins,"upper":(int(index)+1)/bins,"count":count,
                                "mean_probability":mean_probability,"observed_rate":observed_rate})
    return {"observations":len(y),"brier_score":float(np.mean((p-y)**2)),
            "expected_calibration_error":weighted_error/len(y),"bins":reliability}
