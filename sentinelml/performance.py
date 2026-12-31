"""Offline binary classification metrics for delayed labels."""
from numbers import Integral, Real

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sentinelml.calibration import _numeric_vector


def compare_performance(reference_labels, reference_probabilities, current_labels, current_probabilities, *, threshold=0.5):
    """Descriptive current-minus-reference changes, preserving undefined metrics."""
    reference = performance_report(reference_labels, reference_probabilities, threshold=threshold)
    current = performance_report(current_labels, current_probabilities, threshold=threshold)
    names = ("prevalence", "positive_prediction_rate", "accuracy", "precision", "recall",
             "specificity", "f1", "balanced_accuracy", "roc_auc", "average_precision")
    delta = {name: (current[name] - reference[name]
                    if current[name] is not None and reference[name] is not None else None)
             for name in names}
    return {"reference": reference, "current": current, "current_minus_reference": delta}


def cohort_performance_report(labels, probabilities, groups, *, threshold=0.5, min_group_size=20):
    """Descriptive per-cohort metrics; suppression is not a privacy guarantee."""
    if (isinstance(min_group_size, (bool, np.bool_)) or not isinstance(min_group_size, Integral)
            or min_group_size < 2):
        raise ValueError("min_group_size must be an integer of at least two")
    overall = performance_report(labels, probabilities, threshold=threshold)
    y, p = np.asarray(labels), np.asarray(probabilities)
    if np.ma.is_masked(groups):
        raise ValueError("Cohort labels must not be masked")
    group_labels = np.asarray(groups, dtype=object)
    if group_labels.shape != y.shape or not all(isinstance(item, str) and item.strip() for item in group_labels):
        raise ValueError("Cohort labels must be nonempty strings aligned with observations")
    cohorts = {}
    for index, group in enumerate(group_labels):
        cohorts.setdefault(group, []).append(index)
    rows = []
    omitted_groups = omitted_rows = 0
    for group, indices in sorted(cohorts.items()):
        if len(indices) < min_group_size:
            omitted_groups += 1
            omitted_rows += len(indices)
            continue
        rows.append({"cohort": group, "metrics": performance_report(y[indices], p[indices], threshold=threshold)})
    return {"overall": overall, "cohorts": rows, "minimum_cohort_size": int(min_group_size),
            "omitted_cohorts": omitted_groups, "omitted_observations": omitted_rows}


def performance_report(labels, probabilities, *, threshold=0.5):
    """Evaluate a supplied operating point; no fitting or threshold selection."""
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Threshold must be a finite probability between zero and one")
    y = _numeric_vector(labels, "Labels")
    p = _numeric_vector(probabilities, "Probabilities")
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Labels and probabilities must align with binary labels 0 or 1")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be between zero and one")
    predicted = p >= threshold
    actual = y == 1
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = len(y) - tp - fp - fn
    def ratio(a, b):
        return a / b if b else None

    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    both_classes = recall is not None and specificity is not None
    return {"observations": len(y), "threshold": float(threshold),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
            "prevalence": (tp + fn) / len(y), "positive_prediction_rate": (tp + fp) / len(y),
            "accuracy": (tp + tn) / len(y), "precision": ratio(tp, tp + fp), "recall": recall,
            "specificity": specificity, "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": (recall + specificity) / 2 if both_classes else None,
            "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
            "average_precision": float(average_precision_score(y, p)) if both_classes else None}
