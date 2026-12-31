"""Validate fitted model metadata before using it to select prediction inputs."""
from numbers import Real
from collections.abc import Mapping, Set

import numpy as np


def positive_class_index(model):
    try:
        raw = model.classes_
        if isinstance(raw, (str, bytes, Mapping, Set)) or np.ma.is_masked(raw):
            raise TypeError("ordered class metadata required")
        classes = list(raw)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Model must expose binary churn classes 0 and 1") from exc
    if (
        len(classes) != 2
        or any(isinstance(label, bool) or not isinstance(label, Real)
               or label not in (0, 1) for label in classes)
        or set(classes) != {0, 1}
    ):
        raise ValueError("Model must expose binary churn classes 0 and 1")
    return classes.index(1)


def model_feature_order(model, expected):
    if isinstance(expected, (str, bytes, Mapping, Set)) or np.ma.is_masked(expected):
        raise ValueError("Expected feature schema must contain unique nonempty names")
    try:
        expected = list(expected)
    except TypeError as exc:
        raise ValueError("Expected feature schema must contain unique nonempty names") from exc
    if (not expected or not all(isinstance(name, str) and name.strip() for name in expected)
            or len(set(expected)) != len(expected)):
        raise ValueError("Expected feature schema must contain unique nonempty names")
    if not hasattr(model, "feature_names_in_"):
        return expected
    if isinstance(model.feature_names_in_, (str, bytes, Mapping, Set)) or np.ma.is_masked(model.feature_names_in_):
        raise ValueError("Model feature names do not match prediction schema")
    try:
        names = list(model.feature_names_in_)
    except TypeError as exc:
        raise ValueError("Model feature names do not match prediction schema") from exc
    if (
        len(names) != len(expected)
        or not all(isinstance(name, str) for name in names)
        or set(names) != set(expected)
    ):
        raise ValueError("Model feature names do not match prediction schema")
    return names



def binary_probabilities(raw, rows):
    """Validate two-class probability rows without coercing mixed booleans."""
    message = "Model returned invalid class probabilities"
    try:
        if np.ma.is_masked(raw):
            raise ValueError(message)
        values = np.asarray(raw)
        if values.dtype.kind not in "iuf" or values.shape != (rows, 2):
            raise ValueError(message)
        if isinstance(raw, (list, tuple)):
            # Nested Python sequences can promote booleans to numeric dtype.
            types = np.asarray(raw, dtype=object)
            if any(isinstance(value, (bool, np.bool_)) for value in types.flat):
                raise ValueError(message)
        values = values.astype(float, copy=False)
        if (not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1))
                or not np.allclose(values.sum(axis=1), 1.0, rtol=0, atol=1e-6)):
            raise ValueError(message)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    return values
