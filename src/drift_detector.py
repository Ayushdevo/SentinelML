import csv
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sentinelml.drift.psi import _constant_reference_counts, _reference_edges
from sentinelml.drift.sanitizer import finite_real
from src.artifacts import write_json_atomic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = PROJECT_ROOT / "data" / "reference.csv"
PRODUCTION_PATH = PROJECT_ROOT / "data" / "production.csv"
OUTPUT_PATH = PROJECT_ROOT / "models" / "drift_report.json"

TARGET = "churn"


def calculate_psi(expected, actual, bins=10):
    """
    Population Stability Index (PSI).

    PSI < 0.10  -> Stable
    PSI 0.10-0.25 -> Moderate drift
    PSI >= 0.25 -> Significant drift
    """

    for sample in (expected, actual):
        if np.ma.is_masked(sample):
            raise ValueError("PSI samples must not contain masked values")
        if isinstance(sample, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_)) for value in np.asarray(sample, dtype=object).flat):
            raise ValueError("PSI samples must be numeric, not boolean")
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.dtype.kind not in "iuf" or actual.dtype.kind not in "iuf":
        raise ValueError("PSI samples must be real numeric values")
    if np.iscomplexobj(expected) or np.iscomplexobj(actual):
        raise ValueError("PSI samples must be real-valued")
    expected = expected.astype(float, copy=False)
    actual = actual.astype(float, copy=False)
    if expected.ndim != 1 or actual.ndim != 1:
        raise ValueError("PSI samples must be one-dimensional")
    if not len(expected) or not len(actual):
        raise ValueError("PSI requires nonempty reference and production samples")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("PSI requires finite numeric values")
    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 2:
        raise ValueError("PSI bins must be an integer of at least two")
    constant_counts = _constant_reference_counts(expected, actual)
    if constant_counts is not None:
        expected_counts, actual_counts = constant_counts
    else:
        # A low-cardinality count feature needs one bin per observed integer.
        # Quantile edges otherwise merge adjacent categories when ties are frequent.
        combined = np.unique(np.concatenate((expected, actual)))
        if (2 <= len(combined) <= bins
                and np.all(np.abs(combined) <= 2**53 - 1)
                and np.all(combined == np.floor(combined))):
            expected_counts = np.bincount(np.searchsorted(combined, expected), minlength=len(combined))
            actual_counts = np.bincount(np.searchsorted(combined, actual), minlength=len(combined))
        else:
            breakpoints = _reference_edges(expected, bins)
            expected_counts, _ = np.histogram(expected, bins=breakpoints)
            actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Prevent division by zero
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    expected_pct /= expected_pct.sum()
    actual_pct /= actual_pct.sum()

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return float(psi)


def classify_drift(psi, p_value):
    """
    Combine PSI magnitude with KS statistical significance.
    """

    if not finite_real(psi) or psi < 0:
        raise ValueError("PSI must be finite and nonnegative")
    if not finite_real(p_value) or not 0 <= p_value <= 1:
        raise ValueError("KS p-value must be finite and between zero and one")

    if psi >= 0.25:
        return "HIGH"

    if psi >= 0.10:
        return "MODERATE"

    if p_value < 0.05:
        return "LOW"

    return "STABLE"


def adjust_p_values_holm(p_values):
    message = "KS p-values must be a one-dimensional sequence between zero and one"
    if np.ma.is_masked(p_values):
        raise ValueError(message)
    raw = np.asarray(p_values)
    if (raw.dtype.kind not in "iuf" or
            (isinstance(p_values, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_)) for value in np.asarray(p_values, dtype=object).flat))):
        raise ValueError(message)
    p_values = raw.astype(float, copy=False)
    if (
        p_values.ndim != 1
        or not np.isfinite(p_values).all()
        or np.any((p_values < 0) | (p_values > 1))
    ):
        raise ValueError("KS p-values must be a one-dimensional sequence between zero and one")
    if not len(p_values):
        return []

    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted.tolist()


def read_drift_inputs(path):
    """Inspect the original header before pandas can rename duplicate columns."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next((row for row in reader if row and not (len(row) == 1 and not row[0].strip())), [])
            if not header or any(not cell.strip() for cell in header):
                raise ValueError(f"{Path(path).name} requires a header with named columns")
            if len(set(header)) != len(header):
                raise ValueError(f"{Path(path).name} contains duplicate columns")
            if any("\x00" in field for field in header):
                raise ValueError(f"{Path(path).name} contains a NUL character in the header")
            for row in reader:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                if len(row) != len(header):
                    raise ValueError(f"{Path(path).name} row {reader.line_num} does not match the header width")
                if any("\x00" in field for field in row):
                    raise ValueError(f"{Path(path).name} row {reader.line_num} contains a NUL character")
        except csv.Error as exc:
            raise ValueError(f"{Path(path).name} contains malformed CSV") from exc
        stream.seek(0)
        return pd.read_csv(stream)


def detect_drift():
    reference = read_drift_inputs(REFERENCE_PATH)
    production = read_drift_inputs(PRODUCTION_PATH)
    if TARGET not in reference.columns:
        raise ValueError(f"Reference data is missing target column: {TARGET}")

    features = [
        column
        for column in reference.columns
        if column != TARGET
    ]
    if not features:
        raise ValueError("Reference data has no feature columns")
    missing = sorted(set(features) - set(production.columns))
    if missing:
        raise ValueError(f"Production data is missing features: {', '.join(missing)}")
    unexpected = sorted(set(production.columns) - set(features) - {TARGET})
    if unexpected:
        raise ValueError(
            f"Production data contains unexpected columns: {', '.join(unexpected)}"
        )

    feature_statistics = {}

    print("\nSENTINELML — DRIFT ANALYSIS")
    print("=" * 72)

    print(
        f"{'Feature':22}"
        f"{'PSI':>10}"
        f"{'KS':>10}"
        f"{'Holm p-value':>14}"
        f"{'Status':>14}"
    )

    print("-" * 72)

    for feature in features:
        if not (
            pd.api.types.is_numeric_dtype(reference[feature])
            and pd.api.types.is_numeric_dtype(production[feature])
        ):
            raise ValueError(f"Feature {feature!r} must be numeric in both datasets")

        ref_values = reference[feature].dropna()
        prod_values = production[feature].dropna()
        if ref_values.empty or prod_values.empty:
            raise ValueError(f"Feature {feature!r} has no usable samples")

        psi = calculate_psi(
            ref_values,
            prod_values,
        )

        ks_statistic, p_value = ks_2samp(
            ref_values,
            prod_values,
        )

        missing_shift = abs(
            reference[feature].isna().mean() - production[feature].isna().mean()
        )
        feature_statistics[feature] = {
            "reference_count": int(len(ref_values)),
            "production_count": int(len(prod_values)),
            "reference_missing_rate": float(reference[feature].isna().mean()),
            "production_missing_rate": float(production[feature].isna().mean()),
            "missing_rate_shift": float(missing_shift),
            "psi": float(psi),
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
        }

    adjusted_p_values = adjust_p_values_holm(
        [values["p_value"] for values in feature_statistics.values()]
    )
    report = {}
    for (feature, values), adjusted_p_value in zip(
        feature_statistics.items(), adjusted_p_values
    ):
        status = classify_drift(values["psi"], adjusted_p_value)
        missing_shift = values["missing_rate_shift"]
        if missing_shift >= 0.10 and status in {"STABLE", "LOW"}:
            status = "MODERATE"

        report[feature] = {
            "reference_count": values["reference_count"],
            "production_count": values["production_count"],
            "reference_missing_rate": round(values["reference_missing_rate"], 6),
            "production_missing_rate": round(values["production_missing_rate"], 6),
            "missing_rate_shift": round(float(missing_shift), 6),
            "psi": round(values["psi"], 6),
            "ks_statistic": round(values["ks_statistic"], 6),
            "p_value": values["p_value"],
            "adjusted_p_value": adjusted_p_value,
            "status": status,
        }

        print(
            f"{feature:22}"
            f"{values['psi']:>10.4f}"
            f"{values['ks_statistic']:>10.4f}"
            f"{adjusted_p_value:>14.6f}"
            f"{status:>14}"
        )

    drifted_features = [
        feature
        for feature, values in report.items()
        if values["status"] in {"MODERATE", "HIGH"}
    ]

    overall_drift = len(drifted_features) > 0

    final_report = {
        "overall_drift_detected": overall_drift,
        "drifted_features": drifted_features,
        "number_of_drifted_features": len(
            drifted_features
        ),
        "features": report,
    }

    write_json_atomic(OUTPUT_PATH, final_report)

    print("=" * 72)

    if overall_drift:
        print("\n⚠ DATA DRIFT DETECTED")
        print(
            "Drifted features:",
            ", ".join(drifted_features),
        )
    else:
        print("\n✓ No significant data drift detected.")

    print(
        "\nReport saved →",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    detect_drift()

