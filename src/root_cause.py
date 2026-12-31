from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from src.artifacts import write_json_atomic
from src.model_contracts import positive_class_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_model.joblib"
PRODUCTION_PATH = PROJECT_ROOT / "models" / "production_analysis.csv"
OUTPUT_PATH = PROJECT_ROOT / "models" / "root_cause_report.json"

TARGET = "churn"

NON_FEATURE_COLUMNS = {
    TARGET,
    "prediction",
    "churn_probability",
    "uncertainty",
    "high_uncertainty",
    "is_anomaly",
    "anomaly_score",
    "prediction_risk",
}


def _mean_absolute_attributions(values):
    absolute = np.abs(values)
    scale = np.max(absolute, axis=0)
    normalized = np.divide(absolute, scale, out=np.zeros_like(absolute), where=scale != 0)
    return np.mean(normalized, axis=0) * scale


def _importance_percentages(values):
    scale = np.max(values)
    if scale == 0:
        return np.zeros_like(values)
    normalized = values / scale
    return normalized / normalized.sum() * 100


def analyze_root_causes(config=None):
    exp = config.explainability if config is not None else None
    high_label = config.uncertainty.high_risk_label if config is not None else "HIGH"
    non_features = set(exp.non_feature_columns) if exp is not None else NON_FEATURE_COLUMNS
    top_k = exp.top_k_drivers if exp is not None else 5
    round_digits = exp.round_digits if exp is not None else 4
    include_global = exp.include_global_importance if exp is not None else True
    include_high = exp.include_high_risk_causes if exp is not None else True

    print("\nSENTINELML — ROOT CAUSE ANALYSIS")
    print("=" * 60)

    model = joblib.load(MODEL_PATH)
    positive_index = positive_class_index(model)
    production = pd.read_csv(PRODUCTION_PATH)

    features = [
        column
        for column in production.columns
        if column not in non_features
    ]
    if hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)
    missing = sorted(set(features) - set(production.columns))
    if missing or production.empty:
        raise ValueError(f"Production analysis is empty or missing features: {missing}")

    if "prediction_risk" not in production or not production["prediction_risk"].isin({"LOW", "MEDIUM", "HIGH"}).all():
        raise ValueError("Production prediction_risk must contain valid risk labels")

    X = production[features]
    if not features or not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Root-cause features must be numeric and nonempty")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Root-cause features must be finite")

    # --------------------------------
    # 1. SHAP Tree Explainer
    # --------------------------------

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X)

    # Select the positive churn class in the model's declared class order.
    if isinstance(shap_values, list):
        if len(shap_values) != 2:
            raise ValueError("SHAP class count does not match model classes")
        shap_values = shap_values[positive_index]

    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        # Multiclass explainers return (rows, features, classes).
        if shap_values.shape[2] != 2:
            raise ValueError("SHAP class count does not match model classes")
        shap_values = shap_values[:, :, positive_index]
    if shap_values.shape != (len(X), len(features)):
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; expected {X.shape}"
        )
    if shap_values.dtype.kind not in "iuf":
        raise ValueError("SHAP attributions must contain real numeric values")
    shap_values = shap_values.astype(float, copy=False)
    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP attributions must contain only finite values")

    # --------------------------------
    # 2. Global feature importance
    # --------------------------------

    mean_abs_shap = _mean_absolute_attributions(shap_values)

    importance = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shap": mean_abs_shap,
        }
    )

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    importance["importance_percent"] = _importance_percentages(
        importance["mean_abs_shap"].to_numpy()
    )

    # --------------------------------
    # 3. Analyze HIGH-risk predictions
    # --------------------------------

    high_risk_mask = (
        production["prediction_risk"] == high_label
    ).to_numpy()

    high_risk_count = int(
        high_risk_mask.sum()
    )

    high_risk_causes = {}

    if high_risk_count > 0:

        high_risk_shap = np.abs(
            shap_values[high_risk_mask]
        )

        high_risk_importance = _mean_absolute_attributions(high_risk_shap)
        percentages = _importance_percentages(high_risk_importance)

        for feature, percent in zip(features, percentages):
            high_risk_causes[feature] = float(percent)

        high_risk_causes = dict(
            sorted(
                high_risk_causes.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )

    # --------------------------------
    # 4. Console report
    # --------------------------------

    print(
        f"{'Feature':22}"
        f"{'SHAP Importance':>18}"
        f"{'Contribution':>16}"
    )

    print("-" * 60)

    for _, row in importance.iterrows():

        print(
            f"{row['feature']:22}"
            f"{row['mean_abs_shap']:>18.4f}"
            f"{row['importance_percent']:>15.2f}%"
        )

    print("\n" + "=" * 60)

    print(
        f"HIGH-risk observations analysed: "
        f"{high_risk_count}"
    )

    if high_risk_count:

        print("\nTop causes for HIGH-risk predictions:")

        for feature, percent in list(
            high_risk_causes.items()
        )[:top_k]:

            print(
                f"  {feature:22} "
                f"{percent:6.2f}%"
            )

    # --------------------------------
    # 5. Save report
    # --------------------------------

    report = {
        "high_risk_observations": high_risk_count,
        "global_feature_importance": (
            {
                row["feature"]: round(
                    float(row["importance_percent"]),
                    round_digits,
                )
                for _, row in importance.iterrows()
            }
            if include_global
            else {}
        ),
        "high_risk_root_causes": (
            {
                feature: round(percent, round_digits)
                for feature, percent in high_risk_causes.items()
            }
            if include_high
            else {}
        ),
    }

    write_json_atomic(OUTPUT_PATH, report)

    print(
        "\nReport saved →",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    analyze_root_causes()
