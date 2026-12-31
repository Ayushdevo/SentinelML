from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from src.artifacts import write_csv_atomic
from src.model_contracts import binary_probabilities, positive_class_index, model_feature_order
from src.drift_detector import read_drift_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = PROJECT_ROOT / "data" / "reference.csv"
PRODUCTION_PATH = PROJECT_ROOT / "data" / "production.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_model.joblib"
OUTPUT_PATH = PROJECT_ROOT / "models" / "production_analysis.csv"

TARGET = "churn"


def analyze_production(config=None):
    anom_cfg = config.anomaly if config is not None else None
    unc_cfg = config.uncertainty if config is not None else None
    target = config.training.target_column if config is not None else TARGET
    decision_threshold = unc_cfg.decision_threshold if unc_cfg is not None else 0.5
    high_uncertainty_threshold = (
        unc_cfg.high_uncertainty_threshold if unc_cfg is not None else 0.60
    )
    low_label = unc_cfg.low_risk_label if unc_cfg is not None else "LOW"
    medium_label = unc_cfg.medium_risk_label if unc_cfg is not None else "MEDIUM"
    high_label = unc_cfg.high_risk_label if unc_cfg is not None else "HIGH"

    reference = read_drift_inputs(REFERENCE_PATH)
    production = read_drift_inputs(PRODUCTION_PATH)
    model = joblib.load(MODEL_PATH)
    positive_index = positive_class_index(model)

    features = model_feature_order(model, [
        column for column in reference.columns if column != target
    ])
    for name, frame in (("Reference", reference), ("Production", production)):
        missing = sorted(set(features) - set(frame.columns))
        if missing:
            raise ValueError(f"{name} data is missing model features: {', '.join(missing)}")
        unexpected = sorted(set(frame.columns) - set(features) - {TARGET})
        if unexpected:
            raise ValueError(f"{name} data has unexpected features: {', '.join(unexpected)}")
        if frame.empty:
            raise ValueError(f"{name} data has no rows")

    if not features or len(set(features)) != len(features):
        raise ValueError("Model features must be nonempty and unique")
    X_reference = reference[features]
    X_production = production[features]
    for name, frame in (("Reference", X_reference), ("Production", X_production)):
        if not all(pd.api.types.is_numeric_dtype(dtype)
                   and not pd.api.types.is_bool_dtype(dtype)
                   and not pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
            raise ValueError(f"{name} features must be numeric")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{name} features contain missing or infinite values")

    # ----------------------------
    # 1. Scale features
    # ----------------------------
    if anom_cfg is None or anom_cfg.scaler == "standard":
        scaler = StandardScaler(
            with_mean=anom_cfg.scale_with_mean if anom_cfg is not None else True,
            with_std=anom_cfg.scale_with_std if anom_cfg is not None else True,
        )
        X_ref_scaled = scaler.fit_transform(X_reference)
        X_prod_scaled = scaler.transform(X_production)
    else:
        X_ref_scaled = X_reference.to_numpy(dtype=float)
        X_prod_scaled = X_production.to_numpy(dtype=float)

    # ----------------------------
    # 2. Isolation Forest
    # ----------------------------
    detector = IsolationForest(
        n_estimators=anom_cfg.n_estimators if anom_cfg is not None else 300,
        contamination=anom_cfg.contamination if anom_cfg is not None else 0.05,
        max_samples=anom_cfg.max_samples if anom_cfg is not None else "auto",
        max_features=anom_cfg.max_features if anom_cfg is not None else 1.0,
        bootstrap=anom_cfg.bootstrap if anom_cfg is not None else False,
        random_state=anom_cfg.random_state if anom_cfg is not None else 42,
        n_jobs=anom_cfg.n_jobs if anom_cfg is not None else None,
    )

    detector.fit(X_ref_scaled)

    anomaly_prediction = detector.predict(X_prod_scaled)

    anomaly_score = detector.decision_function(
        X_prod_scaled
    )

    # IsolationForest:
    # -1 = anomaly
    #  1 = normal

    production["is_anomaly"] = (
        anomaly_prediction == -1
    ).astype(int)

    production["anomaly_score"] = anomaly_score

    # ----------------------------
    # 3. Model predictions
    # ----------------------------
    class_probabilities = binary_probabilities(model.predict_proba(X_production), len(production))
    probabilities = class_probabilities[:, positive_index]

    predictions = (
        probabilities >= decision_threshold
    ).astype(int)

    production["prediction"] = predictions
    production["churn_probability"] = probabilities

    # ----------------------------
    # 4. Prediction uncertainty
    # ----------------------------
    # Highest uncertainty occurs near probability = 0.5.
    #
    # uncertainty:
    # 0 = very confident
    # 1 = maximally uncertain

    uncertainty = 1 - (
        np.abs(probabilities - 0.5) * 2
    )

    production["uncertainty"] = uncertainty

    production["high_uncertainty"] = (
        uncertainty >= high_uncertainty_threshold
    ).astype(int)

    # ----------------------------
    # 5. Combined risk
    # ----------------------------

    high_cond = (
        (production["is_anomaly"] == 1) | (production["high_uncertainty"] == 1)
        if (unc_cfg is not None and unc_cfg.high_risk_operator == "or")
        else (production["is_anomaly"] == 1) & (production["high_uncertainty"] == 1)
    )
    production["prediction_risk"] = np.select(
        [
            high_cond,
            (
                (production["is_anomaly"] == 1)
                | (production["high_uncertainty"] == 1)
            ),
        ],
        [
            high_label,
            medium_label,
        ],
        default=low_label,
    )

    # ----------------------------
    # Save results
    # ----------------------------

    write_csv_atomic(OUTPUT_PATH, production)

    # ----------------------------
    # Summary
    # ----------------------------

    total = len(production)

    anomalies = int(
        production["is_anomaly"].sum()
    )

    uncertain = int(
        production["high_uncertainty"].sum()
    )

    risk_counts = (
        production["prediction_risk"]
        .value_counts()
        .to_dict()
    )

    print("\nSENTINELML — PRODUCTION RISK ANALYSIS")
    print("=" * 55)

    print(f"Production observations : {total}")
    print(
        f"Anomalies detected      : "
        f"{anomalies} ({anomalies / total:.2%})"
    )

    print(
        f"Uncertain predictions   : "
        f"{uncertain} ({uncertain / total:.2%})"
    )

    print("\nPrediction Risk")

    print(
        f"HIGH   : {risk_counts.get('HIGH', 0)}"
    )

    print(
        f"MEDIUM : {risk_counts.get('MEDIUM', 0)}"
    )

    print(
        f"LOW    : {risk_counts.get('LOW', 0)}"
    )

    print("=" * 55)

    print(
        "\nSaved →",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    analyze_production()

