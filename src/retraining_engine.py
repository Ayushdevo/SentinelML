import math
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from src.artifacts import read_json, write_json_atomic
from src.drift_detector import read_drift_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIFT_PATH = PROJECT_ROOT / "models" / "drift_report.json"
ROOT_CAUSE_PATH = PROJECT_ROOT / "models" / "root_cause_report.json"
PRODUCTION_PATH = PROJECT_ROOT / "models" / "production_analysis.csv"
OUTPUT_PATH = PROJECT_ROOT / "models" / "model_health_report.json"


def read_monitoring_report(path, label):
    try:
        return read_json(path)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def calculate_health():

    drift_report = read_monitoring_report(DRIFT_PATH, "Drift report")
    root_cause_report = read_monitoring_report(ROOT_CAUSE_PATH, "Root-cause contributions report")
    production = read_drift_inputs(PRODUCTION_PATH)

    total = len(production)
    if total == 0:
        raise ValueError("Cannot calculate model health without production observations")
    required = {"is_anomaly", "high_uncertainty", "prediction_risk"}
    missing = required - set(production.columns)
    if missing:
        raise ValueError(f"Production analysis is missing columns: {sorted(missing)}")
    for flag in ("is_anomaly", "high_uncertainty"):
        numeric = pd.to_numeric(production[flag], errors="coerce")
        if not numeric.isin([0, 1]).all():
            raise ValueError(f"Production flag {flag!r} must contain only 0 or 1")
        production[flag] = numeric.astype(int)
    if not production["prediction_risk"].isin({"LOW", "MEDIUM", "HIGH"}).all():
        raise ValueError("Production prediction_risk contains unknown or missing labels")

    anomaly = production["is_anomaly"].eq(1)
    uncertain = production["high_uncertainty"].eq(1)
    expected_risk = np.select(
        [anomaly & uncertain, anomaly | uncertain],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )
    if not production["prediction_risk"].eq(expected_risk).all():
        raise ValueError("Production risk labels are inconsistent with anomaly and uncertainty flags")

    anomaly_rate = (
        production["is_anomaly"].mean()
    )

    uncertainty_rate = (
        production["high_uncertainty"].mean()
    )

    high_risk_rate = (
        production["prediction_risk"]
        .eq("HIGH")
        .mean()
    )

    medium_risk_rate = (
        production["prediction_risk"]
        .eq("MEDIUM")
        .mean()
    )

    features = drift_report.get("features") if isinstance(drift_report, dict) else None
    listed = drift_report.get("drifted_features") if isinstance(drift_report, dict) else None
    if (not isinstance(features, dict) or not features
        or not isinstance(listed, list)
        or not all(isinstance(name, str) for name in listed)
        or not all(isinstance(values, dict) and isinstance(values.get("status"), str)
                   and values.get("status") in {"STABLE", "LOW", "MODERATE", "HIGH"}
                   for values in features.values())):
        raise ValueError("Drift report must contain valid feature statuses and a drifted-feature list")
    drifted_features = drift_report.get("number_of_drifted_features")
    total_features = len(features)
    expected_drifted = {name for name, values in features.items() if values["status"] in {"MODERATE", "HIGH"}}
    overall = drift_report.get("overall_drift_detected", bool(expected_drifted))
    if (isinstance(drifted_features, bool)
        or not isinstance(drifted_features, int)
        or drifted_features != len(listed) or len(set(listed)) != len(listed)
        or set(listed) != expected_drifted
        or not isinstance(overall, bool) or overall != bool(expected_drifted)):
        raise ValueError("Drift report counts and feature statuses are inconsistent")

    drift_ratio = (
        drifted_features / total_features
        if total_features
        else 0
    )

    # ---------------------------------
    # Health penalty calculation
    # ---------------------------------

    drift_penalty = min(
        drift_ratio * 40,
        40
    )

    anomaly_penalty = min(
        anomaly_rate * 100 * 0.25,
        20
    )

    uncertainty_penalty = min(
        uncertainty_rate * 100 * 0.30,
        25
    )

    high_risk_penalty = min(
        high_risk_rate * 100 * 1.50,
        15
    )

    total_penalty = (
        drift_penalty
        + anomaly_penalty
        + uncertainty_penalty
        + high_risk_penalty
    )

    health_score = max(
        0,
        100 - total_penalty
    )

    # ---------------------------------
    # Health classification
    # ---------------------------------

    if health_score >= 85:
        health_status = "HEALTHY"

    elif health_score >= 70:
        health_status = "WATCH"

    elif health_score >= 50:
        health_status = "DEGRADED"

    else:
        health_status = "CRITICAL"

    # ---------------------------------
    # Retraining rules
    # ---------------------------------

    reasons = []

    if drift_ratio >= 0.40:
        reasons.append(
            "Significant drift detected across "
            "a large proportion of input features."
        )

    if anomaly_rate >= 0.10:
        reasons.append(
            "Production anomaly rate exceeded 10%."
        )

    if uncertainty_rate >= 0.10:
        reasons.append(
            "High prediction uncertainty exceeded 10%."
        )

    if high_risk_rate >= 0.02:
        reasons.append(
            "High-risk prediction rate exceeded 2%."
        )

    if health_score < 70:
        reasons.append(
            "Overall model health score fell below 70."
        )

    retraining_recommended = (
        len(reasons) > 0
    )

    # ---------------------------------
    # Root-cause summary
    # ---------------------------------

    if not isinstance(root_cause_report, dict):
        raise ValueError("Root-cause report must be an object")
    root_causes = root_cause_report.get("high_risk_root_causes", {})
    if not isinstance(root_causes, dict):
        raise ValueError("Root-cause contributions must be an object")
    if high_risk_rate > 0 and not root_causes:
        raise ValueError("Missing high-risk root-cause contributions for production observations")
    if high_risk_rate == 0 and root_causes:
        raise ValueError("Stale high-risk root-cause contributions without high-risk observations")
    for contribution in root_causes.values():
        if isinstance(contribution, bool) or not isinstance(contribution, Real):
            raise ValueError("Root-cause contributions must be finite percentages between 0 and 100")
        try:
            valid = math.isfinite(contribution) and 0 <= contribution <= 100
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Root-cause contributions must be finite percentages between 0 and 100")
    if "high_risk_observations" in root_cause_report:
        count = root_cause_report["high_risk_observations"]
        if (isinstance(count, bool) or not isinstance(count, int)
            or count != int(production["prediction_risk"].eq("HIGH").sum())):
            raise ValueError("Root-cause observation count does not match production analysis")
    top_root_causes = dict(sorted(root_causes.items(), key=lambda item: item[1], reverse=True)[:5])

    # ---------------------------------
    # Final report
    # ---------------------------------

    report = {
        "production_observations": total,
        "scoring_note": (
            "Heuristic monitoring score; retraining requires review and labeled validation, "
            "not automatic deployment."
        ),
        "health_score": round(
            health_score,
            2,
        ),
        "health_status": health_status,

        "metrics": {
            "drift_ratio": round(
                drift_ratio,
                4,
            ),
            "anomaly_rate": round(
                anomaly_rate,
                4,
            ),
            "uncertainty_rate": round(
                uncertainty_rate,
                4,
            ),
            "high_risk_rate": round(
                high_risk_rate,
                4,
            ),
            "medium_risk_rate": round(
                medium_risk_rate,
                4,
            ),
        },

        "drift": {
            "drifted_features":
                drift_report[
                    "drifted_features"
                ],

            "number_of_drifted_features":
                drifted_features,

            "total_features":
                total_features,
        },

        "top_high_risk_drivers":
            top_root_causes,

        "retraining": {
            "recommended":
                retraining_recommended,

            "reasons":
                reasons,
        },
    }

    write_json_atomic(OUTPUT_PATH, report)

    # ---------------------------------
    # Console output
    # ---------------------------------

    print("\nSENTINELML — MODEL HEALTH")
    print("=" * 60)

    print(
        f"Health Score        : "
        f"{health_score:.2f}/100"
    )

    print(
        f"Health Status       : "
        f"{health_status}"
    )

    print(
        f"Drifted Features    : "
        f"{drifted_features}/{total_features}"
    )

    print(
        f"Anomaly Rate        : "
        f"{anomaly_rate:.2%}"
    )

    print(
        f"Uncertainty Rate    : "
        f"{uncertainty_rate:.2%}"
    )

    print(
        f"HIGH Risk Rate      : "
        f"{high_risk_rate:.2%}"
    )

    print(
        f"MEDIUM Risk Rate    : "
        f"{medium_risk_rate:.2%}"
    )

    print("-" * 60)

    if retraining_recommended:

        print(
            "RETRAINING RECOMMENDATION: "
            "REVIEW / RETRAIN"
        )

        print("\nReasons:")

        for reason in reasons:
            print(f"  - {reason}")

    else:

        print(
            "RETRAINING RECOMMENDATION: "
            "NOT REQUIRED"
        )

    print("\nTop HIGH-risk drivers:")

    for feature, contribution in (
        top_root_causes.items()
    ):

        print(
            f"  {feature:22} "
            f"{contribution:6.2f}%"
        )

    print("=" * 60)

    print(
        "\nSaved →",
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    calculate_health()
