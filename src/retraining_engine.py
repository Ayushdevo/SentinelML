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


def calculate_health(config=None):
    hs = config.health_scoring if config is not None else None
    rt = config.retraining if config is not None else None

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

    drift_max = hs.drift_max_penalty if hs is not None else 40
    anom_max = hs.anomaly_max_penalty if hs is not None else 20
    anom_mult = hs.anomaly_multiplier if hs is not None else 0.25
    unc_max = hs.uncertainty_max_penalty if hs is not None else 25
    unc_mult = hs.uncertainty_multiplier if hs is not None else 0.30
    hr_max = hs.high_risk_max_penalty if hs is not None else 15
    hr_mult = hs.high_risk_multiplier if hs is not None else 1.50
    healthy_min = hs.healthy_min_score if hs is not None else 85
    watch_min = hs.watch_min_score if hs is not None else 70
    degraded_min = hs.degraded_min_score if hs is not None else 50
    score_digits = hs.score_round_digits if hs is not None else 2
    metric_digits = hs.metric_round_digits if hs is not None else 4
    top_k = hs.top_root_causes_limit if hs is not None else 5
    scoring_note = (
        hs.scoring_note
        if hs is not None
        else (
            "Heuristic monitoring score; retraining requires review and labeled validation, "
            "not automatic deployment."
        )
    )

    drift_penalty = min(drift_ratio * drift_max, drift_max)
    anomaly_penalty = min(anomaly_rate * 100 * anom_mult, anom_max)
    uncertainty_penalty = min(uncertainty_rate * 100 * unc_mult, unc_max)
    high_risk_penalty = min(high_risk_rate * 100 * hr_mult, hr_max)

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

    if health_score >= healthy_min:
        health_status = "HEALTHY"

    elif health_score >= watch_min:
        health_status = "WATCH"

    elif health_score >= degraded_min:
        health_status = "DEGRADED"

    else:
        health_status = "CRITICAL"

    # ---------------------------------
    # Retraining rules
    # ---------------------------------

    reasons = []
    if rt is None or rt.enabled:
        max_drift = rt.max_drift_ratio if rt is not None else 0.40
        max_anom = rt.max_anomaly_rate if rt is not None else 0.10
        max_unc = rt.max_uncertainty_rate if rt is not None else 0.10
        max_hr = rt.max_high_risk_rate if rt is not None else 0.02
        min_hs = rt.min_health_score if rt is not None else 70

        if drift_ratio >= max_drift:
            reasons.append(
                rt.drift_reason_message
                if rt is not None
                else "Significant drift detected across a large proportion of input features."
            )

        if anomaly_rate >= max_anom:
            reasons.append(
                rt.anomaly_reason_message
                if rt is not None
                else f"Production anomaly rate exceeded {max_anom:.0%}."
            )

        if uncertainty_rate >= max_unc:
            reasons.append(
                rt.uncertainty_reason_message
                if rt is not None
                else f"High prediction uncertainty exceeded {max_unc:.0%}."
            )

        if high_risk_rate >= max_hr:
            reasons.append(
                rt.high_risk_reason_message
                if rt is not None
                else f"High-risk prediction rate exceeded {max_hr:.0%}."
            )

        if health_score < min_hs:
            reasons.append(
                rt.health_score_reason_message
                if rt is not None
                else f"Overall model health score fell below {min_hs:.0f}."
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
    top_root_causes = dict(sorted(root_causes.items(), key=lambda item: item[1], reverse=True)[:top_k])

    # ---------------------------------
    # Final report
    # ---------------------------------

    report = {
        "production_observations": total,
        "scoring_note": scoring_note,
        "health_score": round(
            health_score,
            score_digits,
        ),
        "health_status": health_status,

        "metrics": {
            "drift_ratio": round(
                drift_ratio,
                metric_digits,
            ),
            "anomaly_rate": round(
                anomaly_rate,
                metric_digits,
            ),
            "uncertainty_rate": round(
                uncertainty_rate,
                metric_digits,
            ),
            "high_risk_rate": round(
                high_risk_rate,
                metric_digits,
            ),
            "medium_risk_rate": round(
                medium_risk_rate,
                metric_digits,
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
