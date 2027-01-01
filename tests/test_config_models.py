"""Tests for SentinelML Pydantic configuration models and validators."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import (
    AnomalyConfig,
    ApiConfig,
    DashboardConfig,
    DataGenerationConfig,
    DriftConfig,
    FeatureDriftOverride,
    FeatureSchemaEntry,
    HealthScoringConfig,
    SentinelMLConfig,
    UncertaintyConfig,
    list_config_keys,
)


def test_default_config_exposes_over_200_validated_keys() -> None:
    cfg = SentinelMLConfig()
    keys = list_config_keys(cfg)
    assert len(keys) >= 200
    assert "drift.psi_high_threshold" in keys
    assert "training.xgboost.learning_rate" in keys
    assert "features.monthly_charges.shift.loc" in keys


def test_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError):
        DriftConfig(nonexistent_knob=123)  # type: ignore[call-arg]


def test_drift_threshold_ordering_validated() -> None:
    with pytest.raises(ValidationError, match="psi_moderate_threshold"):
        DriftConfig(psi_moderate_threshold=0.25, psi_high_threshold=0.25)
    with pytest.raises(ValidationError, match="psi_moderate_threshold"):
        FeatureDriftOverride(psi_moderate_threshold=0.30, psi_high_threshold=0.20)


def test_feature_bounds_validated() -> None:
    with pytest.raises(ValidationError, match="min_value"):
        FeatureSchemaEntry(min_value=10.0, max_value=10.0)


def test_data_generation_cross_validation() -> None:
    with pytest.raises(ValidationError, match="train_split_rows"):
        DataGenerationConfig(n_samples=100, train_split_rows=100)
    with pytest.raises(ValidationError, match="n_informative"):
        DataGenerationConfig(n_features=4, n_informative=3, n_redundant=2)
    with pytest.raises(ValidationError, match="class_weights"):
        DataGenerationConfig(class_weights=(0.6, 0.6))


def test_health_scoring_weights_and_cutoffs_validated() -> None:
    with pytest.raises(ValidationError, match="sum to 100.0"):
        HealthScoringConfig(drift_max_penalty=50.0)
    with pytest.raises(ValidationError, match="Status cutoffs"):
        HealthScoringConfig(healthy_min_score=70.0, watch_min_score=75.0, degraded_min_score=50.0)


def test_uncertainty_labels_and_order_validated() -> None:
    with pytest.raises(ValidationError, match="medium_uncertainty_threshold"):
        UncertaintyConfig(medium_uncertainty_threshold=0.8, high_uncertainty_threshold=0.6)
    with pytest.raises(ValidationError, match="distinct"):
        UncertaintyConfig(low_risk_label="SAME", medium_risk_label="SAME")


def test_api_batch_bounds_and_cors_validated() -> None:
    with pytest.raises(ValidationError, match="min_batch_size"):
        ApiConfig(min_batch_size=50, max_batch_size=10)
    with pytest.raises(ValidationError, match="cors_origins"):
        SentinelMLConfig(api=ApiConfig(allow_cors=True, cors_origins=[]))


def test_dashboard_hex_color_validation() -> None:
    with pytest.raises(ValidationError, match="hex color"):
        DashboardConfig(healthy_color="green")
    assert DashboardConfig(healthy_color="#00ff88").healthy_color == "#00ff88"


def test_cross_section_validators() -> None:
    with pytest.raises(ValidationError, match="unknown feature"):
        SentinelMLConfig(
            drift=DriftConfig(
                per_feature_overrides={"does_not_exist": FeatureDriftOverride(psi_bins=20)}
            )
        )
    with pytest.raises(ValidationError, match="auto_trigger_enabled"):
        SentinelMLConfig.model_validate(
            {"retraining": {"auto_trigger_enabled": True, "require_manual_review": True}}
        )
    with pytest.raises(ValidationError, match="target_column"):
        SentinelMLConfig.model_validate({"training": {"target_column": "tenure"}})


def test_effective_drift_thresholds_resolution() -> None:
    cfg = SentinelMLConfig.model_validate(
        {
            "drift": {
                "psi_bins": 10,
                "psi_moderate_threshold": 0.10,
                "psi_high_threshold": 0.25,
                "per_feature_overrides": {
                    "monthly_charges": {"psi_bins": 20, "psi_high_threshold": 0.35}
                },
            }
        }
    )
    eff = cfg.effective_drift_thresholds("monthly_charges")
    assert eff["psi_bins"] == 20
    assert eff["psi_high_threshold"] == 0.35
    assert eff["psi_moderate_threshold"] == 0.10


@pytest.mark.parametrize("bad_value", [0, -5, 1.5, 0.0, True, False, "all"])
def test_anomaly_max_samples_rejects_invalid_values(bad_value: object) -> None:
    with pytest.raises(ValidationError, match="max_samples"):
        AnomalyConfig(max_samples=bad_value)  # type: ignore[arg-type]


@pytest.mark.parametrize("good_value", ["auto", 1, 256, 0.5, 1.0])
def test_anomaly_max_samples_accepts_valid_values(good_value: object) -> None:
    assert AnomalyConfig(max_samples=good_value).max_samples == good_value  # type: ignore[arg-type]


def test_effective_drift_thresholds_merges_feature_and_drift_overrides() -> None:
    cfg = SentinelMLConfig()
    cfg.features["monthly_charges"].drift_override = FeatureDriftOverride(
        ks_alpha=0.01,
        psi_moderate_threshold=0.05,
    )
    cfg.drift.per_feature_overrides["monthly_charges"] = FeatureDriftOverride(
        psi_bins=20,
        psi_moderate_threshold=0.12,
    )
    eff = cfg.effective_drift_thresholds("monthly_charges")
    assert eff["psi_bins"] == 20
    assert eff["psi_moderate_threshold"] == 0.12
    assert eff["ks_alpha"] == 0.01
    assert eff["psi_high_threshold"] == 0.25
