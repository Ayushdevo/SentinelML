"""Typed, validated Pydantic configuration models for SentinelML."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FEATURE_NAMES: Tuple[str, ...] = (
    "tenure",
    "monthly_charges",
    "usage_hours",
    "support_calls",
    "late_payments",
    "contract_score",
    "engagement_score",
    "service_count",
)

DEFAULT_NON_FEATURE_COLUMNS: Tuple[str, ...] = (
    "churn",
    "prediction",
    "churn_probability",
    "uncertainty",
    "high_uncertainty",
    "is_anomaly",
    "anomaly_score",
    "prediction_risk",
)


class _StrictModel(BaseModel):
    """Base configuration model rejecting unknown fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class PathsConfig(_StrictModel):
    """Filesystem locations for datasets, trained artifacts, and reports."""

    data_dir: str = Field(default="data", description="Directory containing input datasets.")
    models_dir: str = Field(default="models", description="Directory for trained models and reports.")
    reference_csv: str = Field(default="data/reference.csv", description="Reference dataset CSV path.")
    production_csv: str = Field(default="data/production.csv", description="Production dataset CSV path.")
    baseline_model_joblib: str = Field(
        default="models/baseline_model.joblib", description="Serialized baseline model (joblib)."
    )
    baseline_model_json: str = Field(
        default="models/baseline_model.json", description="XGBoost native JSON booster path."
    )
    baseline_metrics_json: str = Field(
        default="models/baseline_metrics.json", description="Held-out baseline metrics JSON path."
    )
    drift_report_json: str = Field(
        default="models/drift_report.json", description="Feature drift report JSON path."
    )
    production_analysis_csv: str = Field(
        default="models/production_analysis.csv", description="Scored production analysis CSV path."
    )
    root_cause_report_json: str = Field(
        default="models/root_cause_report.json", description="SHAP root-cause report JSON path."
    )
    model_health_report_json: str = Field(
        default="models/model_health_report.json", description="Composite model-health JSON path."
    )
    high_risk_export_csv: str = Field(
        default="models/high_risk_observations.csv", description="CSV export path for HIGH-risk rows."
    )
    pipeline_manifest_json: str = Field(
        default="models/pipeline_manifest.json", description="Last pipeline run manifest JSON path."
    )

    def resolve(self, field_name: str, root: Path = PROJECT_ROOT) -> Path:
        raw = getattr(self, field_name)
        path = Path(raw)
        return path if path.is_absolute() else (root / path)


class FeatureShiftSpec(_StrictModel):
    """Synthetic production distribution-shift parameters for one feature."""

    kind: Literal["none", "additive_normal", "multiplicative_normal", "additive_poisson"] = Field(
        default="none", description="Type of shift applied during production simulation."
    )
    loc: float = Field(default=0.0, description="Mean/location for normal shifts.")
    scale: float = Field(default=0.0, ge=0.0, description="Standard deviation for normal shifts.")
    lam: float = Field(default=0.0, ge=0.0, description="Lambda rate parameter for Poisson shifts.")


class FeatureDriftOverride(_StrictModel):
    """Optional per-feature drift threshold overrides."""

    psi_moderate_threshold: Optional[float] = Field(default=None, ge=0.0)
    psi_high_threshold: Optional[float] = Field(default=None, gt=0.0)
    ks_alpha: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    missing_shift_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    psi_bins: Optional[int] = Field(default=None, ge=2, le=200)

    @model_validator(mode="after")
    def _validate_psi_order(self) -> "FeatureDriftOverride":
        if (
            self.psi_moderate_threshold is not None
            and self.psi_high_threshold is not None
            and self.psi_moderate_threshold >= self.psi_high_threshold
        ):
            raise ValueError("psi_moderate_threshold must be less than psi_high_threshold")
        return self


class FeatureSchemaEntry(_StrictModel):
    """Schema, bounds, and synthetic transform metadata for a single model feature."""

    description: str = Field(default="", description="Human-readable feature description.")
    dtype: Literal["float", "int"] = Field(default="float", description="Expected numeric dtype.")
    unit: str = Field(default="", description="Measurement unit for dashboard/docs display.")
    min_value: float = Field(default=0.0, description="Minimum expected feature value.")
    max_value: float = Field(default=100.0, description="Maximum expected feature value.")
    base_mean: float = Field(default=0.0, description="Synthetic generation baseline mean/offset.")
    base_std: float = Field(default=1.0, gt=0.0, description="Synthetic generation scale multiplier.")
    round_digits: int = Field(default=2, ge=0, le=8, description="Decimal rounding precision.")
    nullable: bool = Field(default=False, description="Whether missing values are allowed.")
    shift: FeatureShiftSpec = Field(default_factory=FeatureShiftSpec)
    drift_override: Optional[FeatureDriftOverride] = Field(default=None)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FeatureSchemaEntry":
        if self.min_value >= self.max_value:
            raise ValueError("min_value must be strictly less than max_value")
        return self


def default_feature_registry() -> Dict[str, FeatureSchemaEntry]:
    """Return the default 8-feature churn monitoring registry matching generate_data.py."""
    return {
        "tenure": FeatureSchemaEntry(
            description="Customer tenure length in months.",
            dtype="int",
            unit="months",
            min_value=1.0,
            max_value=72.0,
            base_mean=36.0,
            base_std=15.0,
            round_digits=0,
        ),
        "monthly_charges": FeatureSchemaEntry(
            description="Recurring monthly billing amount.",
            dtype="float",
            unit="USD",
            min_value=15.0,
            max_value=160.0,
            base_mean=70.0,
            base_std=20.0,
            round_digits=2,
            shift=FeatureShiftSpec(kind="additive_normal", loc=18.0, scale=7.0),
        ),
        "usage_hours": FeatureSchemaEntry(
            description="Active monthly product usage hours.",
            dtype="float",
            unit="hours",
            min_value=0.0,
            max_value=100.0,
            base_mean=45.0,
            base_std=12.0,
            round_digits=2,
            shift=FeatureShiftSpec(kind="multiplicative_normal", loc=0.78, scale=0.08),
        ),
        "support_calls": FeatureSchemaEntry(
            description="Customer support calls placed during the billing cycle.",
            dtype="int",
            unit="calls",
            min_value=0.0,
            max_value=10.0,
            base_mean=2.0,
            base_std=1.5,
            round_digits=0,
            shift=FeatureShiftSpec(kind="additive_poisson", lam=1.2),
        ),
        "late_payments": FeatureSchemaEntry(
            description="Count of late payments recorded.",
            dtype="int",
            unit="payments",
            min_value=0.0,
            max_value=8.0,
            base_mean=1.0,
            base_std=1.0,
            round_digits=0,
        ),
        "contract_score": FeatureSchemaEntry(
            description="Normalized contract commitment score (0-100).",
            dtype="float",
            unit="score",
            min_value=0.0,
            max_value=100.0,
            base_mean=50.0,
            base_std=15.0,
            round_digits=2,
        ),
        "engagement_score": FeatureSchemaEntry(
            description="Normalized product engagement index (0-100).",
            dtype="float",
            unit="score",
            min_value=0.0,
            max_value=100.0,
            base_mean=60.0,
            base_std=15.0,
            round_digits=2,
            shift=FeatureShiftSpec(kind="additive_normal", loc=-12.0, scale=5.0),
        ),
        "service_count": FeatureSchemaEntry(
            description="Number of active subscribed services.",
            dtype="int",
            unit="services",
            min_value=1.0,
            max_value=8.0,
            base_mean=3.0,
            base_std=1.0,
            round_digits=0,
        ),
    }


class DataGenerationConfig(_StrictModel):
    """Synthetic reference and drifted production dataset configuration."""

    n_samples: int = Field(default=10000, ge=20, le=1_000_000)
    train_split_rows: int = Field(default=7500, ge=10)
    production_sample_size: int = Field(default=2500, ge=10, le=1_000_000)
    n_features: int = Field(default=8, ge=2, le=200)
    n_informative: int = Field(default=6, ge=1)
    n_redundant: int = Field(default=1, ge=0)
    n_clusters_per_class: int = Field(default=2, ge=1, le=10)
    class_weights: Tuple[float, float] = Field(default=(0.72, 0.28))
    class_sep: float = Field(default=1.2, gt=0.0)
    random_state: int = Field(default=42, ge=0)
    production_random_state: int = Field(default=100, ge=0)
    sample_with_replacement: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_generation(self) -> "DataGenerationConfig":
        if self.train_split_rows >= self.n_samples:
            raise ValueError("train_split_rows must be strictly less than n_samples")
        if self.n_informative + self.n_redundant > self.n_features:
            raise ValueError("n_informative + n_redundant must not exceed n_features")
        if any(w <= 0 for w in self.class_weights) or abs(sum(self.class_weights) - 1.0) > 1e-6:
            raise ValueError("class_weights must be positive and sum to 1.0")
        return self


class XGBoostHyperparams(_StrictModel):
    """XGBoost classifier hyperparameters for baseline model training."""

    n_estimators: int = Field(default=300, ge=1, le=10000)
    max_depth: int = Field(default=5, ge=1, le=32)
    learning_rate: float = Field(default=0.05, gt=0.0, le=1.0)
    subsample: float = Field(default=0.85, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.85, gt=0.0, le=1.0)
    min_child_weight: float = Field(default=1.0, ge=0.0)
    gamma: float = Field(default=0.0, ge=0.0)
    reg_alpha: float = Field(default=0.0, ge=0.0)
    reg_lambda: float = Field(default=1.0, ge=0.0)
    scale_pos_weight: float = Field(default=1.0, gt=0.0)
    eval_metric: Literal["logloss", "auc", "aucpr", "error"] = Field(default="logloss")
    tree_method: Literal["auto", "hist", "approx", "exact"] = Field(default="hist")
    max_bin: int = Field(default=256, ge=16, le=2048)
    n_jobs: int = Field(default=-1, ge=-1)
    random_state: int = Field(default=42, ge=0)


class TrainingConfig(_StrictModel):
    """Baseline training and evaluation workflow configuration."""

    target_column: str = Field(default="churn", min_length=1)
    test_size: float = Field(default=0.20, gt=0.0, lt=0.9)
    stratify: bool = Field(default=True)
    random_state: int = Field(default=42, ge=0)
    min_rows: int = Field(default=10, ge=4)
    min_examples_per_class: int = Field(default=2, ge=1)
    save_joblib: bool = Field(default=True)
    save_json_booster: bool = Field(default=True)
    save_metrics_report: bool = Field(default=True)
    enabled_metrics: List[Literal["accuracy", "precision", "recall", "f1", "roc_auc"]] = Field(
        default_factory=lambda: ["accuracy", "precision", "recall", "f1", "roc_auc"]
    )
    xgboost: XGBoostHyperparams = Field(default_factory=XGBoostHyperparams)


class DriftConfig(_StrictModel):
    """Population Stability Index (PSI) and Kolmogorov-Smirnov drift detection settings."""

    enabled: bool = Field(default=True)
    psi_bins: int = Field(default=10, ge=2, le=200)
    psi_moderate_threshold: float = Field(default=0.10, ge=0.0)
    psi_high_threshold: float = Field(default=0.25, gt=0.0)
    psi_epsilon: float = Field(default=1e-6, gt=0.0, lt=1e-1)
    psi_min_breakpoints: int = Field(default=3, ge=2, le=20)
    ks_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    ks_alternative: Literal["two-sided", "less", "greater"] = Field(default="two-sided")
    ks_method: Literal["auto", "exact", "asymp"] = Field(default="auto")
    p_value_adjustment: Literal["holm", "bonferroni", "none"] = Field(default="holm")
    missing_shift_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    missing_shift_escalation_status: Literal["LOW", "MODERATE", "HIGH"] = Field(default="MODERATE")
    reject_unexpected_columns: bool = Field(default=True)
    allow_missing_values: bool = Field(default=True)
    min_samples_per_feature: int = Field(default=1, ge=1)
    round_digits: int = Field(default=6, ge=1, le=12)
    drifted_statuses: List[Literal["LOW", "MODERATE", "HIGH"]] = Field(
        default_factory=lambda: ["MODERATE", "HIGH"]
    )
    per_feature_overrides: Dict[str, FeatureDriftOverride] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "DriftConfig":
        if self.psi_moderate_threshold >= self.psi_high_threshold:
            raise ValueError("psi_moderate_threshold must be strictly less than psi_high_threshold")
        return self


class AnomalyConfig(_StrictModel):
    """Outlier detection model and preprocessing settings."""

    enabled: bool = Field(default=True)
    algorithm: Literal["isolation_forest"] = Field(default="isolation_forest")
    n_estimators: int = Field(default=300, ge=10, le=5000)
    contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    max_samples: Union[Literal["auto"], int, float] = Field(default="auto")
    max_features: float = Field(default=1.0, gt=0.0, le=1.0)
    bootstrap: bool = Field(default=False)
    random_state: int = Field(default=42, ge=0)
    n_jobs: int = Field(default=-1, ge=-1)
    scaler: Literal["standard", "none"] = Field(default="standard")
    scale_with_mean: bool = Field(default=True)
    scale_with_std: bool = Field(default=True)

    @field_validator("max_samples", mode="before")
    @classmethod
    def _validate_max_samples(cls, value: object) -> object:
        if value == "auto":
            return value
        if isinstance(value, bool):
            raise ValueError("max_samples must be 'auto', a positive integer, or a float in (0, 1]")
        if isinstance(value, int):
            if value < 1:
                raise ValueError("max_samples integer must be >= 1")
            return value
        if isinstance(value, float):
            if not 0.0 < value <= 1.0:
                raise ValueError("max_samples float must be in (0, 1]")
            return value
        raise ValueError("max_samples must be 'auto', a positive integer, or a float in (0, 1]")


class UncertaintyConfig(_StrictModel):
    """Prediction probability uncertainty and row-level risk classification."""

    decision_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    high_uncertainty_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    medium_uncertainty_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    probability_tolerance: float = Field(default=1e-6, gt=0.0, le=1e-2)
    low_risk_label: str = Field(default="LOW", min_length=1)
    medium_risk_label: str = Field(default="MEDIUM", min_length=1)
    high_risk_label: str = Field(default="HIGH", min_length=1)
    high_risk_operator: Literal["and", "or"] = Field(default="and")
    compute_entropy: bool = Field(default=False)
    compute_margin: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_uncertainty_order(self) -> "UncertaintyConfig":
        if self.medium_uncertainty_threshold > self.high_uncertainty_threshold:
            raise ValueError(
                "medium_uncertainty_threshold must be less than or equal to high_uncertainty_threshold"
            )
        labels = {self.low_risk_label, self.medium_risk_label, self.high_risk_label}
        if len(labels) != 3:
            raise ValueError("Risk labels (low, medium, high) must be distinct")
        return self


class ExplainabilityConfig(_StrictModel):
    """SHAP attribution and root-cause analysis configuration."""

    enabled: bool = Field(default=True)
    method: Literal["tree_shap"] = Field(default="tree_shap")
    top_k_drivers: int = Field(default=5, ge=1, le=100)
    max_background_samples: int = Field(default=1000, ge=10, le=100000)
    check_additivity: bool = Field(default=False)
    approximate: bool = Field(default=False)
    normalize_percentages: bool = Field(default=True)
    include_global_importance: bool = Field(default=True)
    include_high_risk_causes: bool = Field(default=True)
    round_digits: int = Field(default=4, ge=1, le=10)
    non_feature_columns: List[str] = Field(default_factory=lambda: list(DEFAULT_NON_FEATURE_COLUMNS))


class HealthScoringConfig(_StrictModel):
    """Composite model-health penalty weights and status thresholds."""

    drift_max_penalty: float = Field(default=40.0, ge=0.0, le=100.0)
    anomaly_max_penalty: float = Field(default=20.0, ge=0.0, le=100.0)
    anomaly_multiplier: float = Field(default=0.25, ge=0.0, le=10.0)
    uncertainty_max_penalty: float = Field(default=25.0, ge=0.0, le=100.0)
    uncertainty_multiplier: float = Field(default=0.30, ge=0.0, le=10.0)
    high_risk_max_penalty: float = Field(default=15.0, ge=0.0, le=100.0)
    high_risk_multiplier: float = Field(default=1.50, ge=0.0, le=20.0)
    healthy_min_score: float = Field(default=85.0, ge=0.0, le=100.0)
    watch_min_score: float = Field(default=70.0, ge=0.0, le=100.0)
    degraded_min_score: float = Field(default=50.0, ge=0.0, le=100.0)
    score_round_digits: int = Field(default=2, ge=0, le=6)
    metric_round_digits: int = Field(default=4, ge=1, le=8)
    top_root_causes_limit: int = Field(default=5, ge=1, le=50)
    scoring_note: str = Field(
        default=(
            "Heuristic monitoring score; retraining requires review and labeled validation, "
            "not automatic deployment."
        )
    )

    @model_validator(mode="after")
    def _validate_health_config(self) -> "HealthScoringConfig":
        penalty_sum = (
            self.drift_max_penalty
            + self.anomaly_max_penalty
            + self.uncertainty_max_penalty
            + self.high_risk_max_penalty
        )
        if abs(penalty_sum - 100.0) > 1e-6:
            raise ValueError(f"Health max penalty weights must sum to 100.0 (got {penalty_sum})")
        if not (self.healthy_min_score > self.watch_min_score > self.degraded_min_score >= 0.0):
            raise ValueError(
                "Status cutoffs must satisfy healthy_min_score > watch_min_score > degraded_min_score >= 0"
            )
        return self


class RetrainingPolicyConfig(_StrictModel):
    """Hard threshold rules that trigger retraining review recommendations."""

    enabled: bool = Field(default=True)
    max_drift_ratio: float = Field(default=0.40, ge=0.0, le=1.0)
    max_anomaly_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_uncertainty_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_high_risk_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    min_health_score: float = Field(default=70.0, ge=0.0, le=100.0)
    require_manual_review: bool = Field(default=True)
    min_cooldown_hours: int = Field(default=24, ge=0, le=8760)
    auto_trigger_enabled: bool = Field(default=False)
    severity_on_trigger: Literal["INFO", "WARNING", "CRITICAL"] = Field(default="WARNING")
    drift_reason_message: str = Field(
        default="Significant drift detected across a large proportion of input features."
    )
    anomaly_reason_message: str = Field(default="Production anomaly rate exceeded threshold.")
    uncertainty_reason_message: str = Field(default="High prediction uncertainty exceeded threshold.")
    high_risk_reason_message: str = Field(default="High-risk prediction rate exceeded threshold.")
    health_score_reason_message: str = Field(default="Overall model health score fell below threshold.")


class ApiConfig(_StrictModel):
    """FastAPI inference and monitoring service configuration."""

    title: str = Field(default="SentinelML API", min_length=1)
    description: str = Field(default="ML prediction and model-health monitoring API")
    version: str = Field(default="1.0.0", min_length=1)
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1, le=64)
    reload: bool = Field(default=False)
    log_level: Literal["debug", "info", "warning", "error", "critical"] = Field(default="info")
    request_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    min_batch_size: int = Field(default=1, ge=1)
    max_batch_size: int = Field(default=100, ge=1, le=10000)
    allow_cors: bool = Field(default=False)
    cors_origins: List[str] = Field(default_factory=list)
    enable_docs: bool = Field(default=True)
    enable_health_endpoint: bool = Field(default=True)
    enable_metrics_endpoint: bool = Field(default=True)
    enable_ready_endpoint: bool = Field(default=True)
    enable_batch_endpoint: bool = Field(default=True)
    decision_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    high_uncertainty_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    probability_tolerance: float = Field(default=1e-6, gt=0.0, le=1e-2)
    cache_model: bool = Field(default=True)
    expose_error_details: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_batch_bounds(self) -> "ApiConfig":
        if self.min_batch_size > self.max_batch_size:
            raise ValueError("min_batch_size must be less than or equal to max_batch_size")
        return self


class DashboardConfig(_StrictModel):
    """Streamlit monitoring dashboard presentation and export settings."""

    title: str = Field(default="SentinelML Monitoring Dashboard", min_length=1)
    page_icon: str = Field(default="🛡️", min_length=1)
    layout: Literal["wide", "centered"] = Field(default="wide")
    theme: Literal["light", "dark", "system"] = Field(default="system")
    auto_refresh_seconds: int = Field(default=0, ge=0, le=3600)
    show_psi_chart: bool = Field(default=True)
    show_ks_table: bool = Field(default=True)
    show_risk_distribution: bool = Field(default=True)
    show_shap_drivers: bool = Field(default=True)
    show_high_risk_table: bool = Field(default=True)
    top_n_drivers: int = Field(default=5, ge=1, le=50)
    max_high_risk_rows: int = Field(default=200, ge=1, le=10000)
    csv_export_enabled: bool = Field(default=True)
    csv_export_filename: str = Field(default="high_risk_observations.csv", min_length=1)
    number_precision: int = Field(default=2, ge=0, le=8)
    psi_warning_color: str = Field(default="#f59e0b")
    psi_critical_color: str = Field(default="#ef4444")
    healthy_color: str = Field(default="#10b981")
    watch_color: str = Field(default="#f59e0b")
    degraded_color: str = Field(default="#f97316")
    critical_color: str = Field(default="#dc2626")

    @field_validator(
        "psi_warning_color",
        "psi_critical_color",
        "healthy_color",
        "watch_color",
        "degraded_color",
        "critical_color",
    )
    @classmethod
    def _validate_hex_color(cls, value: str) -> str:
        if not (len(value) == 7 and value.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in value[1:])):
            raise ValueError(f"Expected 6-digit hex color like '#10b981', got {value!r}")
        return value


class LoggingConfig(_StrictModel):
    """Structured logging and rotation configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    format: str = Field(default="%(asctime)s %(levelname)s %(name)s: %(message)s")
    date_format: str = Field(default="%Y-%m-%dT%H:%M:%S%z")
    json_logs: bool = Field(default=False)
    log_to_file: bool = Field(default=False)
    log_file_path: str = Field(default="logs/sentinelml.log")
    max_bytes: int = Field(default=10_485_760, ge=1024, le=1_073_741_824)
    backup_count: int = Field(default=5, ge=0, le=100)
    include_timestamps: bool = Field(default=True)
    redact_sensitive_fields: bool = Field(default=True)


class AlertingConfig(_StrictModel):
    """Notification routing and throttling settings for monitoring alerts."""

    enabled: bool = Field(default=False)
    on_drift_moderate: bool = Field(default=False)
    on_drift_high: bool = Field(default=True)
    on_health_degraded: bool = Field(default=True)
    on_health_critical: bool = Field(default=True)
    on_retraining_recommended: bool = Field(default=True)
    on_anomaly_spike: bool = Field(default=True)
    anomaly_spike_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    cooldown_minutes: int = Field(default=60, ge=0, le=10080)
    deduplicate: bool = Field(default=True)
    webhook_url_env: str = Field(default="SENTINELML_ALERT_WEBHOOK_URL")
    slack_channel: str = Field(default="")
    email_recipients_env: str = Field(default="SENTINELML_ALERT_EMAILS")
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    max_retries: int = Field(default=3, ge=0, le=10)


class ObservabilityConfig(_StrictModel):
    """Metrics export and tracing integration settings."""

    prometheus_enabled: bool = Field(default=False)
    prometheus_port: int = Field(default=9090, ge=1, le=65535)
    prometheus_prefix: str = Field(default="sentinelml", min_length=1)
    trace_enabled: bool = Field(default=False)
    service_name: str = Field(default="sentinelml", min_length=1)
    environment: Literal["development", "staging", "production", "test"] = Field(default="development")
    emit_feature_histograms: bool = Field(default=False)
    emit_latency_buckets: bool = Field(default=True)


class PipelineConfig(_StrictModel):
    """Execution controls for the end-to-end monitoring pipeline."""

    fail_fast: bool = Field(default=True)
    auto_generate_data: bool = Field(default=True)
    auto_train_model: bool = Field(default=True)
    skip_drift: bool = Field(default=False)
    skip_anomaly: bool = Field(default=False)
    skip_explainability: bool = Field(default=False)
    skip_health: bool = Field(default=False)
    dry_run: bool = Field(default=False)
    atomic_writes: bool = Field(default=True)
    save_run_manifest: bool = Field(default=True)
    verbose: bool = Field(default=True)


class SentinelMLConfig(_StrictModel):
    """Root configuration object for SentinelML."""

    schema_version: str = Field(default="1.0.0", description="Configuration schema version.")
    profile: str = Field(default="default", min_length=1, description="Active configuration profile name.")
    description: str = Field(
        default="Default SentinelML monitoring and inference configuration.",
        description="Human-readable profile description.",
    )
    paths: PathsConfig = Field(default_factory=PathsConfig)
    features: Dict[str, FeatureSchemaEntry] = Field(default_factory=default_feature_registry)
    data_generation: DataGenerationConfig = Field(default_factory=DataGenerationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    explainability: ExplainabilityConfig = Field(default_factory=ExplainabilityConfig)
    health_scoring: HealthScoringConfig = Field(default_factory=HealthScoringConfig)
    retraining: RetrainingPolicyConfig = Field(default_factory=RetrainingPolicyConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    alerting: AlertingConfig = Field(default_factory=AlertingConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)

    @model_validator(mode="after")
    def _validate_cross_section(self) -> "SentinelMLConfig":
        if not self.features:
            raise ValueError("features registry must define at least one feature")
        if self.training.target_column in self.features:
            raise ValueError(
                f"training.target_column {self.training.target_column!r} must not appear in features registry"
            )
        unknown_overrides = set(self.drift.per_feature_overrides) - set(self.features)
        if unknown_overrides:
            raise ValueError(
                f"drift.per_feature_overrides references unknown feature(s): {sorted(unknown_overrides)}"
            )
        if self.retraining.auto_trigger_enabled and self.retraining.require_manual_review:
            raise ValueError(
                "retraining.auto_trigger_enabled cannot be True while require_manual_review is True"
            )
        if self.api.allow_cors and not self.api.cors_origins:
            raise ValueError("api.cors_origins must be non-empty when api.allow_cors is True")
        return self

    def effective_drift_thresholds(self, feature_name: str) -> Dict[str, Union[int, float]]:
        """Resolve effective drift thresholds for a feature including any overrides."""
        override = self.drift.per_feature_overrides.get(feature_name) or (
            self.features[feature_name].drift_override if feature_name in self.features else None
        )
        psi_mod = (
            override.psi_moderate_threshold
            if override and override.psi_moderate_threshold is not None
            else self.drift.psi_moderate_threshold
        )
        psi_high = (
            override.psi_high_threshold
            if override and override.psi_high_threshold is not None
            else self.drift.psi_high_threshold
        )
        ks_alpha = (
            override.ks_alpha
            if override and override.ks_alpha is not None
            else self.drift.ks_alpha
        )
        missing_shift = (
            override.missing_shift_threshold
            if override and override.missing_shift_threshold is not None
            else self.drift.missing_shift_threshold
        )
        psi_bins = (
            override.psi_bins
            if override and override.psi_bins is not None
            else self.drift.psi_bins
        )
        if psi_mod >= psi_high:
            raise ValueError(
                f"Effective drift thresholds invalid for {feature_name!r}: "
                f"psi_moderate ({psi_mod}) >= psi_high ({psi_high})"
            )
        return {
            "psi_moderate_threshold": psi_mod,
            "psi_high_threshold": psi_high,
            "ks_alpha": ks_alpha,
            "missing_shift_threshold": missing_shift,
            "psi_bins": psi_bins,
        }
