# SentinelML Configuration Reference

SentinelML provides **333 validated configuration settings** across 16 sections, **9 built-in profiles**, JSON/YAML/TOML file loading, SENTINELML_* environment variable overrides, and JSON Schema export (config/sentinelml.schema.json).

## Precedence

1. Built-in defaults (src/config/models.py)
2. Named profile (--profile or file profile field)
3. Config file (.json, .yaml, .yml, or .toml)
4. Environment variables (SENTINELML_SECTION__KEY)
5. Explicit Python overrides dict

## CLI Usage

`ash
python -m src.config profiles
python -m src.config validate config/profiles/strict.yaml
python -m src.config show --profile production --format yaml
python -m src.config diff --base-profile default --target-profile strict
python -m src.config keys --section drift --env
python -m src.config schema --output config/sentinelml.schema.json
python -m src.config init my-config.yaml --profile balanced
python -m src.run_pipeline --profile ci-smoke --dry-run
`

## Built-in Profiles

| Profile | Template |
|---|---|
| balanced | config/profiles/balanced.yaml |
| ci-smoke | config/profiles/ci-smoke.yaml |
| default | config/default.yaml |
| development | config/profiles/development.yaml |
| high-throughput | config/profiles/high-throughput.yaml |
| lenient | config/profiles/lenient.yaml |
| production | config/profiles/production.yaml |
| staging | config/profiles/staging.yaml |
| strict | config/profiles/strict.yaml |

## Complete Settings Reference (333 Keys)

| Key | Default | Environment Variable |
|---|---|---|
| alerting.anomaly_spike_threshold | 0.15 | SENTINELML_ALERTING__ANOMALY_SPIKE_THRESHOLD |
| alerting.cooldown_minutes | 60 | SENTINELML_ALERTING__COOLDOWN_MINUTES |
| alerting.deduplicate | True | SENTINELML_ALERTING__DEDUPLICATE |
| alerting.email_recipients_env | 'SENTINELML_ALERT_EMAILS' | SENTINELML_ALERTING__EMAIL_RECIPIENTS_ENV |
| alerting.enabled | False | SENTINELML_ALERTING__ENABLED |
| alerting.max_retries | 3 | SENTINELML_ALERTING__MAX_RETRIES |
| alerting.on_anomaly_spike | True | SENTINELML_ALERTING__ON_ANOMALY_SPIKE |
| alerting.on_drift_high | True | SENTINELML_ALERTING__ON_DRIFT_HIGH |
| alerting.on_drift_moderate | False | SENTINELML_ALERTING__ON_DRIFT_MODERATE |
| alerting.on_health_critical | True | SENTINELML_ALERTING__ON_HEALTH_CRITICAL |
| alerting.on_health_degraded | True | SENTINELML_ALERTING__ON_HEALTH_DEGRADED |
| alerting.on_retraining_recommended | True | SENTINELML_ALERTING__ON_RETRAINING_RECOMMENDED |
| alerting.slack_channel | '' | SENTINELML_ALERTING__SLACK_CHANNEL |
| alerting.timeout_seconds | 10.0 | SENTINELML_ALERTING__TIMEOUT_SECONDS |
| alerting.webhook_url_env | 'SENTINELML_ALERT_WEBHOOK_URL' | SENTINELML_ALERTING__WEBHOOK_URL_ENV |
| anomaly.algorithm | 'isolation_forest' | SENTINELML_ANOMALY__ALGORITHM |
| anomaly.bootstrap | False | SENTINELML_ANOMALY__BOOTSTRAP |
| anomaly.contamination | 0.05 | SENTINELML_ANOMALY__CONTAMINATION |
| anomaly.enabled | True | SENTINELML_ANOMALY__ENABLED |
| anomaly.max_features | 1.0 | SENTINELML_ANOMALY__MAX_FEATURES |
| anomaly.max_samples | 'auto' | SENTINELML_ANOMALY__MAX_SAMPLES |
| anomaly.n_estimators | 300 | SENTINELML_ANOMALY__N_ESTIMATORS |
| anomaly.n_jobs | -1 | SENTINELML_ANOMALY__N_JOBS |
| anomaly.random_state | 42 | SENTINELML_ANOMALY__RANDOM_STATE |
| anomaly.scale_with_mean | True | SENTINELML_ANOMALY__SCALE_WITH_MEAN |
| anomaly.scale_with_std | True | SENTINELML_ANOMALY__SCALE_WITH_STD |
| anomaly.scaler | 'standard' | SENTINELML_ANOMALY__SCALER |
| api.allow_cors | False | SENTINELML_API__ALLOW_CORS |
| api.cache_model | True | SENTINELML_API__CACHE_MODEL |
| api.cors_origins | [] | SENTINELML_API__CORS_ORIGINS |
| api.decision_threshold | 0.5 | SENTINELML_API__DECISION_THRESHOLD |
| api.description | 'ML prediction and model-health monitoring API' | SENTINELML_API__DESCRIPTION |
| api.enable_batch_endpoint | True | SENTINELML_API__ENABLE_BATCH_ENDPOINT |
| api.enable_docs | True | SENTINELML_API__ENABLE_DOCS |
| api.enable_health_endpoint | True | SENTINELML_API__ENABLE_HEALTH_ENDPOINT |
| api.enable_metrics_endpoint | True | SENTINELML_API__ENABLE_METRICS_ENDPOINT |
| api.enable_ready_endpoint | True | SENTINELML_API__ENABLE_READY_ENDPOINT |
| api.expose_error_details | False | SENTINELML_API__EXPOSE_ERROR_DETAILS |
| api.high_uncertainty_threshold | 0.6 | SENTINELML_API__HIGH_UNCERTAINTY_THRESHOLD |
| api.host | '127.0.0.1' | SENTINELML_API__HOST |
| api.log_level | 'info' | SENTINELML_API__LOG_LEVEL |
| api.max_batch_size | 100 | SENTINELML_API__MAX_BATCH_SIZE |
| api.min_batch_size | 1 | SENTINELML_API__MIN_BATCH_SIZE |
| api.port | 8000 | SENTINELML_API__PORT |
| api.probability_tolerance | 1e-06 | SENTINELML_API__PROBABILITY_TOLERANCE |
| api.reload | False | SENTINELML_API__RELOAD |
| api.request_timeout_seconds | 30.0 | SENTINELML_API__REQUEST_TIMEOUT_SECONDS |
| api.title | 'SentinelML API' | SENTINELML_API__TITLE |
| api.version | '1.0.0' | SENTINELML_API__VERSION |
| api.workers | 1 | SENTINELML_API__WORKERS |
| dashboard.auto_refresh_seconds | 0 | SENTINELML_DASHBOARD__AUTO_REFRESH_SECONDS |
| dashboard.critical_color | '#dc2626' | SENTINELML_DASHBOARD__CRITICAL_COLOR |
| dashboard.csv_export_enabled | True | SENTINELML_DASHBOARD__CSV_EXPORT_ENABLED |
| dashboard.csv_export_filename | 'high_risk_observations.csv' | SENTINELML_DASHBOARD__CSV_EXPORT_FILENAME |
| dashboard.degraded_color | '#f97316' | SENTINELML_DASHBOARD__DEGRADED_COLOR |
| dashboard.healthy_color | '#10b981' | SENTINELML_DASHBOARD__HEALTHY_COLOR |
| dashboard.layout | 'wide' | SENTINELML_DASHBOARD__LAYOUT |
| dashboard.max_high_risk_rows | 200 | SENTINELML_DASHBOARD__MAX_HIGH_RISK_ROWS |
| dashboard.number_precision | 2 | SENTINELML_DASHBOARD__NUMBER_PRECISION |
| dashboard.page_icon | '🛡️' | SENTINELML_DASHBOARD__PAGE_ICON |
| dashboard.psi_critical_color | '#ef4444' | SENTINELML_DASHBOARD__PSI_CRITICAL_COLOR |
| dashboard.psi_warning_color | '#f59e0b' | SENTINELML_DASHBOARD__PSI_WARNING_COLOR |
| dashboard.show_high_risk_table | True | SENTINELML_DASHBOARD__SHOW_HIGH_RISK_TABLE |
| dashboard.show_ks_table | True | SENTINELML_DASHBOARD__SHOW_KS_TABLE |
| dashboard.show_psi_chart | True | SENTINELML_DASHBOARD__SHOW_PSI_CHART |
| dashboard.show_risk_distribution | True | SENTINELML_DASHBOARD__SHOW_RISK_DISTRIBUTION |
| dashboard.show_shap_drivers | True | SENTINELML_DASHBOARD__SHOW_SHAP_DRIVERS |
| dashboard.theme | 'system' | SENTINELML_DASHBOARD__THEME |
| dashboard.title | 'SentinelML Monitoring Dashboard' | SENTINELML_DASHBOARD__TITLE |
| dashboard.top_n_drivers | 5 | SENTINELML_DASHBOARD__TOP_N_DRIVERS |
| dashboard.watch_color | '#f59e0b' | SENTINELML_DASHBOARD__WATCH_COLOR |
| data_generation.class_sep | 1.2 | SENTINELML_DATA_GENERATION__CLASS_SEP |
| data_generation.class_weights | [0.72, 0.28] | SENTINELML_DATA_GENERATION__CLASS_WEIGHTS |
| data_generation.n_clusters_per_class | 2 | SENTINELML_DATA_GENERATION__N_CLUSTERS_PER_CLASS |
| data_generation.n_features | 8 | SENTINELML_DATA_GENERATION__N_FEATURES |
| data_generation.n_informative | 6 | SENTINELML_DATA_GENERATION__N_INFORMATIVE |
| data_generation.n_redundant | 1 | SENTINELML_DATA_GENERATION__N_REDUNDANT |
| data_generation.n_samples | 10000 | SENTINELML_DATA_GENERATION__N_SAMPLES |
| data_generation.production_random_state | 100 | SENTINELML_DATA_GENERATION__PRODUCTION_RANDOM_STATE |
| data_generation.production_sample_size | 2500 | SENTINELML_DATA_GENERATION__PRODUCTION_SAMPLE_SIZE |
| data_generation.random_state | 42 | SENTINELML_DATA_GENERATION__RANDOM_STATE |
| data_generation.sample_with_replacement | True | SENTINELML_DATA_GENERATION__SAMPLE_WITH_REPLACEMENT |
| data_generation.train_split_rows | 7500 | SENTINELML_DATA_GENERATION__TRAIN_SPLIT_ROWS |
| description | 'Default SentinelML monitoring and inference configuration.' | SENTINELML_DESCRIPTION |
| drift.allow_missing_values | True | SENTINELML_DRIFT__ALLOW_MISSING_VALUES |
| drift.drifted_statuses | ['MODERATE', 'HIGH'] | SENTINELML_DRIFT__DRIFTED_STATUSES |
| drift.enabled | True | SENTINELML_DRIFT__ENABLED |
| drift.ks_alpha | 0.05 | SENTINELML_DRIFT__KS_ALPHA |
| drift.ks_alternative | 'two-sided' | SENTINELML_DRIFT__KS_ALTERNATIVE |
| drift.ks_method | 'auto' | SENTINELML_DRIFT__KS_METHOD |
| drift.min_samples_per_feature | 1 | SENTINELML_DRIFT__MIN_SAMPLES_PER_FEATURE |
| drift.missing_shift_escalation_status | 'MODERATE' | SENTINELML_DRIFT__MISSING_SHIFT_ESCALATION_STATUS |
| drift.missing_shift_threshold | 0.1 | SENTINELML_DRIFT__MISSING_SHIFT_THRESHOLD |
| drift.p_value_adjustment | 'holm' | SENTINELML_DRIFT__P_VALUE_ADJUSTMENT |
| drift.per_feature_overrides | {} | SENTINELML_DRIFT__PER_FEATURE_OVERRIDES |
| drift.psi_bins | 10 | SENTINELML_DRIFT__PSI_BINS |
| drift.psi_epsilon | 1e-06 | SENTINELML_DRIFT__PSI_EPSILON |
| drift.psi_high_threshold | 0.25 | SENTINELML_DRIFT__PSI_HIGH_THRESHOLD |
| drift.psi_min_breakpoints | 3 | SENTINELML_DRIFT__PSI_MIN_BREAKPOINTS |
| drift.psi_moderate_threshold | 0.1 | SENTINELML_DRIFT__PSI_MODERATE_THRESHOLD |
| drift.reject_unexpected_columns | True | SENTINELML_DRIFT__REJECT_UNEXPECTED_COLUMNS |
| drift.round_digits | 6 | SENTINELML_DRIFT__ROUND_DIGITS |
| explainability.approximate | False | SENTINELML_EXPLAINABILITY__APPROXIMATE |
| explainability.check_additivity | False | SENTINELML_EXPLAINABILITY__CHECK_ADDITIVITY |
| explainability.enabled | True | SENTINELML_EXPLAINABILITY__ENABLED |
| explainability.include_global_importance | True | SENTINELML_EXPLAINABILITY__INCLUDE_GLOBAL_IMPORTANCE |
| explainability.include_high_risk_causes | True | SENTINELML_EXPLAINABILITY__INCLUDE_HIGH_RISK_CAUSES |
| explainability.max_background_samples | 1000 | SENTINELML_EXPLAINABILITY__MAX_BACKGROUND_SAMPLES |
| explainability.method | 'tree_shap' | SENTINELML_EXPLAINABILITY__METHOD |
| explainability.non_feature_columns | ['churn', 'prediction', 'churn_probability', 'uncertainty', 'high_uncertainty', 'is_anomaly', 'anomaly_score', 'prediction_risk'] | SENTINELML_EXPLAINABILITY__NON_FEATURE_COLUMNS |
| explainability.normalize_percentages | True | SENTINELML_EXPLAINABILITY__NORMALIZE_PERCENTAGES |
| explainability.round_digits | 4 | SENTINELML_EXPLAINABILITY__ROUND_DIGITS |
| explainability.top_k_drivers | 5 | SENTINELML_EXPLAINABILITY__TOP_K_DRIVERS |
| features.contract_score.base_mean | 50.0 | SENTINELML_FEATURES__CONTRACT_SCORE__BASE_MEAN |
| features.contract_score.base_std | 15.0 | SENTINELML_FEATURES__CONTRACT_SCORE__BASE_STD |
| features.contract_score.description | 'Normalized contract commitment score (0-100).' | SENTINELML_FEATURES__CONTRACT_SCORE__DESCRIPTION |
| features.contract_score.drift_override | None | SENTINELML_FEATURES__CONTRACT_SCORE__DRIFT_OVERRIDE |
| features.contract_score.dtype | 'float' | SENTINELML_FEATURES__CONTRACT_SCORE__DTYPE |
| features.contract_score.max_value | 100.0 | SENTINELML_FEATURES__CONTRACT_SCORE__MAX_VALUE |
| features.contract_score.min_value | 0.0 | SENTINELML_FEATURES__CONTRACT_SCORE__MIN_VALUE |
| features.contract_score.nullable | False | SENTINELML_FEATURES__CONTRACT_SCORE__NULLABLE |
| features.contract_score.round_digits | 2 | SENTINELML_FEATURES__CONTRACT_SCORE__ROUND_DIGITS |
| features.contract_score.shift.kind | 'none' | SENTINELML_FEATURES__CONTRACT_SCORE__SHIFT__KIND |
| features.contract_score.shift.lam | 0.0 | SENTINELML_FEATURES__CONTRACT_SCORE__SHIFT__LAM |
| features.contract_score.shift.loc | 0.0 | SENTINELML_FEATURES__CONTRACT_SCORE__SHIFT__LOC |
| features.contract_score.shift.scale | 0.0 | SENTINELML_FEATURES__CONTRACT_SCORE__SHIFT__SCALE |
| features.contract_score.unit | 'score' | SENTINELML_FEATURES__CONTRACT_SCORE__UNIT |
| features.engagement_score.base_mean | 60.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__BASE_MEAN |
| features.engagement_score.base_std | 15.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__BASE_STD |
| features.engagement_score.description | 'Normalized product engagement index (0-100).' | SENTINELML_FEATURES__ENGAGEMENT_SCORE__DESCRIPTION |
| features.engagement_score.drift_override | None | SENTINELML_FEATURES__ENGAGEMENT_SCORE__DRIFT_OVERRIDE |
| features.engagement_score.dtype | 'float' | SENTINELML_FEATURES__ENGAGEMENT_SCORE__DTYPE |
| features.engagement_score.max_value | 100.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__MAX_VALUE |
| features.engagement_score.min_value | 0.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__MIN_VALUE |
| features.engagement_score.nullable | False | SENTINELML_FEATURES__ENGAGEMENT_SCORE__NULLABLE |
| features.engagement_score.round_digits | 2 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__ROUND_DIGITS |
| features.engagement_score.shift.kind | 'additive_normal' | SENTINELML_FEATURES__ENGAGEMENT_SCORE__SHIFT__KIND |
| features.engagement_score.shift.lam | 0.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__SHIFT__LAM |
| features.engagement_score.shift.loc | -12.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__SHIFT__LOC |
| features.engagement_score.shift.scale | 5.0 | SENTINELML_FEATURES__ENGAGEMENT_SCORE__SHIFT__SCALE |
| features.engagement_score.unit | 'score' | SENTINELML_FEATURES__ENGAGEMENT_SCORE__UNIT |
| features.late_payments.base_mean | 1.0 | SENTINELML_FEATURES__LATE_PAYMENTS__BASE_MEAN |
| features.late_payments.base_std | 1.0 | SENTINELML_FEATURES__LATE_PAYMENTS__BASE_STD |
| features.late_payments.description | 'Count of late payments recorded.' | SENTINELML_FEATURES__LATE_PAYMENTS__DESCRIPTION |
| features.late_payments.drift_override | None | SENTINELML_FEATURES__LATE_PAYMENTS__DRIFT_OVERRIDE |
| features.late_payments.dtype | 'int' | SENTINELML_FEATURES__LATE_PAYMENTS__DTYPE |
| features.late_payments.max_value | 8.0 | SENTINELML_FEATURES__LATE_PAYMENTS__MAX_VALUE |
| features.late_payments.min_value | 0.0 | SENTINELML_FEATURES__LATE_PAYMENTS__MIN_VALUE |
| features.late_payments.nullable | False | SENTINELML_FEATURES__LATE_PAYMENTS__NULLABLE |
| features.late_payments.round_digits | 0 | SENTINELML_FEATURES__LATE_PAYMENTS__ROUND_DIGITS |
| features.late_payments.shift.kind | 'none' | SENTINELML_FEATURES__LATE_PAYMENTS__SHIFT__KIND |
| features.late_payments.shift.lam | 0.0 | SENTINELML_FEATURES__LATE_PAYMENTS__SHIFT__LAM |
| features.late_payments.shift.loc | 0.0 | SENTINELML_FEATURES__LATE_PAYMENTS__SHIFT__LOC |
| features.late_payments.shift.scale | 0.0 | SENTINELML_FEATURES__LATE_PAYMENTS__SHIFT__SCALE |
| features.late_payments.unit | 'payments' | SENTINELML_FEATURES__LATE_PAYMENTS__UNIT |
| features.monthly_charges.base_mean | 70.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__BASE_MEAN |
| features.monthly_charges.base_std | 20.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__BASE_STD |
| features.monthly_charges.description | 'Recurring monthly billing amount.' | SENTINELML_FEATURES__MONTHLY_CHARGES__DESCRIPTION |
| features.monthly_charges.drift_override | None | SENTINELML_FEATURES__MONTHLY_CHARGES__DRIFT_OVERRIDE |
| features.monthly_charges.dtype | 'float' | SENTINELML_FEATURES__MONTHLY_CHARGES__DTYPE |
| features.monthly_charges.max_value | 160.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__MAX_VALUE |
| features.monthly_charges.min_value | 15.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__MIN_VALUE |
| features.monthly_charges.nullable | False | SENTINELML_FEATURES__MONTHLY_CHARGES__NULLABLE |
| features.monthly_charges.round_digits | 2 | SENTINELML_FEATURES__MONTHLY_CHARGES__ROUND_DIGITS |
| features.monthly_charges.shift.kind | 'additive_normal' | SENTINELML_FEATURES__MONTHLY_CHARGES__SHIFT__KIND |
| features.monthly_charges.shift.lam | 0.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__SHIFT__LAM |
| features.monthly_charges.shift.loc | 18.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__SHIFT__LOC |
| features.monthly_charges.shift.scale | 7.0 | SENTINELML_FEATURES__MONTHLY_CHARGES__SHIFT__SCALE |
| features.monthly_charges.unit | 'USD' | SENTINELML_FEATURES__MONTHLY_CHARGES__UNIT |
| features.service_count.base_mean | 3.0 | SENTINELML_FEATURES__SERVICE_COUNT__BASE_MEAN |
| features.service_count.base_std | 1.0 | SENTINELML_FEATURES__SERVICE_COUNT__BASE_STD |
| features.service_count.description | 'Number of active subscribed services.' | SENTINELML_FEATURES__SERVICE_COUNT__DESCRIPTION |
| features.service_count.drift_override | None | SENTINELML_FEATURES__SERVICE_COUNT__DRIFT_OVERRIDE |
| features.service_count.dtype | 'int' | SENTINELML_FEATURES__SERVICE_COUNT__DTYPE |
| features.service_count.max_value | 8.0 | SENTINELML_FEATURES__SERVICE_COUNT__MAX_VALUE |
| features.service_count.min_value | 1.0 | SENTINELML_FEATURES__SERVICE_COUNT__MIN_VALUE |
| features.service_count.nullable | False | SENTINELML_FEATURES__SERVICE_COUNT__NULLABLE |
| features.service_count.round_digits | 0 | SENTINELML_FEATURES__SERVICE_COUNT__ROUND_DIGITS |
| features.service_count.shift.kind | 'none' | SENTINELML_FEATURES__SERVICE_COUNT__SHIFT__KIND |
| features.service_count.shift.lam | 0.0 | SENTINELML_FEATURES__SERVICE_COUNT__SHIFT__LAM |
| features.service_count.shift.loc | 0.0 | SENTINELML_FEATURES__SERVICE_COUNT__SHIFT__LOC |
| features.service_count.shift.scale | 0.0 | SENTINELML_FEATURES__SERVICE_COUNT__SHIFT__SCALE |
| features.service_count.unit | 'services' | SENTINELML_FEATURES__SERVICE_COUNT__UNIT |
| features.support_calls.base_mean | 2.0 | SENTINELML_FEATURES__SUPPORT_CALLS__BASE_MEAN |
| features.support_calls.base_std | 1.5 | SENTINELML_FEATURES__SUPPORT_CALLS__BASE_STD |
| features.support_calls.description | 'Customer support calls placed during the billing cycle.' | SENTINELML_FEATURES__SUPPORT_CALLS__DESCRIPTION |
| features.support_calls.drift_override | None | SENTINELML_FEATURES__SUPPORT_CALLS__DRIFT_OVERRIDE |
| features.support_calls.dtype | 'int' | SENTINELML_FEATURES__SUPPORT_CALLS__DTYPE |
| features.support_calls.max_value | 10.0 | SENTINELML_FEATURES__SUPPORT_CALLS__MAX_VALUE |
| features.support_calls.min_value | 0.0 | SENTINELML_FEATURES__SUPPORT_CALLS__MIN_VALUE |
| features.support_calls.nullable | False | SENTINELML_FEATURES__SUPPORT_CALLS__NULLABLE |
| features.support_calls.round_digits | 0 | SENTINELML_FEATURES__SUPPORT_CALLS__ROUND_DIGITS |
| features.support_calls.shift.kind | 'additive_poisson' | SENTINELML_FEATURES__SUPPORT_CALLS__SHIFT__KIND |
| features.support_calls.shift.lam | 1.2 | SENTINELML_FEATURES__SUPPORT_CALLS__SHIFT__LAM |
| features.support_calls.shift.loc | 0.0 | SENTINELML_FEATURES__SUPPORT_CALLS__SHIFT__LOC |
| features.support_calls.shift.scale | 0.0 | SENTINELML_FEATURES__SUPPORT_CALLS__SHIFT__SCALE |
| features.support_calls.unit | 'calls' | SENTINELML_FEATURES__SUPPORT_CALLS__UNIT |
| features.tenure.base_mean | 36.0 | SENTINELML_FEATURES__TENURE__BASE_MEAN |
| features.tenure.base_std | 15.0 | SENTINELML_FEATURES__TENURE__BASE_STD |
| features.tenure.description | 'Customer tenure length in months.' | SENTINELML_FEATURES__TENURE__DESCRIPTION |
| features.tenure.drift_override | None | SENTINELML_FEATURES__TENURE__DRIFT_OVERRIDE |
| features.tenure.dtype | 'int' | SENTINELML_FEATURES__TENURE__DTYPE |
| features.tenure.max_value | 72.0 | SENTINELML_FEATURES__TENURE__MAX_VALUE |
| features.tenure.min_value | 1.0 | SENTINELML_FEATURES__TENURE__MIN_VALUE |
| features.tenure.nullable | False | SENTINELML_FEATURES__TENURE__NULLABLE |
| features.tenure.round_digits | 0 | SENTINELML_FEATURES__TENURE__ROUND_DIGITS |
| features.tenure.shift.kind | 'none' | SENTINELML_FEATURES__TENURE__SHIFT__KIND |
| features.tenure.shift.lam | 0.0 | SENTINELML_FEATURES__TENURE__SHIFT__LAM |
| features.tenure.shift.loc | 0.0 | SENTINELML_FEATURES__TENURE__SHIFT__LOC |
| features.tenure.shift.scale | 0.0 | SENTINELML_FEATURES__TENURE__SHIFT__SCALE |
| features.tenure.unit | 'months' | SENTINELML_FEATURES__TENURE__UNIT |
| features.usage_hours.base_mean | 45.0 | SENTINELML_FEATURES__USAGE_HOURS__BASE_MEAN |
| features.usage_hours.base_std | 12.0 | SENTINELML_FEATURES__USAGE_HOURS__BASE_STD |
| features.usage_hours.description | 'Active monthly product usage hours.' | SENTINELML_FEATURES__USAGE_HOURS__DESCRIPTION |
| features.usage_hours.drift_override | None | SENTINELML_FEATURES__USAGE_HOURS__DRIFT_OVERRIDE |
| features.usage_hours.dtype | 'float' | SENTINELML_FEATURES__USAGE_HOURS__DTYPE |
| features.usage_hours.max_value | 100.0 | SENTINELML_FEATURES__USAGE_HOURS__MAX_VALUE |
| features.usage_hours.min_value | 0.0 | SENTINELML_FEATURES__USAGE_HOURS__MIN_VALUE |
| features.usage_hours.nullable | False | SENTINELML_FEATURES__USAGE_HOURS__NULLABLE |
| features.usage_hours.round_digits | 2 | SENTINELML_FEATURES__USAGE_HOURS__ROUND_DIGITS |
| features.usage_hours.shift.kind | 'multiplicative_normal' | SENTINELML_FEATURES__USAGE_HOURS__SHIFT__KIND |
| features.usage_hours.shift.lam | 0.0 | SENTINELML_FEATURES__USAGE_HOURS__SHIFT__LAM |
| features.usage_hours.shift.loc | 0.78 | SENTINELML_FEATURES__USAGE_HOURS__SHIFT__LOC |
| features.usage_hours.shift.scale | 0.08 | SENTINELML_FEATURES__USAGE_HOURS__SHIFT__SCALE |
| features.usage_hours.unit | 'hours' | SENTINELML_FEATURES__USAGE_HOURS__UNIT |
| health_scoring.anomaly_max_penalty | 20.0 | SENTINELML_HEALTH_SCORING__ANOMALY_MAX_PENALTY |
| health_scoring.anomaly_multiplier | 0.25 | SENTINELML_HEALTH_SCORING__ANOMALY_MULTIPLIER |
| health_scoring.degraded_min_score | 50.0 | SENTINELML_HEALTH_SCORING__DEGRADED_MIN_SCORE |
| health_scoring.drift_max_penalty | 40.0 | SENTINELML_HEALTH_SCORING__DRIFT_MAX_PENALTY |
| health_scoring.healthy_min_score | 85.0 | SENTINELML_HEALTH_SCORING__HEALTHY_MIN_SCORE |
| health_scoring.high_risk_max_penalty | 15.0 | SENTINELML_HEALTH_SCORING__HIGH_RISK_MAX_PENALTY |
| health_scoring.high_risk_multiplier | 1.5 | SENTINELML_HEALTH_SCORING__HIGH_RISK_MULTIPLIER |
| health_scoring.metric_round_digits | 4 | SENTINELML_HEALTH_SCORING__METRIC_ROUND_DIGITS |
| health_scoring.score_round_digits | 2 | SENTINELML_HEALTH_SCORING__SCORE_ROUND_DIGITS |
| health_scoring.scoring_note | 'Heuristic monitoring score; retraining requires review and labeled validation, not automatic deployment.' | SENTINELML_HEALTH_SCORING__SCORING_NOTE |
| health_scoring.top_root_causes_limit | 5 | SENTINELML_HEALTH_SCORING__TOP_ROOT_CAUSES_LIMIT |
| health_scoring.uncertainty_max_penalty | 25.0 | SENTINELML_HEALTH_SCORING__UNCERTAINTY_MAX_PENALTY |
| health_scoring.uncertainty_multiplier | 0.3 | SENTINELML_HEALTH_SCORING__UNCERTAINTY_MULTIPLIER |
| health_scoring.watch_min_score | 70.0 | SENTINELML_HEALTH_SCORING__WATCH_MIN_SCORE |
| logging.backup_count | 5 | SENTINELML_LOGGING__BACKUP_COUNT |
| logging.date_format | '%Y-%m-%dT%H:%M:%S%z' | SENTINELML_LOGGING__DATE_FORMAT |
| logging.format | '%(asctime)s %(levelname)s %(name)s: %(message)s' | SENTINELML_LOGGING__FORMAT |
| logging.include_timestamps | True | SENTINELML_LOGGING__INCLUDE_TIMESTAMPS |
| logging.json_logs | False | SENTINELML_LOGGING__JSON_LOGS |
| logging.level | 'INFO' | SENTINELML_LOGGING__LEVEL |
| logging.log_file_path | 'logs/sentinelml.log' | SENTINELML_LOGGING__LOG_FILE_PATH |
| logging.log_to_file | False | SENTINELML_LOGGING__LOG_TO_FILE |
| logging.max_bytes | 10485760 | SENTINELML_LOGGING__MAX_BYTES |
| logging.redact_sensitive_fields | True | SENTINELML_LOGGING__REDACT_SENSITIVE_FIELDS |
| observability.emit_feature_histograms | False | SENTINELML_OBSERVABILITY__EMIT_FEATURE_HISTOGRAMS |
| observability.emit_latency_buckets | True | SENTINELML_OBSERVABILITY__EMIT_LATENCY_BUCKETS |
| observability.environment | 'development' | SENTINELML_OBSERVABILITY__ENVIRONMENT |
| observability.prometheus_enabled | False | SENTINELML_OBSERVABILITY__PROMETHEUS_ENABLED |
| observability.prometheus_port | 9090 | SENTINELML_OBSERVABILITY__PROMETHEUS_PORT |
| observability.prometheus_prefix | 'sentinelml' | SENTINELML_OBSERVABILITY__PROMETHEUS_PREFIX |
| observability.service_name | 'sentinelml' | SENTINELML_OBSERVABILITY__SERVICE_NAME |
| observability.trace_enabled | False | SENTINELML_OBSERVABILITY__TRACE_ENABLED |
| paths.baseline_metrics_json | 'models/baseline_metrics.json' | SENTINELML_PATHS__BASELINE_METRICS_JSON |
| paths.baseline_model_joblib | 'models/baseline_model.joblib' | SENTINELML_PATHS__BASELINE_MODEL_JOBLIB |
| paths.baseline_model_json | 'models/baseline_model.json' | SENTINELML_PATHS__BASELINE_MODEL_JSON |
| paths.data_dir | 'data' | SENTINELML_PATHS__DATA_DIR |
| paths.drift_report_json | 'models/drift_report.json' | SENTINELML_PATHS__DRIFT_REPORT_JSON |
| paths.high_risk_export_csv | 'models/high_risk_observations.csv' | SENTINELML_PATHS__HIGH_RISK_EXPORT_CSV |
| paths.model_health_report_json | 'models/model_health_report.json' | SENTINELML_PATHS__MODEL_HEALTH_REPORT_JSON |
| paths.models_dir | 'models' | SENTINELML_PATHS__MODELS_DIR |
| paths.pipeline_manifest_json | 'models/pipeline_manifest.json' | SENTINELML_PATHS__PIPELINE_MANIFEST_JSON |
| paths.production_analysis_csv | 'models/production_analysis.csv' | SENTINELML_PATHS__PRODUCTION_ANALYSIS_CSV |
| paths.production_csv | 'data/production.csv' | SENTINELML_PATHS__PRODUCTION_CSV |
| paths.reference_csv | 'data/reference.csv' | SENTINELML_PATHS__REFERENCE_CSV |
| paths.root_cause_report_json | 'models/root_cause_report.json' | SENTINELML_PATHS__ROOT_CAUSE_REPORT_JSON |
| pipeline.atomic_writes | True | SENTINELML_PIPELINE__ATOMIC_WRITES |
| pipeline.auto_generate_data | True | SENTINELML_PIPELINE__AUTO_GENERATE_DATA |
| pipeline.auto_train_model | True | SENTINELML_PIPELINE__AUTO_TRAIN_MODEL |
| pipeline.dry_run | False | SENTINELML_PIPELINE__DRY_RUN |
| pipeline.fail_fast | True | SENTINELML_PIPELINE__FAIL_FAST |
| pipeline.save_run_manifest | True | SENTINELML_PIPELINE__SAVE_RUN_MANIFEST |
| pipeline.skip_anomaly | False | SENTINELML_PIPELINE__SKIP_ANOMALY |
| pipeline.skip_drift | False | SENTINELML_PIPELINE__SKIP_DRIFT |
| pipeline.skip_explainability | False | SENTINELML_PIPELINE__SKIP_EXPLAINABILITY |
| pipeline.skip_health | False | SENTINELML_PIPELINE__SKIP_HEALTH |
| pipeline.verbose | True | SENTINELML_PIPELINE__VERBOSE |
| profile | 'default' | SENTINELML_PROFILE |
| retraining.anomaly_reason_message | 'Production anomaly rate exceeded threshold.' | SENTINELML_RETRAINING__ANOMALY_REASON_MESSAGE |
| retraining.auto_trigger_enabled | False | SENTINELML_RETRAINING__AUTO_TRIGGER_ENABLED |
| retraining.drift_reason_message | 'Significant drift detected across a large proportion of input features.' | SENTINELML_RETRAINING__DRIFT_REASON_MESSAGE |
| retraining.enabled | True | SENTINELML_RETRAINING__ENABLED |
| retraining.health_score_reason_message | 'Overall model health score fell below threshold.' | SENTINELML_RETRAINING__HEALTH_SCORE_REASON_MESSAGE |
| retraining.high_risk_reason_message | 'High-risk prediction rate exceeded threshold.' | SENTINELML_RETRAINING__HIGH_RISK_REASON_MESSAGE |
| retraining.max_anomaly_rate | 0.1 | SENTINELML_RETRAINING__MAX_ANOMALY_RATE |
| retraining.max_drift_ratio | 0.4 | SENTINELML_RETRAINING__MAX_DRIFT_RATIO |
| retraining.max_high_risk_rate | 0.02 | SENTINELML_RETRAINING__MAX_HIGH_RISK_RATE |
| retraining.max_uncertainty_rate | 0.1 | SENTINELML_RETRAINING__MAX_UNCERTAINTY_RATE |
| retraining.min_cooldown_hours | 24 | SENTINELML_RETRAINING__MIN_COOLDOWN_HOURS |
| retraining.min_health_score | 70.0 | SENTINELML_RETRAINING__MIN_HEALTH_SCORE |
| retraining.require_manual_review | True | SENTINELML_RETRAINING__REQUIRE_MANUAL_REVIEW |
| retraining.severity_on_trigger | 'WARNING' | SENTINELML_RETRAINING__SEVERITY_ON_TRIGGER |
| retraining.uncertainty_reason_message | 'High prediction uncertainty exceeded threshold.' | SENTINELML_RETRAINING__UNCERTAINTY_REASON_MESSAGE |
| schema_version | '1.0.0' | SENTINELML_SCHEMA_VERSION |
| training.enabled_metrics | ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'] | SENTINELML_TRAINING__ENABLED_METRICS |
| training.min_examples_per_class | 2 | SENTINELML_TRAINING__MIN_EXAMPLES_PER_CLASS |
| training.min_rows | 10 | SENTINELML_TRAINING__MIN_ROWS |
| training.random_state | 42 | SENTINELML_TRAINING__RANDOM_STATE |
| training.save_joblib | True | SENTINELML_TRAINING__SAVE_JOBLIB |
| training.save_json_booster | True | SENTINELML_TRAINING__SAVE_JSON_BOOSTER |
| training.save_metrics_report | True | SENTINELML_TRAINING__SAVE_METRICS_REPORT |
| training.stratify | True | SENTINELML_TRAINING__STRATIFY |
| training.target_column | 'churn' | SENTINELML_TRAINING__TARGET_COLUMN |
| training.test_size | 0.2 | SENTINELML_TRAINING__TEST_SIZE |
| training.xgboost.colsample_bytree | 0.85 | SENTINELML_TRAINING__XGBOOST__COLSAMPLE_BYTREE |
| training.xgboost.eval_metric | 'logloss' | SENTINELML_TRAINING__XGBOOST__EVAL_METRIC |
| training.xgboost.gamma | 0.0 | SENTINELML_TRAINING__XGBOOST__GAMMA |
| training.xgboost.learning_rate | 0.05 | SENTINELML_TRAINING__XGBOOST__LEARNING_RATE |
| training.xgboost.max_bin | 256 | SENTINELML_TRAINING__XGBOOST__MAX_BIN |
| training.xgboost.max_depth | 5 | SENTINELML_TRAINING__XGBOOST__MAX_DEPTH |
| training.xgboost.min_child_weight | 1.0 | SENTINELML_TRAINING__XGBOOST__MIN_CHILD_WEIGHT |
| training.xgboost.n_estimators | 300 | SENTINELML_TRAINING__XGBOOST__N_ESTIMATORS |
| training.xgboost.n_jobs | -1 | SENTINELML_TRAINING__XGBOOST__N_JOBS |
| training.xgboost.random_state | 42 | SENTINELML_TRAINING__XGBOOST__RANDOM_STATE |
| training.xgboost.reg_alpha | 0.0 | SENTINELML_TRAINING__XGBOOST__REG_ALPHA |
| training.xgboost.reg_lambda | 1.0 | SENTINELML_TRAINING__XGBOOST__REG_LAMBDA |
| training.xgboost.scale_pos_weight | 1.0 | SENTINELML_TRAINING__XGBOOST__SCALE_POS_WEIGHT |
| training.xgboost.subsample | 0.85 | SENTINELML_TRAINING__XGBOOST__SUBSAMPLE |
| training.xgboost.tree_method | 'hist' | SENTINELML_TRAINING__XGBOOST__TREE_METHOD |
| uncertainty.compute_entropy | False | SENTINELML_UNCERTAINTY__COMPUTE_ENTROPY |
| uncertainty.compute_margin | False | SENTINELML_UNCERTAINTY__COMPUTE_MARGIN |
| uncertainty.decision_threshold | 0.5 | SENTINELML_UNCERTAINTY__DECISION_THRESHOLD |
| uncertainty.high_risk_label | 'HIGH' | SENTINELML_UNCERTAINTY__HIGH_RISK_LABEL |
| uncertainty.high_risk_operator | 'and' | SENTINELML_UNCERTAINTY__HIGH_RISK_OPERATOR |
| uncertainty.high_uncertainty_threshold | 0.6 | SENTINELML_UNCERTAINTY__HIGH_UNCERTAINTY_THRESHOLD |
| uncertainty.low_risk_label | 'LOW' | SENTINELML_UNCERTAINTY__LOW_RISK_LABEL |
| uncertainty.medium_risk_label | 'MEDIUM' | SENTINELML_UNCERTAINTY__MEDIUM_RISK_LABEL |
| uncertainty.medium_uncertainty_threshold | 0.3 | SENTINELML_UNCERTAINTY__MEDIUM_UNCERTAINTY_THRESHOLD |
| uncertainty.probability_tolerance | 1e-06 | SENTINELML_UNCERTAINTY__PROBABILITY_TOLERANCE |
