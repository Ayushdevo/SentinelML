"""Built-in configuration profiles for common SentinelML environments and policies."""

from __future__ import annotations

from typing import Any, Dict, List

BUILTIN_PROFILES: Dict[str, Dict[str, Any]] = {
    "default": {
        "profile": "default",
        "description": "Balanced default SentinelML monitoring and inference configuration.",
    },
    "strict": {
        "profile": "strict",
        "description": "Low-tolerance drift, anomaly, and uncertainty policy for regulated deployments.",
        "drift": {
            "psi_moderate_threshold": 0.05,
            "psi_high_threshold": 0.15,
            "ks_alpha": 0.01,
            "p_value_adjustment": "bonferroni",
            "missing_shift_threshold": 0.03,
            "missing_shift_escalation_status": "HIGH",
        },
        "anomaly": {
            "n_estimators": 500,
            "contamination": 0.03,
        },
        "uncertainty": {
            "high_uncertainty_threshold": 0.45,
            "medium_uncertainty_threshold": 0.20,
            "compute_entropy": True,
            "compute_margin": True,
        },
        "health_scoring": {
            "healthy_min_score": 90.0,
            "watch_min_score": 80.0,
            "degraded_min_score": 60.0,
        },
        "retraining": {
            "max_drift_ratio": 0.20,
            "max_anomaly_rate": 0.05,
            "max_uncertainty_rate": 0.05,
            "max_high_risk_rate": 0.01,
            "min_health_score": 80.0,
            "severity_on_trigger": "CRITICAL",
        },
        "alerting": {
            "enabled": True,
            "on_drift_moderate": True,
            "on_drift_high": True,
            "on_health_degraded": True,
            "on_health_critical": True,
            "on_retraining_recommended": True,
            "anomaly_spike_threshold": 0.08,
        },
    },
    "balanced": {
        "profile": "balanced",
        "description": "Balanced sensitivity matching standard PSI (0.10/0.25) and Holm adjustment.",
        "drift": {
            "psi_moderate_threshold": 0.10,
            "psi_high_threshold": 0.25,
            "ks_alpha": 0.05,
            "p_value_adjustment": "holm",
        },
        "retraining": {
            "max_drift_ratio": 0.40,
            "max_anomaly_rate": 0.10,
            "max_uncertainty_rate": 0.10,
            "max_high_risk_rate": 0.02,
            "min_health_score": 70.0,
        },
    },
    "lenient": {
        "profile": "lenient",
        "description": "Relaxed thresholds to reduce alert fatigue during noisy ramp-up periods.",
        "drift": {
            "psi_moderate_threshold": 0.18,
            "psi_high_threshold": 0.35,
            "ks_alpha": 0.10,
            "missing_shift_threshold": 0.20,
        },
        "anomaly": {
            "contamination": 0.08,
        },
        "uncertainty": {
            "high_uncertainty_threshold": 0.70,
            "medium_uncertainty_threshold": 0.40,
        },
        "health_scoring": {
            "healthy_min_score": 80.0,
            "watch_min_score": 60.0,
            "degraded_min_score": 40.0,
        },
        "retraining": {
            "max_drift_ratio": 0.60,
            "max_anomaly_rate": 0.18,
            "max_uncertainty_rate": 0.18,
            "max_high_risk_rate": 0.05,
            "min_health_score": 60.0,
            "severity_on_trigger": "INFO",
        },
    },
    "production": {
        "profile": "production",
        "description": "Hardened production runtime with JSON logging, Prometheus metrics, and alerts.",
        "api": {
            "host": "0.0.0.0",
            "port": 8000,
            "workers": 4,
            "reload": False,
            "log_level": "info",
            "enable_docs": False,
            "expose_error_details": False,
        },
        "logging": {
            "level": "INFO",
            "json_logs": True,
            "log_to_file": True,
            "redact_sensitive_fields": True,
        },
        "alerting": {
            "enabled": True,
            "on_drift_high": True,
            "on_health_degraded": True,
            "on_health_critical": True,
            "on_retraining_recommended": True,
            "cooldown_minutes": 30,
        },
        "observability": {
            "prometheus_enabled": True,
            "trace_enabled": True,
            "environment": "production",
            "emit_feature_histograms": True,
        },
        "pipeline": {
            "fail_fast": True,
            "atomic_writes": True,
            "save_run_manifest": True,
            "verbose": False,
        },
    },
    "staging": {
        "profile": "staging",
        "description": "Pre-production staging profile with API docs enabled and structured logs.",
        "api": {
            "host": "0.0.0.0",
            "port": 8000,
            "workers": 2,
            "enable_docs": True,
            "expose_error_details": True,
        },
        "logging": {
            "level": "DEBUG",
            "json_logs": True,
        },
        "observability": {
            "prometheus_enabled": True,
            "environment": "staging",
        },
        "alerting": {
            "enabled": True,
            "on_drift_moderate": False,
            "cooldown_minutes": 120,
        },
    },
    "development": {
        "profile": "development",
        "description": "Local developer profile with reload enabled, verbose logs, and debug detail.",
        "api": {
            "host": "127.0.0.1",
            "port": 8000,
            "workers": 1,
            "reload": True,
            "log_level": "debug",
            "enable_docs": True,
            "expose_error_details": True,
        },
        "logging": {
            "level": "DEBUG",
            "json_logs": False,
            "log_to_file": False,
        },
        "observability": {
            "environment": "development",
        },
        "dashboard": {
            "auto_refresh_seconds": 30,
        },
    },
    "ci-smoke": {
        "profile": "ci-smoke",
        "description": "Fast lightweight profile for CI smoke tests and rapid pipeline verification.",
        "data_generation": {
            "n_samples": 400,
            "train_split_rows": 300,
            "production_sample_size": 100,
        },
        "training": {
            "xgboost": {
                "n_estimators": 20,
                "max_depth": 3,
                "n_jobs": 1,
            }
        },
        "anomaly": {
            "n_estimators": 25,
            "n_jobs": 1,
        },
        "explainability": {
            "max_background_samples": 100,
        },
        "observability": {
            "environment": "test",
        },
    },
    "high-throughput": {
        "profile": "high-throughput",
        "description": "Optimized API and batch serving profile for high-volume inference workloads.",
        "api": {
            "workers": 8,
            "max_batch_size": 1000,
            "request_timeout_seconds": 60.0,
            "cache_model": True,
            "log_level": "warning",
        },
        "training": {
            "xgboost": {
                "tree_method": "hist",
                "n_jobs": -1,
            }
        },
        "explainability": {
            "approximate": True,
            "max_background_samples": 500,
        },
        "observability": {
            "prometheus_enabled": True,
            "emit_latency_buckets": True,
            "environment": "production",
        },
    },
}


def list_profiles() -> List[str]:
    """Return sorted names of all built-in configuration profiles."""
    return sorted(BUILTIN_PROFILES.keys())


def get_profile_overrides(name: str) -> Dict[str, Any]:
    """Return a deep copy of override dictionary for the named built-in profile."""
    import copy

    key = name.strip().lower()
    if key not in BUILTIN_PROFILES:
        available = ", ".join(list_profiles())
        raise ValueError(f"Unknown configuration profile {name!r}. Available: {available}")
    return copy.deepcopy(BUILTIN_PROFILES[key])
