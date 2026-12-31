"""Integration tests verifying SentinelMLConfig drives generate, train, drift, and pipeline."""

from __future__ import annotations

from pathlib import Path

from src import anomaly_detector, drift_detector, generate_data, retraining_engine, root_cause, train
from src.config import load_config


def test_generate_dataset_respects_config() -> None:
    cfg = load_config(profile="ci-smoke", use_env=False)
    df = generate_data.build_dataset(config=cfg)
    assert len(df) == cfg.data_generation.n_samples
    assert cfg.training.target_column in df.columns
    for name, spec in cfg.features.items():
        assert df[name].min() >= spec.min_value
        assert df[name].max() <= spec.max_value

    prod = generate_data.create_production_data(df.iloc[: cfg.data_generation.train_split_rows], config=cfg)
    assert len(prod) == cfg.data_generation.production_sample_size


def test_full_pipeline_runs_with_ci_smoke_profile(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(profile="ci-smoke", use_env=False)
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir()
    models_dir.mkdir()

    ref_path = data_dir / "reference.csv"
    prod_path = data_dir / "production.csv"
    model_path = models_dir / "baseline_model.joblib"
    drift_path = models_dir / "drift_report.json"
    analysis_path = models_dir / "production_analysis.csv"
    root_path = models_dir / "root_cause_report.json"
    health_path = models_dir / "model_health_report.json"

    df = generate_data.build_dataset(config=cfg)
    split = cfg.data_generation.train_split_rows
    df.iloc[:split].to_csv(ref_path, index=False)
    generate_data.create_production_data(df.iloc[split:], config=cfg).to_csv(prod_path, index=False)

    monkeypatch.setattr(train, "DATA_PATH", ref_path)
    monkeypatch.setattr(train, "MODEL_DIR", models_dir)
    monkeypatch.setattr(drift_detector, "REFERENCE_PATH", ref_path)
    monkeypatch.setattr(drift_detector, "PRODUCTION_PATH", prod_path)
    monkeypatch.setattr(drift_detector, "OUTPUT_PATH", drift_path)
    monkeypatch.setattr(anomaly_detector, "REFERENCE_PATH", ref_path)
    monkeypatch.setattr(anomaly_detector, "PRODUCTION_PATH", prod_path)
    monkeypatch.setattr(anomaly_detector, "MODEL_PATH", model_path)
    monkeypatch.setattr(anomaly_detector, "OUTPUT_PATH", analysis_path)
    monkeypatch.setattr(root_cause, "MODEL_PATH", model_path)
    monkeypatch.setattr(root_cause, "PRODUCTION_PATH", analysis_path)
    monkeypatch.setattr(root_cause, "OUTPUT_PATH", root_path)
    monkeypatch.setattr(retraining_engine, "DRIFT_PATH", drift_path)
    monkeypatch.setattr(retraining_engine, "ROOT_CAUSE_PATH", root_path)
    monkeypatch.setattr(retraining_engine, "PRODUCTION_PATH", analysis_path)
    monkeypatch.setattr(retraining_engine, "OUTPUT_PATH", health_path)

    train.train(config=cfg)
    drift_detector.detect_drift(config=cfg)
    anomaly_detector.analyze_production(config=cfg)
    root_cause.analyze_root_causes(config=cfg)
    retraining_engine.calculate_health(config=cfg)

    for artifact in (model_path, drift_path, analysis_path, root_path, health_path):
        assert artifact.exists()
