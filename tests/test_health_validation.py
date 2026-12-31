"""Malformed production summaries must not produce reassuring health reports."""
import json

import pandas as pd
import pytest

from src import retraining_engine as engine


@pytest.mark.parametrize("column, value, expected", [
    ("is_anomaly", 2, "is_anomaly"),
    ("high_uncertainty", -1, "high_uncertainty"),
    ("prediction_risk", "UNKNOWN", "prediction_risk"),
])
def test_invalid_health_input_is_rejected(tmp_path, monkeypatch, column, value, expected):
    drift = tmp_path / "drift.json"
    causes = tmp_path / "causes.json"
    analysis = tmp_path / "production.csv"
    output = tmp_path / "health.json"
    drift.write_text(json.dumps({
        "features": {"signal": {"status": "STABLE"}},
        "drifted_features": [],
        "number_of_drifted_features": 0,
    }), encoding="utf-8")
    causes.write_text(json.dumps({"high_risk_root_causes": {}}), encoding="utf-8")
    row = {"is_anomaly": 0, "high_uncertainty": 0, "prediction_risk": "LOW"}
    row[column] = value
    pd.DataFrame([row]).to_csv(analysis, index=False)
    monkeypatch.setattr(engine, "DRIFT_PATH", drift)
    monkeypatch.setattr(engine, "ROOT_CAUSE_PATH", causes)
    monkeypatch.setattr(engine, "PRODUCTION_PATH", analysis)
    monkeypatch.setattr(engine, "OUTPUT_PATH", output)
    with pytest.raises(ValueError, match=expected):
        engine.calculate_health()
    assert not output.exists()


@pytest.mark.parametrize("invalid_property", ['"ignored": NaN', '"ignored": 1e999'])
def test_health_pipeline_rejects_nonfinite_report_json(tmp_path, monkeypatch, invalid_property):
    drift = tmp_path / "drift.json"
    drift.write_text("{" + invalid_property + "}", encoding="utf-8")
    monkeypatch.setattr(engine, "DRIFT_PATH", drift)
    with pytest.raises(ValueError, match="Nonfinite JSON number"):
        engine.calculate_health()


def test_health_accepts_all_four_risk_flag_combinations(tmp_path, monkeypatch):
    drift = tmp_path / "drift.json"
    causes = tmp_path / "causes.json"
    production = tmp_path / "production.csv"
    output = tmp_path / "health.json"
    drift.write_text(json.dumps({
        "features": {"signal": {"status": "STABLE"}},
        "drifted_features": [],
        "number_of_drifted_features": 0,
    }), encoding="utf-8")
    causes.write_text(json.dumps({
        "high_risk_observations": 1,
        "high_risk_root_causes": {"signal": 100},
    }), encoding="utf-8")
    production.write_text(
        "is_anomaly,high_uncertainty,prediction_risk\n"
        "0,0,LOW\n1,0,MEDIUM\n0,1,MEDIUM\n1,1,HIGH\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(engine, "DRIFT_PATH", drift)
    monkeypatch.setattr(engine, "ROOT_CAUSE_PATH", causes)
    monkeypatch.setattr(engine, "PRODUCTION_PATH", production)
    monkeypatch.setattr(engine, "OUTPUT_PATH", output)
    engine.calculate_health()
    assert output.is_file()
