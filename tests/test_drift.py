import json

import numpy as np
import pytest
import pandas as pd

from src import drift_detector
from src.drift_detector import adjust_p_values_holm, calculate_psi


def test_identical_constant_populations_have_zero_drift():
    assert calculate_psi([7] * 30, [7] * 20) == 0


def test_constant_population_shift_is_detected():
    assert calculate_psi([7] * 30, [9] * 20) > 0.25


@pytest.mark.parametrize("reference, production", [([], [1]), ([1], []), ([1, np.inf], [1])])
def test_invalid_psi_samples_fail_clearly(reference, production):
    with pytest.raises(ValueError):
        calculate_psi(reference, production)


def test_missingness_shift_is_reported_even_with_stable_values(tmp_path, monkeypatch):
    reference = pd.DataFrame({"signal": [1.0] * 30, "churn": [0, 1] * 15})
    production = pd.DataFrame({"signal": [1.0] * 20 + [np.nan] * 10})
    reference.to_csv(tmp_path / "reference.csv", index=False)
    production.to_csv(tmp_path / "production.csv", index=False)
    monkeypatch.setattr(drift_detector, "REFERENCE_PATH", tmp_path / "reference.csv")
    monkeypatch.setattr(drift_detector, "PRODUCTION_PATH", tmp_path / "production.csv")
    monkeypatch.setattr(drift_detector, "OUTPUT_PATH", tmp_path / "drift.json")

    drift_detector.detect_drift()

    import json
    report = json.loads((tmp_path / "drift.json").read_text())
    assert report["overall_drift_detected"] is True
    assert report["features"]["signal"]["status"] == "MODERATE"
    assert report["features"]["signal"]["production_count"] == 20
    assert report["features"]["signal"]["adjusted_p_value"] == report["features"]["signal"]["p_value"]


@pytest.mark.parametrize("bins", [0, 1, 2.5, True, "10"])
def test_psi_rejects_noninteger_or_too_few_bins(bins):
    with pytest.raises(ValueError, match="PSI bins"):
        calculate_psi([1.0, 2.0], [2.0, 3.0], bins=bins)


def test_holm_adjustment_controls_familywise_false_positives():
    assert adjust_p_values_holm([0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )


def test_holm_adjustment_rejects_invalid_p_values():
    with pytest.raises(ValueError, match="KS p-values"):
        adjust_p_values_holm([0.01, np.nan])


def test_drift_fails_clearly_when_feature_type_changes(tmp_path, monkeypatch):
    reference = pd.DataFrame({"signal": [1.0, 2.0], "churn": [0, 1]})
    production = pd.DataFrame({"signal": ["bad", "values"]})
    reference.to_csv(tmp_path / "reference.csv", index=False)
    production.to_csv(tmp_path / "production.csv", index=False)
    monkeypatch.setattr(drift_detector, "REFERENCE_PATH", tmp_path / "reference.csv")
    monkeypatch.setattr(drift_detector, "PRODUCTION_PATH", tmp_path / "production.csv")
    monkeypatch.setattr(drift_detector, "OUTPUT_PATH", tmp_path / "drift.json")
    with pytest.raises(ValueError, match="signal.*numeric"):
        drift_detector.detect_drift()
    assert not (tmp_path / "drift.json").exists()


def test_drift_rejects_unexpected_production_columns(tmp_path, monkeypatch):
    reference = pd.DataFrame({"signal": [1.0, 2.0], "churn": [0, 1]})
    production = pd.DataFrame({"signal": [1.0, 2.0], "unexpected": [3.0, 4.0]})
    reference.to_csv(tmp_path / "reference.csv", index=False)
    production.to_csv(tmp_path / "production.csv", index=False)
    monkeypatch.setattr(drift_detector, "REFERENCE_PATH", tmp_path / "reference.csv")
    monkeypatch.setattr(drift_detector, "PRODUCTION_PATH", tmp_path / "production.csv")
    monkeypatch.setattr(drift_detector, "OUTPUT_PATH", tmp_path / "drift.json")

    with pytest.raises(ValueError, match="unexpected columns: unexpected"):
        drift_detector.detect_drift()
    assert not (tmp_path / "drift.json").exists()


def test_drift_accepts_optional_production_target_column(tmp_path, monkeypatch):
    reference = pd.DataFrame({"signal": [1.0, 2.0], "churn": [0, 1]})
    production = pd.DataFrame({"signal": [1.0, 2.0], "churn": [1, 0]})
    reference.to_csv(tmp_path / "reference.csv", index=False)
    production.to_csv(tmp_path / "production.csv", index=False)
    monkeypatch.setattr(drift_detector, "REFERENCE_PATH", tmp_path / "reference.csv")
    monkeypatch.setattr(drift_detector, "PRODUCTION_PATH", tmp_path / "production.csv")
    monkeypatch.setattr(drift_detector, "OUTPUT_PATH", tmp_path / "drift.json")

    drift_detector.detect_drift()

    report = json.loads((tmp_path / "drift.json").read_text())
    assert list(report["features"]) == ["signal"]


def test_pipeline_psi_separates_adjacent_count_categories():
    reference = [0] * 80 + [1] * 10 + [2] * 10
    production = [0] * 80 + [2] * 20
    assert calculate_psi(reference, reference) == 0
    assert calculate_psi(reference, production) > 0.25


def test_pipeline_psi_distinguishes_adjacent_float_constants():
    lower = 0.5
    upper = np.nextafter(lower, 1.0)
    assert calculate_psi([lower] * 10, [upper] * 10) > 0.25


def test_drift_csv_rejects_ambiguous_original_feature_names(tmp_path):
    path = tmp_path / "production.csv"
    path.write_text("signal,signal\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="production.csv contains duplicate columns"):
        drift_detector.read_drift_inputs(path)
    path.write_text("signal,\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="named columns"):
        drift_detector.read_drift_inputs(path)


@pytest.mark.parametrize("row", ["999,1,0", "1", "1\\x00,0"])
def test_drift_csv_rejects_rows_that_pandas_would_silently_reinterpret(tmp_path, row):
    path = tmp_path / "production.csv"
    path.write_text("signal,churn\n" + row.replace("\\x00", "\x00") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row width|NUL character"):
        drift_detector.read_drift_inputs(path)
