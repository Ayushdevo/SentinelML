import numpy as np
import pandas as pd
import pytest
from src.generate_data import build_dataset, create_production_data

@pytest.mark.parametrize("value", [np.nan, np.inf, "bad", 1+2j])
def test_shifted_features_require_finite_real_values(value):
    frame = build_dataset(20)
    frame["usage_hours"] = value
    with pytest.raises(ValueError, match="finite and real"):
        create_production_data(frame, n_samples=5)


def test_duplicate_source_columns_fail_before_sampling():
    frame = build_dataset(20)
    frame = pd.concat([frame, frame[["usage_hours"]]], axis=1)
    with pytest.raises(ValueError, match="unique"):
        create_production_data(frame, n_samples=5)


def test_shifted_demo_values_remain_in_physical_ranges():
    frame = build_dataset(20)
    frame["engagement_score"] = 0
    frame["usage_hours"] = 0
    result = create_production_data(frame, n_samples=100)
    assert result["engagement_score"].between(0, 100).all()
    assert (result[["monthly_charges", "usage_hours", "support_calls"]] >= 0).all().all()


def test_resampled_production_rows_have_unique_positional_indices():
    result = create_production_data(build_dataset(20), n_samples=100)
    assert result.index.equals(pd.RangeIndex(100))


def test_generator_requires_explicit_overwrite(tmp_path):
    from src.generate_data import main
    path = tmp_path / "reference.csv"
    path.write_text("keep me")
    with pytest.raises(SystemExit) as exc:
        main(["--output-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert path.read_text() == "keep me"
    assert not (tmp_path / "production.csv").exists()
