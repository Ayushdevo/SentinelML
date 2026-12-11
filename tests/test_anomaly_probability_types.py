import numpy as np
import pandas as pd
import pytest
from src import anomaly_detector as module


@pytest.mark.parametrize("value", ["0.5", True, 0.5+0j])
def test_analysis_rejects_coerced_model_probabilities(monkeypatch, value):
    frame = pd.DataFrame({"x": np.arange(20, dtype=float)})
    monkeypatch.setattr(module.pd, "read_csv", lambda _: frame.copy())
    class Model:
        classes_ = [0, 1]
        feature_names_in_ = ["x"]
        def predict_proba(self, x): return np.full((len(x), 2), value)
    monkeypatch.setattr(module.joblib, "load", lambda _: Model())
    with pytest.raises(ValueError, match="invalid class probabilities"):
        module.analyze_production()
