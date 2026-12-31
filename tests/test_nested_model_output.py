import numpy as np
import pandas as pd
from src import train as module


def test_training_creates_nested_model_directory(tmp_path, monkeypatch):
    frame = pd.DataFrame({"feature": np.arange(20), "churn": [0, 1] * 10})
    monkeypatch.setattr(module, "read_drift_inputs", lambda _: frame)
    class Model:
        def fit(self, x, y): return self
        def predict(self, x): return np.zeros(len(x), dtype=int)
        def predict_proba(self, x): return np.tile([0.6, 0.4], (len(x), 1))
        def get_booster(self): return self
        def save_model(self, path): path.write_text("model")
    monkeypatch.setattr(module, "XGBClassifier", lambda **kwargs: Model())
    monkeypatch.setattr(module.joblib, "dump", lambda model, path: path.write_bytes(b"model"))
    output = tmp_path / "nested" / "models"
    monkeypatch.setattr(module, "MODEL_DIR", output)
    module.train()
    assert (output / "baseline_model.joblib").read_bytes() == b"model"
    assert (output / "baseline_metrics.json").is_file()
