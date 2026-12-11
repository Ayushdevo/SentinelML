from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from api import main


@pytest.mark.parametrize("classes,names", [([0, 2], None), ([0, 1], ["wrong"])])
def test_readiness_rejects_incompatible_model_metadata(tmp_path, monkeypatch, classes, names):
    path = tmp_path / "artifact"
    path.touch()
    monkeypatch.setattr(main, "MODEL_PATH", path)
    monkeypatch.setattr(main, "HEALTH_PATH", path)
    monkeypatch.setattr(main, "model_health", lambda: {})
    model = SimpleNamespace(classes_=classes)
    if names is not None:
        model.feature_names_in_ = names
    monkeypatch.setattr(main, "load_model", lambda: model)
    with pytest.raises(HTTPException) as exc:
        main.readiness()
    assert exc.value.status_code == 503
