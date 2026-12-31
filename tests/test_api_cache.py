from fastapi.testclient import TestClient
from api import main


def test_monitoring_and_prediction_errors_are_not_cached():
    client = TestClient(main.app)
    for route in ("/health", "/metrics", "/ready"):
        assert client.get(route).headers["cache-control"] == "no-store"
    assert client.post("/predict", json={}).headers["cache-control"] == "no-store"
