from fastapi.testclient import TestClient

import app


def test_model_directory_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path)
    client = TestClient(app.app)
    assert client.get("/health").json()["model_loaded"] is False
    response = client.post("/predict", json={
        "amount": 10.0,
        "txn_hour": 9,
        "distance_from_home_km": 5.0,
        "velocity_1h": 1,
        "is_foreign": 0,
    })
    assert response.status_code == 503
