from joblib import dump
import numpy as np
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


def test_health_detects_artifact_created_after_startup(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    monkeypatch.setattr(app, "MODEL_PATH", model_path)
    client = TestClient(app.app)

    assert client.get("/health").json()["model_loaded"] is False
    dump({}, model_path)
    assert client.get("/health").json()["model_loaded"] is True


def test_predict_rejects_nonpositive_amount():
    response = TestClient(app.app).post("/predict", json={
        "amount": 0, "txn_hour": 12, "distance_from_home_km": 0,
        "velocity_1h": 0, "is_foreign": 0,
    })
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "amount"]


def test_predict_routes_scores_at_the_review_threshold(tmp_path, monkeypatch):
    class Model:
        def predict_proba(self, rows):
            return np.array([[.5, .5]])

    artifact = tmp_path / "model.joblib"
    artifact.touch()
    monkeypatch.setattr(app, "MODEL_PATH", artifact)
    monkeypatch.setattr(app, "load", lambda _: Model())

    response = TestClient(app.app).post("/predict", json={
        "amount": 10, "txn_hour": 12, "distance_from_home_km": 0,
        "velocity_1h": 0, "is_foreign": 0,
    })
    assert response.status_code == 200
    assert response.json()["prediction"] == "review"


def test_predict_uses_serialized_training_pipeline(tmp_path, monkeypatch):
    from train import FEATURES, build_pipeline, make_dataset

    data = make_dataset(n=250)
    features = data[FEATURES]
    model = build_pipeline().fit(features, data["is_fraud"])
    artifact = tmp_path / "model.joblib"
    dump(model, artifact)
    monkeypatch.setattr(app, "MODEL_PATH", artifact)

    row = features.iloc[[0]]
    response = TestClient(app.app).post("/predict", json=row.to_dict("records")[0])
    assert response.status_code == 200
    np.testing.assert_allclose(
        response.json()["fraud_probability"], model.predict_proba(row)[0, 1]
    )


def test_predict_rejects_out_of_range_hour_and_foreign_flag():
    response = TestClient(app.app).post("/predict", json={
        "amount": 10, "txn_hour": 24, "distance_from_home_km": 0,
        "velocity_1h": 0, "is_foreign": 2,
    })
    assert response.status_code == 422
    assert {error["loc"][-1] for error in response.json()["detail"]} == {
        "txn_hour", "is_foreign"
    }


def test_predict_routes_score_below_review_threshold_to_normal(tmp_path, monkeypatch):
    class Model:
        def predict_proba(self, rows):
            return np.array([[.501, .499]])

    artifact = tmp_path / "model.joblib"
    artifact.touch()
    monkeypatch.setattr(app, "MODEL_PATH", artifact)
    monkeypatch.setattr(app, "load", lambda _: Model())

    response = TestClient(app.app).post("/predict", json={
        "amount": 10, "txn_hour": 12, "distance_from_home_km": 0,
        "velocity_1h": 0, "is_foreign": 0,
    })
    assert response.status_code == 200
    assert response.json()["prediction"] == "normal"
