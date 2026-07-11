"""Integration tests for the FastAPI endpoints."""
from fastapi.testclient import TestClient

from api.main import app
from src.config import DECISION_THRESHOLD

client = TestClient(app)


def test_root_reports_threshold():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["decision_threshold"] == DECISION_THRESHOLD


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_reports_serving_model():
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["model_type"]                      # non-empty class name
    assert body["n_features_in"] > 0
    assert body["decision_threshold"] == DECISION_THRESHOLD


def test_predict_returns_risk_band(sample_patient):
    r = client.post("/predict", json=sample_patient)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert body["risk_band"] in ("Low", "Moderate", "High", "Very High")
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_batch(sample_patient):
    """The batch endpoint should score every patient supplied."""
    payload = {"patients": [sample_patient, sample_patient, sample_patient]}
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 3
    assert len(body["results"]) == 3


def test_predict_batch_rejects_empty():
    r = client.post("/predict/batch", json={"patients": []})
    assert r.status_code == 422


def test_predict_missing_field(sample_patient):
    bad = dict(sample_patient)
    del bad["age"]
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_out_of_range(sample_patient):
    bad = dict(sample_patient)
    bad["age"] = 999
    assert client.post("/predict", json=bad).status_code == 422


def test_request_id_header(sample_patient):
    """Every response should carry a traceable request id."""
    r = client.post("/predict", json=sample_patient)
    assert "X-Request-ID" in r.headers


def test_metrics_exposes_custom_series(sample_patient):
    client.post("/predict", json=sample_patient)
    text = client.get("/metrics").text
    assert "heart_predictions_total" in text
    assert "heart_prediction_probability" in text
    assert "heart_risk_band_total" in text
