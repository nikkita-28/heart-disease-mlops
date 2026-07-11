"""Unit tests for pipeline construction, training, and inference."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import DECISION_THRESHOLD
from src.data_preprocessing import clean_data, split_X_y
from src.predict import predict_one, risk_band
from src.train import _make_pipeline


def test_make_pipeline_structure():
    pipe = _make_pipeline(LogisticRegression())
    assert isinstance(pipe, Pipeline)
    assert "preprocessor" in pipe.named_steps
    assert "classifier" in pipe.named_steps


def test_pipeline_fits_and_predicts(raw_like_df):
    cleaned = clean_data(raw_like_df)
    X, y = split_X_y(cleaned)
    pipe = _make_pipeline(LogisticRegression(max_iter=2000))
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert set(np.unique(preds)).issubset({0, 1})
    assert len(preds) == len(X)


def test_pipeline_accepts_raw_features_only(raw_like_df):
    """The pipeline must derive engineered features itself, from raw input."""
    cleaned = clean_data(raw_like_df)
    X, y = split_X_y(cleaned)
    pipe = _make_pipeline(LogisticRegression(max_iter=2000))
    pipe.fit(X, y)
    # X has no engineered columns, yet predict_proba works end-to-end
    assert pipe.predict_proba(X).shape == (len(X), 2)


def test_predict_one_response_shape(sample_patient):
    result = predict_one(sample_patient)
    expected = {"prediction", "label", "probability", "confidence",
                "risk_band", "threshold"}
    assert set(result.keys()) == expected
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0


def test_predict_one_applies_screening_threshold(sample_patient):
    """The prediction must follow the tuned threshold, not a hard-coded 0.5."""
    result = predict_one(sample_patient)
    assert result["threshold"] == DECISION_THRESHOLD
    assert result["prediction"] == int(result["probability"] >= DECISION_THRESHOLD)


def test_predict_one_confidence_matches_predicted_class(sample_patient):
    result = predict_one(sample_patient)
    if result["prediction"] == 1:
        assert abs(result["confidence"] - result["probability"]) < 1e-6
    else:
        assert abs(result["confidence"] - (1 - result["probability"])) < 1e-6


def test_risk_band_monotonic():
    """Risk bands must escalate as probability rises."""
    assert risk_band(0.10) == "Low"
    assert risk_band(0.35) == "Moderate"
    assert risk_band(0.60) == "High"
    assert risk_band(0.95) == "Very High"
