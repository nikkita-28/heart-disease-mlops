"""Inference helper: load the saved pipeline and score new patients.

The saved model.pkl is a full sklearn Pipeline (feature engineering ->
preprocessing -> classifier), so raw clinical values go straight in and the
exact transforms used at training time are re-applied. No train/serve skew.

The tuned screening threshold (config.DECISION_THRESHOLD) is applied here
rather than relying on sklearn's default 0.5 argmax, and the probability is
also mapped to a coarse risk band, which is more useful to a clinician than a
bare 0/1.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from src.config import DECISION_THRESHOLD, MODEL_PATH, RAW_INPUT_FEATURES

# Probability cut-points for the human-readable risk band.
RISK_BANDS = [
    (0.25, "Low"),
    (0.50, "Moderate"),
    (0.75, "High"),
    (1.01, "Very High"),
]


def risk_band(probability: float) -> str:
    """Map P(disease) onto a coarse, human-readable risk band."""
    for upper, label in RISK_BANDS:
        if probability < upper:
            return label
    return "Very High"


@lru_cache(maxsize=1)
def load_model(model_path: str = str(MODEL_PATH)):
    """Load and cache the trained pipeline (loaded once per process)."""
    return joblib.load(model_path)


def predict_one(features: dict) -> dict:
    """Score a single patient record.

    Returns the binary prediction (at the screening threshold), a label, the
    raw disease probability, the model's confidence in the class it chose, and
    a risk band.
    """
    model = load_model()

    # Only the RAW columns are supplied; engineered features are derived inside
    # the pipeline. Order the columns exactly as the pipeline expects.
    row = {col: features.get(col) for col in RAW_INPUT_FEATURES}
    X = pd.DataFrame([row], columns=RAW_INPUT_FEATURES)

    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= DECISION_THRESHOLD)

    return {
        "prediction": pred,
        "label": "Heart Disease" if pred == 1 else "No Heart Disease",
        "probability": round(proba, 4),
        "confidence": round(proba if pred == 1 else 1 - proba, 4),
        "risk_band": risk_band(proba),
        "threshold": DECISION_THRESHOLD,
    }


if __name__ == "__main__":
    sample = {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
    }
    print(predict_one(sample))
