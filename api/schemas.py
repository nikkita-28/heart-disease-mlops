"""Pydantic models defining the API request and response contracts.

Only the RAW clinical fields are accepted from the caller; the engineered
features (heart-rate reserve ratio, cholesterol/age ratio, BP stage) are
derived server-side inside the model pipeline, so the client never has to know
about them.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    """One patient's clinical record. Ranges mirror the UCI dataset."""

    age: float = Field(..., ge=1, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="1 = male, 0 = female")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: float = Field(..., ge=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=100, le=650, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0-2)")
    thalach: float = Field(..., ge=60, le=250, description="Max heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression from exercise")
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-4)")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia (0-3)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
                "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
                "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = no disease, 1 = disease")
    label: str = Field(..., description="Human-readable prediction")
    probability: float = Field(..., description="P(disease)")
    confidence: float = Field(..., description="Confidence in the predicted class")
    risk_band: str = Field(..., description="Low / Moderate / High / Very High")
    threshold: float = Field(..., description="Screening threshold applied")


class BatchPredictionRequest(BaseModel):
    """Score several patients in one call (useful for clinic batch uploads)."""

    patients: list[PatientFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    count: int
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    threshold: float


class ModelInfoResponse(BaseModel):
    """Surfaces which model is actually serving traffic - useful in production."""

    model_type: str
    n_features_in: int
    decision_threshold: float
