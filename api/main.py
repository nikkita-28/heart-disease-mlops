"""FastAPI service for heart-disease screening.

Endpoints
---------
  GET  /               service info
  GET  /health         liveness + model-loaded check
  GET  /model-info     which model is serving, and at what threshold
  POST /predict        score one patient
  POST /predict/batch  score up to 100 patients in one call
  GET  /metrics        Prometheus metrics

Observability
------------
Beyond the standard request/latency metrics, two custom Prometheus series are
exported that are specific to THIS model:

  * heart_predictions_total{outcome}  - prediction volume split by outcome,
    so a sudden shift in the disease/no-disease ratio (a possible sign of data
    drift or an upstream data bug) is visible on the dashboard.
  * heart_prediction_probability      - a histogram of the raw predicted
    probabilities. If this distribution starts piling up near the decision
    threshold, the model is becoming uncertain and may need retraining.
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PatientFeatures,
    PredictionResponse,
)
from src.config import DECISION_THRESHOLD

# --------------------------------------------------------------------------
# Structured logging - every line carries a request id so a single prediction
# can be traced end-to-end in the logs.
# --------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("heart-screening-api")

app = FastAPI(
    title="Heart Disease Screening API",
    description=(
        "Screens patients for heart-disease risk. Tuned for recall: the "
        f"decision threshold is {DECISION_THRESHOLD}, deliberately below 0.5, "
        "because a missed case costs more than a false alarm."
    ),
    version="2.0.0",
)

# ---- Custom Prometheus metrics ----
PREDICTION_COUNTER = Counter(
    "heart_predictions_total",
    "Predictions served, split by predicted outcome.",
    ["outcome"],
)
PROBABILITY_HISTOGRAM = Histogram(
    "heart_prediction_probability",
    "Distribution of predicted disease probabilities.",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
RISK_BAND_COUNTER = Counter(
    "heart_risk_band_total",
    "Predictions served, split by risk band.",
    ["band"],
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Attach a request id, then log method, path, status and latency."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "[%s] %s %s -> %s (%.1f ms)",
        request_id, request.method, request.url.path,
        response.status_code, elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


def _record(result: dict) -> None:
    """Push a single prediction into the custom Prometheus series."""
    outcome = "disease" if result["prediction"] == 1 else "no_disease"
    PREDICTION_COUNTER.labels(outcome=outcome).inc()
    RISK_BAND_COUNTER.labels(band=result["risk_band"]).inc()
    PROBABILITY_HISTOGRAM.observe(result["probability"])


@app.get("/")
def root():
    return {
        "service": "Heart Disease Screening API",
        "version": "2.0.0",
        "decision_threshold": DECISION_THRESHOLD,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness probe: reports whether the model artifact can be loaded."""
    model_loaded = True
    try:
        from src.predict import load_model
        load_model()
    except Exception as exc:  # noqa: BLE001
        logger.error("Model failed to load: %s", exc)
        model_loaded = False
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        threshold=DECISION_THRESHOLD,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    """Report which model is currently serving traffic."""
    from src.predict import load_model

    try:
        pipeline = load_model()
        clf = pipeline.named_steps["classifier"]
        n_in = int(getattr(clf, "n_features_in_", 0))
        return ModelInfoResponse(
            model_type=type(clf).__name__,
            n_features_in=n_in,
            decision_threshold=DECISION_THRESHOLD,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("model-info failed: %s", exc)
        raise HTTPException(status_code=503, detail="Model unavailable") from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PatientFeatures):
    """Screen a single patient."""
    from src.predict import predict_one

    result = predict_one(features.model_dump())
    _record(result)
    logger.info(
        "Prediction: %s | p=%.4f | band=%s",
        result["label"], result["probability"], result["risk_band"],
    )
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest):
    """Screen a batch of patients (max 100) in a single request."""
    from src.predict import predict_one

    results = []
    for patient in payload.patients:
        result = predict_one(patient.model_dump())
        _record(result)
        results.append(PredictionResponse(**result))

    logger.info("Batch prediction: %d patients scored", len(results))
    return BatchPredictionResponse(count=len(results), results=results)
