# Heart Disease Screening — End-to-End MLOps Pipeline

An end-to-end MLOps project that trains a heart-disease **screening** classifier on
the UCI Heart Disease dataset and serves it as a containerized, monitored REST API.
It covers the full stack: data acquisition, EDA, feature engineering, model
development with experiment tracking, packaging, automated testing, CI/CD,
containerization, Kubernetes deployment, and monitoring.

---

## Design decisions

This project is framed as a **clinical screening** task, and several choices follow
from that framing rather than from defaults:

| Decision | Choice | Why |
|---|---|---|
| Selection metric | **F2 (recall-weighted)**, not accuracy | A false negative (missing a sick patient) costs far more than a false positive (an extra test). F-beta with β=2 weights recall 2× precision. |
| Decision threshold | **0.45**, not 0.50 | Deliberately biased toward catching cases. Applied in `predict.py`, surfaced in the API response. |
| Imputation | **KNN (k=5)** | Clinical variables are correlated (age ↔ max heart rate); KNN preserves that structure where a median fill flattens it. |
| Scaling | **RobustScaler** | `chol` and `oldpeak` carry clear outliers; median/IQR scaling stops them distorting everyone else. |
| Cross-validation | **10-fold stratified** | The dataset is small (~300 rows), so more folds give a less noisy estimate at negligible cost. |
| Candidate models | LogReg, Random Forest, **Gradient Boosting** | Interpretable baseline vs. two non-linear learners, to test whether added complexity is justified. |

### Engineered features

Three domain-motivated features are derived in `src/feature_engineering.py`, inside
the pipeline (so there is no train/serve skew):

- **`hr_reserve_ratio`** = `thalach / (220 - age)` — the achieved max heart rate as a
  fraction of the age-predicted ceiling. Captures *chronotropic competence*: a
  thalach of 150 means very different things at 40 vs 70.
- **`chol_age_ratio`** = `chol / age` — cholesterol drifts up with age, so the raw
  number is ambiguous; this flags patients who are high *for their age band*.
- **`bp_category`** — resting BP bucketed into clinical hypertension stages, which is
  how a clinician actually reads the number.

---

## Architecture

```
                +--------------------+
   raw data --> | data_preprocessing | --> FeatureEngineer -> ColumnTransformer
                +--------------------+
                          |
                          v
                +--------------------+     MLflow (params, metrics, ROC,
                |      train.py      | --> confusion matrix, feature
                | 3 models, F2, 10CV |     importance, model artifacts)
                +--------------------+
                          | best model.pkl + preprocessor.pkl
                          v
                +--------------------+
                |   FastAPI (api/)   |  /predict  /predict/batch
                |                    |  /health   /model-info  /metrics
                +--------------------+
                          | Docker image
                          v
                +--------------------+     +------------+    +---------+
                |  Kubernetes pods   | --> | Prometheus | -> | Grafana |
                | (Deployment + Svc) |     +------------+    +---------+
                +--------------------+
```

CI/CD (GitHub Actions): **lint → test → train → docker build & smoke-test**.

---

## Project structure

```
heart-disease-mlops/
├── data/download_data.py        # fetch UCI dataset (ucimlrepo + mirror fallback)
├── notebooks/
│   ├── 01_eda.ipynb             # exploratory data analysis
│   └── 02_model_training.ipynb  # training walkthrough
├── src/
│   ├── config.py                # paths, features, thresholds, hyperparameter grids
│   ├── data_preprocessing.py    # cleaning + reusable preprocessing pipeline
│   ├── feature_engineering.py   # domain-driven features (sklearn transformer)
│   ├── train.py                 # tuning, CV, MLflow logging, model selection
│   ├── evaluate.py              # metrics + ROC / confusion matrix / importance plots
│   └── predict.py               # inference helper (threshold + risk banding)
├── api/                         # FastAPI service
├── tests/                       # pytest suite (34 tests)
├── Dockerfile                   # serving image
├── docker-compose.yml           # API + Prometheus + Grafana
├── k8s/                         # deployment, service, ingress, Helm chart
├── monitoring/                  # Prometheus config + Grafana provisioning
└── .github/workflows/ci-cd.yml  # CI/CD pipeline
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/nikkita-28/heart-disease-mlops.git
cd heart-disease-mlops

# 2. Create a virtual environment (Python 3.11)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Python version:** use 3.11 to match the Dockerfile and CI environment.

---

## 1. Get the data

```bash
python data/download_data.py
```

Downloads the UCI Heart Disease dataset to `data/raw/heart_disease.csv`.
Tries the `ucimlrepo` API first, falling back to a public GitHub mirror.

## 2. Explore

```bash
jupyter notebook notebooks/01_eda.ipynb
```

## 3. Train + track experiments

```bash
python -m src.train
```

Trains **Logistic Regression, Random Forest, and Gradient Boosting** with
`GridSearchCV` (10-fold stratified CV), selecting on **F2** (recall-weighted).
All runs are logged to MLflow; the winning model is saved to `models/model.pkl`
and the fitted preprocessor to `models/preprocessor.pkl`.

View experiment tracking:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

### Results

| Model | Test F2 | Recall | Specificity | Precision | Accuracy | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✅ | **0.873** | **0.943** | 0.610 | 0.674 | 0.763 | **0.884** |
| Gradient Boosting | 0.769 | 0.800 | 0.659 | 0.667 | 0.724 | 0.804 |
| Random Forest | 0.758 | 0.771 | **0.732** | **0.711** | 0.750 | 0.824 |

**Logistic Regression** wins on both F2 and ROC-AUC. With ~300 rows and largely
linear clinical relationships, the tree ensembles had the capacity to overfit
without enough data to justify it — the simpler model generalized better.

The grid independently converged on `C=0.05` (heavy regularization) with
`class_weight='balanced'`: the F2 objective pushed it toward a cautious,
recall-hungry model without any manual nudging.

Note the trade-off F2 enforces. LogReg catches **94.3%** of diseased patients but
clears only 61% of healthy ones. Random Forest is the mirror image — best
specificity and precision, but it misses ~23% of sick patients, which is the wrong
trade for a screening tool. Had we optimized for **accuracy**, all three models
would look nearly interchangeable (0.72–0.76) and the choice would have been close
to arbitrary; F2 separates them cleanly (0.873 vs 0.758).

*Caveat: the test set is only 76 rows, so these point estimates carry real
variance — CV F2 for LogReg was 0.805, below its test score.*

## 4. Run tests

```bash
pytest        # 34 tests across preprocessing, feature engineering, model, API
```

---

## Run the API

### Locally (without Docker)

```bash
uvicorn api.main:app --reload --port 8000
```

- Swagger UI: http://localhost:8000/docs
- Health: http://localhost:8000/health
- Metrics: http://localhost:8000/metrics

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,
       "restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,
       "slope":0,"ca":0,"thal":1}'
```

Response:

```json
{
  "prediction": 1,
  "label": "Heart Disease",
  "probability": 0.4527,
  "confidence": 0.4527,
  "risk_band": "Moderate",
  "threshold": 0.45
}
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Score one patient |
| `POST` | `/predict/batch` | Score up to 100 patients in one call |
| `GET` | `/health` | Liveness + model-loaded check |
| `GET` | `/model-info` | Which model is currently serving |
| `GET` | `/metrics` | Prometheus metrics |

Every response carries an `X-Request-ID` header for log tracing.

### With Docker

```bash
# Make sure a trained model exists first (python -m src.train)
docker build -t heart-disease-api:latest .
docker run -p 8000:8000 heart-disease-api:latest
```

The image includes a `HEALTHCHECK` that polls `/health`, so `docker ps` reports
container health directly.

---

## Monitoring stack (API + Prometheus + Grafana)

```bash
docker compose up --build
```

| Service    | URL                        | Notes           |
|------------|----------------------------|-----------------|
| API        | http://localhost:8000/docs | Swagger UI      |
| Prometheus | http://localhost:9090      | metrics/targets |
| Grafana    | http://localhost:3000      | admin / admin   |

The dashboard **"Heart Disease Screening API — Monitoring"** is auto-provisioned
with six panels: request rate, prediction outcomes, latency (p95), total
predictions served, risk-band distribution, and a probability-distribution
**drift signal**.

Beyond standard HTTP metrics, three model-specific Prometheus series are exported:

- `heart_predictions_total{outcome}` — volume split by predicted outcome. A sudden
  shift in the disease/no-disease ratio can indicate data drift or an upstream bug.
- `heart_risk_band_total{band}` — volume split by risk band.
- `heart_prediction_probability` — histogram of raw predicted probabilities. If this
  starts piling up near the 0.45 threshold, the model is becoming uncertain and may
  need retraining.

---

## Kubernetes deployment

### Docker Desktop Kubernetes (used here)

Enable Kubernetes in Docker Desktop → **Settings → Kubernetes → Enable**.

```bash
docker build -t heart-disease-api:latest .

kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

kubectl get pods
kubectl get svc

kubectl port-forward svc/heart-disease-api 8080:80
# open http://localhost:8080/docs
```

The Deployment runs **2 replicas** with liveness and readiness probes against
`/health`, plus CPU/memory requests and limits.

### Helm

```bash
helm install heart k8s/helm
kubectl get pods,svc
```

### Minikube

```bash
minikube start
eval $(minikube docker-env)
docker build -t heart-disease-api:latest .

kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
minikube service heart-disease-api
```

### Cloud (GKE / EKS / AKS)

Push the image to a registry, update `image` in `k8s/deployment.yaml` (or
`k8s/helm/values.yaml`), then `kubectl apply -f k8s/`. The `Service` is a
`LoadBalancer`, which provisions an external IP on managed clusters.

---

## CI/CD

`.github/workflows/ci-cd.yml` runs on every push / PR to `main`:

1. **lint** — flake8; hard-fails on syntax errors and undefined names
2. **test** — installs deps, downloads data, trains, runs the pytest suite;
   uploads the trained model and MLflow DB as build artifacts
3. **docker-build** — builds the serving image and smoke-tests `/health` inside
   a running container

The pipeline fails on any lint, test, or build error.

---

## Tech stack

Python 3.11 · scikit-learn · MLflow · FastAPI · Docker · Kubernetes · Helm ·
Prometheus · Grafana · GitHub Actions · pytest

---

## Notes on reproducibility

- All randomness is seeded (`RANDOM_STATE = 2024` in `src/config.py`).
- Feature engineering and preprocessing live **inside** the saved pipeline, so
  training and serving apply byte-identical transforms — no train/serve skew.
- Dependencies are pinned in `requirements.txt`.
- The Dockerfile, CI runner, and recommended local environment all use Python 3.11.

## Accessing the API (Local Kubernetes)
 
### Prerequisites
 
- Docker Desktop with Kubernetes enabled (or Minikube running)
- `kubectl` available on PATH
- Repository cloned locally
### 1. Build the image
 
```bash
docker build -t heart-disease-api:latest .
```
 
If using Minikube, point your shell at Minikube's Docker daemon first so the image is visible to the cluster:
 
```bash
# macOS / Linux
eval $(minikube docker-env)
 
# Windows PowerShell
minikube docker-env | Invoke-Expression
```
 
### 2. Deploy to the cluster
 
```bash
kubectl apply -f k8s/
kubectl get pods -w
```
 
Wait until the pod shows `1/1 Running`. Startup takes roughly 20 seconds while the model deserializes — this is why the readiness probe uses `initialDelaySeconds: 10` and `timeoutSeconds: 5`.
 
### 3. Expose the service
 
```bash
kubectl port-forward svc/heart-disease-api 8000:80
```
 
The API is now available at `http://localhost:8000`.
 
> If the Service is exposed as NodePort, you can reach it directly at `http://localhost:<nodePort>` without port-forwarding.
 
### 4. Verify the service is live
 
```bash
curl http://localhost:8000/health
```
 
Expected response:
 
```json
{"status":"ok"}
```
 
### 5. Interactive API documentation
 
Open **http://localhost:8000/docs** in a browser for the Swagger UI. Predictions can be submitted directly from this interface.
 
### 6. Sample prediction request
 
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 58,
    "sex": 1,
    "cp": 3,
    "trestbps": 140,
    "chol": 289,
    "fbs": 0,
    "restecg": 1,
    "thalach": 124,
    "exang": 1,
    "oldpeak": 1.8,
    "slope": 2,
    "ca": 1,
    "thal": 3
  }'
```
 
Expected response:
 
```json
{
  "prediction": 1,
  "risk_label": "High Risk",
  "probability": 0.8241
}
```
 
**Note on the decision threshold:** this is a clinical screening model optimized for recall (F2 score). The classification threshold is **0.45**, not the default 0.50 — a probability of 0.47 will correctly return `prediction: 1`.
 
**Note on input features:** feature engineering (`hr_reserve_ratio`, `chol_age_ratio`, `bp_category`) is performed inside the saved scikit-learn pipeline. Only the 13 raw features shown above need to be supplied in the request body.
 
### 7. Monitoring
 
- Prometheus metrics endpoint: **http://localhost:8000/metrics**
- Full monitoring stack (Prometheus + Grafana):
```bash
docker compose up -d
```
 
- Grafana dashboard: **http://localhost:3000** (default credentials: `admin` / `admin`)
- Prometheus UI: **http://localhost:9090**
### 8. Tear down
 
```bash
kubectl delete -f k8s/
docker compose down
```
