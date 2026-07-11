# Heart Disease Screening — End-to-End MLOps Pipeline

An end-to-end MLOps project that trains a heart-disease **screening** classifier on
the UCI Heart Disease dataset and serves it as a containerized, monitored REST API.
It covers the full stack: data acquisition, EDA, feature engineering, model
development with experiment tracking, packaging, automated testing, CI/CD,
containerization, Kubernetes deployment, and monitoring.

> Replace `<your-username>` and image names below with your own before submitting.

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
                +-------------------+
   raw data --> | data_preprocessing| --> ColumnTransformer pipeline
                +-------------------+
                          |
                          v
                +-------------------+      MLflow (params, metrics,
                |     train.py      | ---> ROC, confusion matrix,
                | LogReg + RF + CV  |      model artifacts)
                +-------------------+
                          | best model.pkl + preprocessor.pkl
                          v
                +-------------------+
                |  FastAPI (api/)   |  /predict  /health  /metrics
                +-------------------+
                          | Docker image
                          v
                +-------------------+      +------------+   +---------+
                |  Kubernetes pods  | ---> | Prometheus | ->| Grafana |
                | (Deployment+Svc)  |      +------------+   +---------+
                +-------------------+
```

CI/CD (GitHub Actions): **lint → test → train → docker build & smoke-test**.

---

## Project structure

```
heart-disease-mlops/
├── data/download_data.py        # fetch UCI dataset (ucimlrepo + mirror fallback)
├── notebooks/01_eda.ipynb       # exploratory data analysis
├── src/
│   ├── config.py                # paths, features, hyperparameter grids
│   ├── data_preprocessing.py    # cleaning + reusable preprocessing pipeline
│   ├── feature_engineering.py   # domain-driven engineered features (sklearn transformer)
│   ├── train.py                 # tuning, CV, MLflow logging, model saving
│   ├── evaluate.py              # metrics + ROC / confusion-matrix plots
│   └── predict.py               # inference helper
├── api/                         # FastAPI service (/predict, /health, /metrics)
├── tests/                       # pytest suite (preprocessing, model, API)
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
git clone https://github.com/<your-username>/heart-disease-mlops.git
cd heart-disease-mlops

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 1. Get the data

```bash
python data/download_data.py
```

Downloads the UCI Heart Disease dataset to `data/raw/heart_disease.csv`.
Tries the `ucimlrepo` API first, falling back to a public GitHub mirror.

## 2. Explore (optional)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

## 3. Train + track experiments

```bash
python -m src.train
```

This trains Logistic Regression and Random Forest with `GridSearchCV`
(5-fold stratified CV), logs everything to MLflow, and saves the best model
to `models/model.pkl` plus the fitted preprocessor to `models/preprocessor.pkl`.

View experiment tracking:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

## 4. Run tests

```bash
pytest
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
  "probability": 0.4949,
  "confidence": 0.4949,
  "risk_band": "Moderate",
  "threshold": 0.45
}
```

Other endpoints: `GET /model-info` (which model is serving), `POST /predict/batch`
(score up to 100 patients at once), `GET /metrics` (Prometheus).

### With Docker

```bash
# Make sure a trained model exists first (python -m src.train)
docker build -t heart-disease-api:latest .
docker run -p 8000:8000 heart-disease-api:latest
```

---

## Monitoring stack (API + Prometheus + Grafana)

```bash
docker compose up --build
```

| Service    | URL                      | Notes                 |
|------------|--------------------------|-----------------------|
| API        | http://localhost:8000/docs | Swagger UI          |
| Prometheus | http://localhost:9090    | metrics & targets     |
| Grafana    | http://localhost:3000    | admin / admin         |

The Grafana dashboard "Heart Disease API Monitoring" is auto-provisioned with
request-rate, latency (p95), and prediction-outcome panels.

---

## Kubernetes deployment

### Minikube (local)

```bash
minikube start
eval $(minikube docker-env)          # build image into minikube's docker
docker build -t heart-disease-api:latest .

kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

kubectl get pods
minikube service heart-disease-api   # opens the service URL
```

### Helm

```bash
helm install heart k8s/helm
kubectl get pods,svc
```

### Cloud (GKE / EKS / AKS)

Push the image to a registry, update `image` in `k8s/deployment.yaml`
(or `k8s/helm/values.yaml`), then `kubectl apply -f k8s/`. The `Service` is a
`LoadBalancer`, which provisions an external IP on managed clusters.

---

## CI/CD

`.github/workflows/ci-cd.yml` runs on every push / PR to `main`:

1. **lint** — flake8 (hard-fails on syntax errors / undefined names)
2. **test** — install deps, download data, train, run pytest; uploads the
   trained model and MLflow DB as artifacts
3. **docker-build** — builds the image and smoke-tests `/health` in a container

The pipeline fails on any test or build error.

---

## Tech stack

Python · scikit-learn · MLflow · FastAPI · Docker · Kubernetes · Helm ·
Prometheus · Grafana · GitHub Actions · pytest

---

## Notes on reproducibility

- All randomness is seeded (`RANDOM_STATE` in `src/config.py`).
- The fitted preprocessing pipeline is saved and reused at inference so
  training and serving apply identical transforms.
- Dependencies are pinned in `requirements.txt`.
```
