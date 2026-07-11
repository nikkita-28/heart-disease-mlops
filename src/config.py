"""Central configuration: paths, feature definitions, and model hyperparameter grids.

Design decisions recorded here (see report for rationale):
  * Seed fixed at 2024 for reproducibility across local/Docker/CI.
  * 10-fold stratified CV instead of 5 - the dataset is small (~300 rows), so
    more folds gives a less noisy estimate at negligible compute cost.
  * Model selection is RECALL-oriented rather than accuracy-oriented: this is a
    clinical screening problem, where a false negative (missing a sick patient)
    is far costlier than a false positive.
  * Three candidate models compared: Logistic Regression (interpretable
    baseline), Random Forest (non-linear, handles interactions), and Gradient
    Boosting (typically strongest on small tabular data).
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = RAW_DATA_DIR / "heart_disease.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "heart_disease_clean.csv"

MODEL_PATH = MODELS_DIR / "model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
# UCI "num" is 0 (healthy) or 1-4 (disease severity). Binarised to presence/absence.
RAW_TARGET_COLUMN = "num"
TARGET_COLUMN = "target"

# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
# Base numeric columns from the source dataset.
BASE_NUMERIC_FEATURES = [
    "age",       # age in years
    "trestbps",  # resting blood pressure
    "chol",      # serum cholesterol
    "thalach",   # max heart rate achieved
    "oldpeak",   # ST depression induced by exercise
]

# Engineered features (created in feature_engineering.py).
# Rationale:
#   - hr_reserve_ratio : how close the patient got to their age-predicted max
#                        heart rate (220 - age). A low ratio is a known marker
#                        of impaired cardiac response.
#   - chol_age_ratio   : cholesterol normalised by age, since baseline
#                        cholesterol drifts upward with age.
#   - bp_category      : resting BP bucketed into clinical hypertension stages,
#                        which is how clinicians actually read the number.
ENGINEERED_NUMERIC_FEATURES = [
    "hr_reserve_ratio",
    "chol_age_ratio",
]
ENGINEERED_CATEGORICAL_FEATURES = [
    "bp_category",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

BASE_CATEGORICAL_FEATURES = [
    "sex",       # 1 = male, 0 = female
    "cp",        # chest pain type (0-3)
    "fbs",       # fasting blood sugar > 120 mg/dl
    "restecg",   # resting ECG results
    "exang",     # exercise-induced angina
    "slope",     # slope of peak exercise ST segment
    "ca",        # number of major vessels (0-3)
    "thal",      # thalassemia
]

CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES

# Columns the API expects as raw input (engineered ones are derived internally).
RAW_INPUT_FEATURES = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------
RANDOM_STATE = 2024
TEST_SIZE = 0.25          # larger hold-out for a more stable test estimate
CV_FOLDS = 10

# Model selection metric. Recall-oriented F-beta (beta=2) weights recall 2x
# precision, matching the clinical cost asymmetry described above.
FBETA = 2.0
SELECTION_METRIC = "f2"

MLFLOW_EXPERIMENT_NAME = "heart-disease-screening"
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

# Decision threshold. Lowered from the default 0.5 because, for screening, we
# accept more false alarms in exchange for catching more true cases.
DECISION_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# Hyperparameter search spaces
# ---------------------------------------------------------------------------
LOGREG_PARAM_GRID = {
    "classifier__C": [0.05, 0.5, 2.0, 5.0],
    "classifier__penalty": ["l1", "l2"],
    "classifier__solver": ["liblinear"],   # supports both l1 and l2
    "classifier__class_weight": [None, "balanced"],
    "classifier__max_iter": [2000],
}

RF_PARAM_GRID = {
    "classifier__n_estimators": [150, 300],
    "classifier__max_depth": [5, 7, 10],
    "classifier__min_samples_leaf": [2, 4],
    "classifier__max_features": ["sqrt", 0.5],
    "classifier__class_weight": [None, "balanced"],
}

GB_PARAM_GRID = {
    "classifier__n_estimators": [100, 250],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__max_depth": [2, 3],
    "classifier__subsample": [0.8, 1.0],
}
