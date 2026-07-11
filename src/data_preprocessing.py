"""Data cleaning and the reusable preprocessing pipeline.

Preprocessing choices (and why):

  * KNN imputation (k=5) for numeric columns instead of a median fill.
    The clinical variables are correlated (e.g. age <-> thalach), so borrowing
    from the 5 nearest patients preserves those relationships, whereas a global
    median flattens them. The dataset is small enough that KNN is cheap.

  * RobustScaler instead of StandardScaler. `chol` and `oldpeak` both carry
    clear outliers (cholesterol readings above 400, ST depression above 4);
    RobustScaler centres on the median and scales by the IQR, so those tails
    don't dominate the scaling of every other patient.

  * One-hot encoding with `drop='first'` for the categorical block, to avoid
    the dummy-variable trap for the linear model.

  * Feature engineering runs FIRST, inside the same pipeline, so the derived
    columns are built identically at train and inference time.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    RAW_INPUT_FEATURES,
    RAW_TARGET_COLUMN,
    TARGET_COLUMN,
)
from src.feature_engineering import FeatureEngineer

KNN_NEIGHBOURS = 5


def load_raw(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, treating '?' as missing."""
    return pd.read_csv(path, na_values="?")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe into a model-ready (but un-transformed) frame.

    - Binarise the target: 0 -> 0 (no disease), >0 -> 1 (disease present).
    - Coerce feature columns to numeric ('?' and stray strings become NaN,
      which the pipeline imputes later).
    - Drop exact duplicate patient rows (the Cleveland copy contains one).
    - Drop rows with a missing TARGET, which cannot be used for training.
    """
    df = df.copy()

    # Normalise target column name across data sources
    if RAW_TARGET_COLUMN not in df.columns and "target" in df.columns:
        df = df.rename(columns={"target": RAW_TARGET_COLUMN})

    # Binarise target
    df[TARGET_COLUMN] = (
        pd.to_numeric(df[RAW_TARGET_COLUMN], errors="coerce") > 0
    ).astype("Int64")
    df = df.drop(columns=[RAW_TARGET_COLUMN])

    # Coerce raw features to numeric
    for col in RAW_INPUT_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicate patient records
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"[clean_data] dropped {dropped} duplicate row(s)")

    # Rows without a label are unusable
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    return df


def split_X_y(df: pd.DataFrame):
    """Split a cleaned frame into raw feature matrix X and target vector y.

    X contains only the RAW input columns; engineered features are added later
    by the pipeline's FeatureEngineer step.
    """
    feature_cols = [c for c in RAW_INPUT_FEATURES if c in df.columns]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return the unfitted preprocessing pipeline.

    Step 1: FeatureEngineer   -> appends hr_reserve_ratio, chol_age_ratio, bp_category
    Step 2: ColumnTransformer -> numeric  : KNN impute -> robust scale
                                 categorical: mode impute -> one-hot (drop first)
    """
    numeric_pipe = Pipeline(steps=[
        ("imputer", KNNImputer(n_neighbors=KNN_NEIGHBOURS)),
        ("scaler", RobustScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[
        ("engineer", FeatureEngineer()),
        ("transform", column_transformer),
    ])


if __name__ == "__main__":
    from src.config import PROCESSED_DATA_DIR, PROCESSED_DATA_PATH

    raw = load_raw()
    cleaned = clean_data(raw)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned data saved: {PROCESSED_DATA_PATH}  shape={cleaned.shape}")
    print(cleaned[TARGET_COLUMN].value_counts().sort_index())
