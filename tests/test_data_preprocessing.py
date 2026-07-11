"""Unit tests for data cleaning and the preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import NUMERIC_FEATURES, TARGET_COLUMN
from src.data_preprocessing import build_preprocessor, clean_data, split_X_y


def test_clean_data_binarizes_target(raw_like_df):
    cleaned = clean_data(raw_like_df)
    assert TARGET_COLUMN in cleaned.columns
    assert set(cleaned[TARGET_COLUMN].unique()).issubset({0, 1})


def test_clean_data_binarizes_multiclass_severity(raw_like_df):
    """UCI severity grades 2/3/4 must all collapse to 1 (disease present)."""
    df = raw_like_df.copy()
    df["num"] = [0, 2, 3, 4]
    cleaned = clean_data(df)
    assert cleaned[TARGET_COLUMN].tolist() == [0, 1, 1, 1]


def test_clean_data_removes_duplicate_rows(raw_like_df):
    """Duplicate patient records should be dropped."""
    df = pd.concat([raw_like_df, raw_like_df.iloc[[0]]], ignore_index=True)
    cleaned = clean_data(df)
    assert len(cleaned) == len(raw_like_df)


def test_clean_data_drops_raw_target_column(raw_like_df):
    cleaned = clean_data(raw_like_df)
    assert "num" not in cleaned.columns


def test_split_X_y_returns_only_raw_features(raw_like_df):
    """X must contain raw inputs only - engineered cols are added by the pipeline."""
    cleaned = clean_data(raw_like_df)
    X, y = split_X_y(cleaned)
    assert len(X) == len(y)
    assert TARGET_COLUMN not in X.columns
    assert "hr_reserve_ratio" not in X.columns


def test_build_preprocessor_is_a_pipeline():
    """The preprocessor bundles feature engineering + column transforms."""
    pre = build_preprocessor()
    assert isinstance(pre, Pipeline)
    assert "engineer" in pre.named_steps
    assert "transform" in pre.named_steps


def test_preprocessor_imputes_all_missing_values(raw_like_df):
    """KNN + mode imputation must leave no NaNs behind."""
    cleaned = clean_data(raw_like_df)
    X, y = split_X_y(cleaned)
    pre = build_preprocessor()
    transformed = pre.fit_transform(X, y)
    arr = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert not np.isnan(arr).any()
    assert arr.shape[0] == len(X)


def test_preprocessor_creates_engineered_columns(raw_like_df):
    """After the engineer step, the derived features must exist."""
    cleaned = clean_data(raw_like_df)
    X, _ = split_X_y(cleaned)
    engineered = build_preprocessor().named_steps["engineer"].fit_transform(X)
    for col in NUMERIC_FEATURES:
        assert col in engineered.columns
