"""Unit tests for the domain-driven engineered features."""
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import FeatureEngineer, add_engineered_features


def test_hr_reserve_ratio_formula():
    """hr_reserve_ratio must equal thalach / (220 - age)."""
    df = pd.DataFrame({"age": [50], "thalach": [150], "chol": [200], "trestbps": [120]})
    out = add_engineered_features(df)
    assert out["hr_reserve_ratio"].iloc[0] == pytest.approx(150 / 170)


def test_chol_age_ratio_formula():
    df = pd.DataFrame({"age": [50], "thalach": [150], "chol": [200], "trestbps": [120]})
    out = add_engineered_features(df)
    assert out["chol_age_ratio"].iloc[0] == pytest.approx(4.0)


@pytest.mark.parametrize("bp,expected_stage", [
    (110, 0),   # normal
    (125, 1),   # elevated
    (135, 2),   # stage 1 hypertension
    (160, 3),   # stage 2 hypertension
])
def test_bp_category_bins(bp, expected_stage):
    """Resting BP should map onto the correct clinical hypertension stage."""
    df = pd.DataFrame({"age": [50], "thalach": [150], "chol": [200], "trestbps": [bp]})
    out = add_engineered_features(df)
    assert out["bp_category"].iloc[0] == expected_stage


def test_engineer_adds_all_three_columns():
    df = pd.DataFrame({"age": [50, 60], "thalach": [150, 140],
                       "chol": [200, 240], "trestbps": [120, 145]})
    out = FeatureEngineer().fit_transform(df)
    for col in ["hr_reserve_ratio", "chol_age_ratio", "bp_category"]:
        assert col in out.columns


def test_engineer_does_not_mutate_input():
    """The transformer must not modify the caller's dataframe in place."""
    df = pd.DataFrame({"age": [50], "thalach": [150], "chol": [200], "trestbps": [120]})
    original_cols = list(df.columns)
    FeatureEngineer().fit_transform(df)
    assert list(df.columns) == original_cols


def test_engineer_rejects_non_dataframe():
    with pytest.raises(TypeError):
        FeatureEngineer().transform(np.array([[1, 2, 3]]))
