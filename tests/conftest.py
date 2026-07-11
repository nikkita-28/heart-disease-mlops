"""Shared pytest fixtures."""
import pandas as pd
import pytest


@pytest.fixture
def sample_patient() -> dict:
    """A single valid patient record."""
    return {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
    }


@pytest.fixture
def raw_like_df() -> pd.DataFrame:
    """A small raw-style dataframe (includes the 'num' target and a NaN)."""
    return pd.DataFrame({
        "age": [63, 37, 41, 56],
        "sex": [1, 1, 0, 1],
        "cp": [3, 2, 1, 1],
        "trestbps": [145, 130, 130, 120],
        "chol": [233, 250, 204, 236],
        "fbs": [1, 0, 0, 0],
        "restecg": [0, 1, 0, 1],
        "thalach": [150, 187, 172, 178],
        "exang": [0, 0, 0, 0],
        "oldpeak": [2.3, 3.5, 1.4, 0.8],
        "slope": [0, 0, 2, 2],
        "ca": [0, 0, 0, None],   # a missing value to exercise imputation
        "thal": [1, 2, 2, 2],
        "num": [1, 1, 0, 0],     # binary-ish target
    })
