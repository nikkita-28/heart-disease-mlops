"""Domain-driven feature engineering.

Implemented as a scikit-learn transformer so it slots into the same Pipeline
that is fitted during training and re-used at inference — no train/serve skew.

Three features are derived from the raw clinical columns:

1. hr_reserve_ratio = thalach / (220 - age)
   The classic age-predicted maximum heart rate is 220 - age. Expressing the
   achieved max heart rate as a fraction of that predicted ceiling captures
   *chronotropic competence* — a patient who only reaches 60% of their
   predicted max is showing an impaired cardiac response, which raw `thalach`
   alone hides (a thalach of 150 means very different things at 40 vs 70).

2. chol_age_ratio = chol / age
   Serum cholesterol naturally drifts upward with age, so an absolute value is
   ambiguous. Normalising by age flags patients whose cholesterol is high
   *for their age band*.

3. bp_category = clinical hypertension stage from trestbps
   Clinicians don't read blood pressure as a continuous number; they bucket it.
   Bins follow standard stages:
       0: normal        (< 120)
       1: elevated      (120-129)
       2: stage 1 HTN   (130-139)
       3: stage 2 HTN   (>= 140)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Blood-pressure stage cut-points (mm Hg)
BP_BINS = [-np.inf, 120, 130, 140, np.inf]
BP_LABELS = [0, 1, 2, 3]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the three engineered columns appended."""
    out = df.copy()

    # 1. Heart-rate reserve ratio (guard against divide-by-zero / absurd ages)
    predicted_max_hr = (220.0 - out["age"]).replace(0, np.nan)
    out["hr_reserve_ratio"] = out["thalach"] / predicted_max_hr

    # 2. Cholesterol-to-age ratio
    out["chol_age_ratio"] = out["chol"] / out["age"].replace(0, np.nan)

    # 3. Blood-pressure clinical stage
    out["bp_category"] = pd.cut(
        out["trestbps"], bins=BP_BINS, labels=BP_LABELS, right=False,
    ).astype(float)

    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer that appends the engineered features.

    Stateless (nothing learned in `fit`), but implemented as a transformer so
    it can live inside the saved Pipeline and run identically at inference.
    """

    def fit(self, X, y=None):  # noqa: D102, ARG002
        return self

    def transform(self, X):  # noqa: D102
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame")
        return add_engineered_features(X)

    def get_feature_names_out(self, input_features=None):  # noqa: D102
        base = list(input_features) if input_features is not None else []
        return np.array(base + ["hr_reserve_ratio", "chol_age_ratio", "bp_category"])
