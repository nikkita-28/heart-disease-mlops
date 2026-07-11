"""Train, tune, track (MLflow), and persist the heart-disease screening model.

Methodology
-----------
Three candidate models are compared, each wrapped in the same pipeline
(feature engineering -> preprocessing -> classifier):

    * Logistic Regression - interpretable linear baseline; L1/L2 both searched
      so the grid can also perform implicit feature selection.
    * Random Forest       - captures non-linear interactions between clinical
      variables without manual interaction terms.
    * Gradient Boosting   - usually the strongest performer on small tabular
      datasets; included to test whether the extra complexity is justified.

Selection criterion: F2-score, NOT accuracy. This is a screening task, so a
false negative (telling a sick patient they are healthy) is materially worse
than a false positive (an unnecessary follow-up test). F-beta with beta=2
weights recall twice as heavily as precision, encoding that asymmetry directly
into both the hyperparameter search and the final model choice.

We also apply a tuned decision threshold (config.DECISION_THRESHOLD = 0.45)
rather than the default 0.5, for the same reason.

Run:
    python -m src.train
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    DECISION_THRESHOLD,
    FBETA,
    GB_PARAM_GRID,
    LOGREG_PARAM_GRID,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    RF_PARAM_GRID,
    TEST_SIZE,
)
from src.data_preprocessing import build_preprocessor, clean_data, load_raw, split_X_y
from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
    pretty_print,
)

# Recall-weighted scorer used for BOTH the grid search and model selection.
F2_SCORER = make_scorer(fbeta_score, beta=FBETA, zero_division=0)


def _make_pipeline(classifier) -> Pipeline:
    """Wrap feature engineering + preprocessing + a classifier into one pipeline."""
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def _candidate_models():
    """Yield (name, pipeline, param_grid) for each candidate model."""
    yield (
        "logistic_regression",
        _make_pipeline(LogisticRegression(random_state=RANDOM_STATE)),
        LOGREG_PARAM_GRID,
    )
    yield (
        "random_forest",
        _make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
        RF_PARAM_GRID,
    )
    yield (
        "gradient_boosting",
        _make_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
        GB_PARAM_GRID,
    )


def _feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Recover output feature names from the fitted preprocessing pipeline."""
    try:
        ct = fitted_pipeline.named_steps["preprocessor"].named_steps["transform"]
        return [str(n) for n in ct.get_feature_names_out()]
    except Exception:  # noqa: BLE001
        return []


def train_and_log(X_train, X_test, y_train, y_test, name, pipeline, grid, artifact_dir):
    """Tune + evaluate one model, logging params, metrics and plots to MLflow."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline, grid, cv=cv, scoring=F2_SCORER, n_jobs=-1, refit=True,
    )

    with mlflow.start_run(run_name=name):
        search.fit(X_train, y_train)
        best = search.best_estimator_

        # Apply the tuned decision threshold rather than argmax at 0.5
        y_proba = best.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)
        metrics = compute_metrics(y_test, y_pred, y_proba)

        # ---- MLflow: params ----
        mlflow.log_param("model_type", name)
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_param("decision_threshold", DECISION_THRESHOLD)
        mlflow.log_param("selection_metric", f"f{int(FBETA)}")
        for k, v in search.best_params_.items():
            mlflow.log_param(k, v)

        # ---- MLflow: metrics ----
        mlflow.log_metric("cv_f2", float(search.best_score_))
        for k, v in metrics.items():
            mlflow.log_metric(f"test_{k}", v)

        # ---- MLflow: plots ----
        cm_path = plot_confusion_matrix(
            y_test, y_pred, artifact_dir / f"{name}_confusion_matrix.png",
            title=f"{name} - Confusion Matrix (thr={DECISION_THRESHOLD})",
        )
        roc_path = plot_roc_curve(
            y_test, y_proba, artifact_dir / f"{name}_roc_curve.png",
            title=f"{name} - ROC Curve",
        )
        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        mlflow.log_artifact(str(roc_path), artifact_path="plots")

        # Feature importance / coefficients, where the model exposes them
        clf = best.named_steps["classifier"]
        names = _feature_names(best)
        importances = None
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_.ravel())

        if importances is not None and len(names) == len(importances):
            fi_path = plot_feature_importance(
                names, importances, artifact_dir / f"{name}_feature_importance.png",
                title=f"{name} - Top Feature Importances",
            )
            mlflow.log_artifact(str(fi_path), artifact_path="plots")

        # ---- MLflow: model ----
        mlflow.sklearn.log_model(
            best,
            artifact_path="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        pretty_print(name, metrics)
        print(f"  best params : {search.best_params_}")
        print(f"  cv f2       : {search.best_score_:.4f}")

        return best, metrics


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    df = clean_data(load_raw())
    X, y = split_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Selecting on F{int(FBETA)} (recall-weighted); "
          f"decision threshold = {DECISION_THRESHOLD}\n")

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir = Path(tmp)
        for name, pipeline, grid in _candidate_models():
            best, metrics = train_and_log(
                X_train, X_test, y_train, y_test, name, pipeline, grid, artifact_dir,
            )
            results[name] = (best, metrics)

    # Leaderboard
    board = pd.DataFrame({n: m for n, (_, m) in results.items()}).T
    print("\n=== Model comparison (test set) ===")
    print(board.round(4).to_string())

    # Select on F2 (recall-weighted), the metric that matches the clinical cost
    best_name = max(results, key=lambda n: results[n][1]["f2"])
    best_model, best_metrics = results[best_name]
    print(f"\n>>> Selected model: {best_name}"
          f"  (test F2 = {best_metrics['f2']:.4f},"
          f" recall = {best_metrics['recall']:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(best_model.named_steps["preprocessor"], PREPROCESSOR_PATH)
    print(f"Saved model        -> {MODEL_PATH}")
    print(f"Saved preprocessor -> {PREPROCESSOR_PATH}")


if __name__ == "__main__":
    main()
