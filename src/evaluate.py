"""Evaluation metrics and diagnostic plots.

Metric set is chosen for a clinical screening context:
  * recall / sensitivity - the headline number: what fraction of genuinely
    sick patients did we catch?
  * specificity          - what fraction of healthy patients did we correctly
    clear? (Reported because recall alone can be gamed by predicting "sick"
    for everyone.)
  * f2                   - recall-weighted F-beta; the model-selection metric.
  * precision, accuracy, roc_auc - reported for completeness / comparison.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for CI / servers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FBETA


def specificity_score(y_true, y_pred) -> float:
    """True-negative rate: TN / (TN + FP)."""
    tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = tn + fp
    return float(tn / denom) if denom else 0.0


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return the classification metrics used throughout the project."""
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity_score(y_true, y_pred),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=FBETA, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def plot_confusion_matrix(y_true, y_pred, out_path: Path, title: str) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No Disease", "Disease"],
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="PuBu", colorbar=False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_roc_curve(y_true, y_proba, out_path: Path, title: str) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})", linewidth=2, color="#2b6cb0")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False Positive Rate (1 - specificity)")
    ax.set_ylabel("True Positive Rate (recall)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_feature_importance(names, importances, out_path: Path, title: str,
                            top_n: int = 15) -> Path:
    """Horizontal bar chart of the top-N most important features."""
    order = np.argsort(importances)[::-1][:top_n]
    top_names = [names[i] for i in order][::-1]
    top_vals = [importances[i] for i in order][::-1]

    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(top_names))))
    ax.barh(top_names, top_vals, color="#2c7a7b")
    ax.set_xlabel("importance")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def pretty_print(name: str, metrics: dict) -> None:
    print(f"\n{name} metrics")
    print("-" * (len(name) + 8))
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
