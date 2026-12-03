"""Evaluation plots for IntelliML.

Every function saves a PNG to the given path (creating parent
directories as needed), closes its figure, and returns the path.
All plots use the non-interactive Agg backend so they render the
same way in scripts, notebooks and headless runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PathLike = Union[str, Path]


def _save(fig: plt.Figure, out_path: PathLike) -> Path:
    """Save ``fig`` as a PNG, close it, and return the path."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(
    cm, labels: Sequence[str], out_path: PathLike
) -> Path:
    """Plot a labelled 2x2 confusion matrix (rows = true, cols = predicted)."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_roc_curve(y_test, y_proba, out_path: PathLike) -> Path:
    """Plot the ROC curve with its AUC (chance line shown for reference)."""
    y_true = np.asarray(y_test)
    y_score = np.asarray(y_proba)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    score = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {score:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_pr_curve(y_test, y_proba, out_path: PathLike) -> Path:
    """Plot the precision-recall curve with average precision.

    The PR curve (not ROC) is the informative curve for fraud, where
    positives are 0.573% of rows: ROC can look excellent while
    precision at useful recall is poor.
    """
    y_true = np.asarray(y_test)
    y_score = np.asarray(y_proba)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, label=f"PR curve (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_feature_importance(
    importances,
    feature_names: Sequence[str],
    out_path: PathLike,
    top_n: int = 15,
) -> Path:
    """Plot a horizontal bar chart of the ``top_n`` importances."""
    importances = np.asarray(importances, dtype=float)
    names = list(feature_names)
    order = np.argsort(importances)[::-1][:top_n]
    top_values = importances[order][::-1]
    top_names = [names[i] for i in order][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(top_names))))
    ax.barh(top_names, top_values)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(top_names)} Feature Importances")
    fig.tight_layout()
    return _save(fig, out_path)


def plot_model_comparison(
    results_df, metric: str, out_path: PathLike
) -> Path:
    """Plot one metric per model as a bar chart (NaN models skipped)."""
    frame = results_df.dropna(subset=[metric]).sort_values(
        by=metric, ascending=True
    )
    fig, ax = plt.subplots(figsize=(8, max(4, 0.45 * len(frame))))
    ax.barh(frame["model"].astype(str), frame[metric].astype(float))
    ax.set_xlabel(metric)
    ax.set_title(f"Model Comparison — {metric}")
    ax.set_xlim(0, 1)
    for i, value in enumerate(frame[metric].astype(float)):
        ax.text(value + 0.01, i, f"{value:.3f}", va="center")
    fig.tight_layout()
    return _save(fig, out_path)
