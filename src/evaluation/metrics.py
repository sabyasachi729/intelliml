"""Evaluation metrics for IntelliML.

Headline metrics are chosen per module, never accuracy alone:

* fraud -> PR-AUC, recall and precision (and the false-positive
  rate); with 0.573% fraud, a model can score ~99% accuracy while
  catching no fraud at all. Threshold tuning matters here.
* churn -> recall of churners and ROC-AUC.
* loan -> recall of defaults, plus the cost of false approvals
  (missed defaults) versus false rejections (good loans refused).

``evaluate`` therefore reports accuracy alongside precision, recall,
F1, specificity, ROC-AUC, PR-AUC and the confusion matrix, and
``summarize_results`` keeps the same ordering so accuracy is never
presented as the headline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

#: Columns of the comparison table, in headline order (accuracy last
#: among the rates, never first).
SUMMARY_COLUMNS = [
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "roc_auc",
    "pr_auc",
]


def _predict_proba(model, X_test) -> Optional[np.ndarray]:
    """Return P(class 1) for ``X_test`` or ``None``.

    ``None`` when the estimator has no ``predict_proba`` (e.g. some
    linear SVM-style estimators) or when it fails.
    """
    predict_proba = getattr(model, "predict_proba", None)
    if predict_proba is None:
        return None
    try:
        proba = np.asarray(predict_proba(X_test))
    except Exception:
        return None
    if proba.ndim != 2 or proba.shape[1] < 2:
        return None
    return proba[:, 1]


def evaluate(model, X_test, y_test) -> Dict[str, Any]:
    """Evaluate a fitted model on held-out data.

    Args:
        model: Fitted estimator or Pipeline with ``predict`` (and
            optionally ``predict_proba``).
        X_test: Held-out features.
        y_test: Held-out true labels (0/1).

    Returns:
        Dict with ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``specificity`` (TN / (TN + FP)), ``roc_auc`` and ``pr_auc``
        (``None`` when the model has no ``predict_proba`` or the test
        set has a single class), ``confusion_matrix`` (2x2 list of
        ints, rows = true, columns = predicted), ``classification_report``
        (dict from sklearn), ``y_pred`` (list) and ``y_proba`` (list
        of P(class 1), or ``None`` when unavailable).
    """
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test))
    y_proba = _predict_proba(model, X_test)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if y_proba is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
        "y_pred": y_pred.tolist(),
        "y_proba": None if y_proba is None else y_proba.tolist(),
    }


def summarize_results(results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Build a tidy one-row-per-model comparison table.

    Args:
        results_dict: Dict mapping model name -> result dict as
            returned by :func:`evaluate` (extra keys are ignored).

    Returns:
        DataFrame with columns ``model, accuracy, precision, recall,
        f1, specificity, roc_auc, pr_auc``, sorted by F1 descending
        (the selection metric; accuracy never ranks the models).
        Missing values (e.g. ``roc_auc`` for a model without
        ``predict_proba``) appear as ``NaN``.
    """
    rows: List[Dict[str, Any]] = []
    for name, result in results_dict.items():
        rows.append(
            {
                "model": name,
                "accuracy": result.get("accuracy"),
                "precision": result.get("precision"),
                "recall": result.get("recall"),
                "f1": result.get("f1"),
                "specificity": result.get("specificity"),
                "roc_auc": result.get("roc_auc"),
                "pr_auc": result.get("pr_auc"),
            }
        )
    frame = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(
            by="f1", ascending=False, na_position="last"
        ).reset_index(drop=True)
    return frame
