"""SHAP explainability for IntelliML.

``explain_model`` explains a fitted pipeline on a capped sample of
rows: tree models get ``shap.TreeExplainer`` on the fitted estimator
over the preprocessed sample; other models get ``shap.Explainer``
over a predict function with a background sample. A SHAP summary
(beeswarm) plot is saved into ``out_dir``.

If SHAP is unavailable or the explainer fails for any reason, the
function falls back to sklearn ``permutation_importance`` (5 repeats)
on the pipeline and saves a feature-importance bar plot instead,
recording ``"method": "permutation"`` in the returned dict (versus
``"method": "shap"``). When no labels are supplied, permutation
importance cannot run, so the fallback uses the estimator's own
``feature_importances_`` / coefficients and records
``"method": "builtin"``.

Important: feature importance — SHAP or otherwise — ranks which
inputs the model leans on. It is **not** proof of causation: a
high-ranked feature may be a proxy, an artefact of correlation, or
an effect of the outcome rather than a cause of it. Never present
these rankings as causal claims.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import shap
except Exception:  # shap missing or broken: fall back gracefully
    shap = None

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    _TREE_CLASSES = (
        DecisionTreeClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        XGBClassifier,
    )
except Exception:  # xgboost unavailable: tree set without it
    _TREE_CLASSES = (
        DecisionTreeClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
    )

RANDOM_STATE = 42


def _sample_rows(X, sample_n: int, random_state: int):
    """Return up to ``sample_n`` rows of ``X`` (DataFrame or array)."""
    n = len(X)
    if n <= sample_n:
        return X
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return np.asarray(X)[idx]


def _sample_labels(y, sample_n: int, random_state: int):
    """Sample ``y`` with the same indices as :func:`_sample_rows`."""
    n = len(y)
    if n <= sample_n:
        return y
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    if hasattr(y, "iloc"):
        return y.iloc[idx]
    return np.asarray(y)[idx]


def _estimator_of(model):
    """Return the final estimator of a Pipeline, or ``model`` itself."""
    if isinstance(model, Pipeline) and model.steps:
        return model.steps[-1][1]
    return model


def _preprocessed(model, X_sample):
    """Apply the pipeline's preprocessing steps to ``X_sample``.

    Returns ``(array, feature_names_or_None)``. Raises when the model
    has no preprocessing steps or the transform fails.
    """
    if not isinstance(model, Pipeline) or len(model.steps) < 2:
        raise ValueError("Model has no preprocessing steps to apply.")
    preprocessor = model[:-1]
    X_proc = np.asarray(preprocessor.transform(X_sample))
    names = None
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        try:
            step = model.steps[0][1]
            names = list(step.get_feature_names_out())
        except Exception:
            names = None
    return X_proc, names


def _resolve_names(names, feature_names, n_features: int) -> List[str]:
    """Pick post-preprocessing names, falling back to the given ones."""
    if names is not None and len(names) == n_features:
        return [str(n) for n in names]
    if feature_names is not None and len(feature_names) == n_features:
        return [str(n) for n in feature_names]
    return [f"feature_{i}" for i in range(n_features)]


def _top_features(names: Sequence[str], values) -> List[Tuple[str, float]]:
    """Sort ``(feature, value)`` pairs by value descending."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)[::-1]
    return [(str(names[i]), float(values[i])) for i in order]


def _save_bar_plot(names, values, out_path: Path, title: str) -> Path:
    """Save a horizontal bar plot of the top 15 values."""
    pairs = _top_features(names, values)[:15]
    labels = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(labels))))
    ax.barh(labels, vals)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _shap_explain(model, X_sample, feature_names, out_dir: Path) -> Dict[str, Any]:
    """SHAP path: returns the result dict, or raises on any failure."""
    if shap is None:
        raise ImportError("shap is not available.")
    estimator = _estimator_of(model)
    X_proc, proc_names = _preprocessed(model, X_sample)
    names = _resolve_names(proc_names, feature_names, X_proc.shape[1])

    if isinstance(estimator, _TREE_CLASSES):
        explainer = shap.TreeExplainer(estimator)
        explanation = explainer(X_proc)
        values = np.asarray(explanation.values)
        base_values = explanation.base_values
    else:
        if not hasattr(estimator, "predict_proba"):
            raise ValueError(
                "Non-tree estimator has no predict_proba; SHAP "
                "Explainer needs class probabilities."
            )
        background = X_proc[: min(100, len(X_proc))]

        def predict_fn(arr):
            return np.asarray(estimator.predict_proba(arr))[:, 1]

        explainer = shap.Explainer(predict_fn, background)
        explanation = explainer(X_proc)
        values = np.asarray(explanation.values)
        base_values = explanation.base_values

    if values.ndim == 3:  # (n_samples, n_features, n_classes): class 1
        values = values[:, :, 1]
    if isinstance(values, list):  # older TreeExplainer return type
        values = np.asarray(values[1])
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape != X_proc.shape:
        raise ValueError(f"Unexpected SHAP values shape {values.shape}.")

    mean_abs = np.abs(values).mean(axis=0)
    top = _top_features(names, mean_abs)

    plot_path = out_dir / "shap_summary.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    display = shap.Explanation(
        values=values,
        base_values=base_values,
        data=X_proc,
        feature_names=names,
    )
    plt.figure()
    shap.plots.beeswarm(display, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    return {
        "method": "shap",
        "top_features": top,
        "plot_paths": [str(plot_path)],
        "feature_names": names,
    }


def _fallback_explain(
    model, X_sample, feature_names, out_dir: Path, y_sample=None
) -> Dict[str, Any]:
    """Fallback path: permutation importance, else builtin importances."""
    estimator = _estimator_of(model)
    names = list(feature_names) if feature_names is not None else None

    if y_sample is not None:
        result = permutation_importance(
            model,
            X_sample,
            y_sample,
            n_repeats=5,
            random_state=RANDOM_STATE,
            scoring="f1",
            n_jobs=-1,
        )
        values = np.asarray(result.importances_mean, dtype=float)
        if names is None or len(names) != len(values):
            names = [f"feature_{i}" for i in range(len(values))]
        method = "permutation"
        title = "Permutation Importance (mean |drop in F1|)"
    elif hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        try:
            _, proc_names = _preprocessed(model, X_sample)
        except Exception:
            proc_names = None
        names = _resolve_names(proc_names, names, len(values))
        method = "builtin"
        title = "Built-in Feature Importances"
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        values = np.abs(coef[0]) if coef.ndim == 2 else np.abs(coef)
        try:
            _, proc_names = _preprocessed(model, X_sample)
        except Exception:
            proc_names = None
        names = _resolve_names(proc_names, names, len(values))
        method = "builtin"
        title = "Absolute Coefficient Magnitudes"
    else:
        raise ValueError(
            "No fallback importance available: model has neither "
            "labels for permutation importance nor feature_importances_ "
            "or coefficients."
        )

    plot_path = out_dir / "feature_importance.png"
    _save_bar_plot(names, values, plot_path, title)
    return {
        "method": method,
        "top_features": _top_features(names, values),
        "plot_paths": [str(plot_path)],
        "feature_names": names,
    }


def explain_model(
    model,
    X,
    feature_names,
    out_dir,
    sample_n: int = 500,
    random_state: int = RANDOM_STATE,
    y=None,
) -> Dict[str, Any]:
    """Explain a fitted model with SHAP (or a fallback) on a sample.

    Args:
        model: Fitted estimator or Pipeline.
        X: Features to explain (DataFrame or array); capped at
            ``sample_n`` rows.
        feature_names: Feature names for ``X`` (raw names when ``X``
            is unprocessed; post-preprocessing names are derived
            from the pipeline when possible).
        out_dir: Directory the plot is saved into (created if needed).
        sample_n: Maximum rows explained.
        random_state: Seed for the row sample.
        y: Optional labels aligned with ``X``. Needed for the
            permutation-importance fallback; without them the fallback
            uses the estimator's builtin importances instead.

    Returns:
        Dict with ``method`` (``"shap"``, ``"permutation"`` or
        ``"builtin"``), ``top_features`` (list of
        ``(feature, mean |SHAP| / importance)`` sorted descending),
        ``plot_paths`` (list of saved PNG paths) and
        ``feature_names`` (the names actually used).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X_sample = _sample_rows(X, sample_n, random_state)
    y_sample = _sample_labels(y, sample_n, random_state) if y is not None else None
    try:
        return _shap_explain(model, X_sample, feature_names, out_dir)
    except Exception:
        return _fallback_explain(model, X_sample, feature_names, out_dir, y_sample)
