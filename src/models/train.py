"""Model registry and training for IntelliML.

Model registry
--------------
``ESTIMATORS`` maps each model name to its estimator class and default
parameters. ``build_estimators`` resolves that registry for one module
(``churn`` | ``fraud`` | ``loan``), taking the model list from
``CONFIG`` and applying fraud-specific imbalance handling: estimators
that support ``class_weight`` get ``class_weight="balanced"``, and the
XGBoost ``scale_pos_weight`` sentinel ``"auto"`` is resolved to
``n_neg / n_pos`` from the training labels.

Metric focus
------------
Models are compared on F1 (cross-validated) and, in the evaluation
layer, on recall / PR-AUC rather than accuracy alone. That matters
most for fraud (0.573% positives: accuracy is meaningless there) and
for loan defaults, where a missed default (false negative) is far
costlier than a false alarm. Accuracy is reported but never used as
the headline or selection metric.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Estimators that accept ``class_weight``. GradientBoostingClassifier
# and KNeighborsClassifier / GaussianNB do not, so they are absent here
# (GradientBoosting in particular has no class_weight parameter).
_CLASS_WEIGHT_MODELS = frozenset(
    {"logistic", "tree", "random_forest", "extra_trees", "hist_gb"}
)

#: Model name -> (estimator class, default parameters).
#:
#: ``scale_pos_weight="auto"`` on XGBoost is a sentinel resolved by
#: :func:`build_estimators` to ``n_neg / n_pos`` from ``y_train``;
#: when no labels are supplied the key is dropped (left unset).
ESTIMATORS: Dict[str, Tuple[type, Dict[str, Any]]] = {
    "logistic": (
        LogisticRegression,
        {"max_iter": 1000, "random_state": RANDOM_STATE},
    ),
    "tree": (
        DecisionTreeClassifier,
        {"random_state": RANDOM_STATE},
    ),
    "random_forest": (
        RandomForestClassifier,
        {
            "n_estimators": 200,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    ),
    "extra_trees": (
        ExtraTreesClassifier,
        {
            "n_estimators": 200,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    ),
    "grad_boost": (
        GradientBoostingClassifier,
        {"random_state": RANDOM_STATE},
    ),
    "hist_gb": (
        HistGradientBoostingClassifier,
        {"random_state": RANDOM_STATE},
    ),
    "xgboost": (
        XGBClassifier,
        {
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "scale_pos_weight": "auto",
        },
    ),
    "knn": (KNeighborsClassifier, {}),
    "nb": (GaussianNB, {}),
}

#: Fallback model lists per module, used only if ``CONFIG`` cannot be
#: imported. They mirror ``CONFIG[module]["models"]``.
_MODULE_MODELS: Dict[str, List[str]] = {
    "churn": [
        "logistic",
        "tree",
        "random_forest",
        "extra_trees",
        "grad_boost",
        "hist_gb",
        "xgboost",
        "knn",
        "nb",
    ],
    "fraud": ["logistic", "random_forest", "extra_trees", "hist_gb", "xgboost"],
    "loan": [
        "logistic",
        "tree",
        "random_forest",
        "extra_trees",
        "grad_boost",
        "hist_gb",
        "xgboost",
        "knn",
        "nb",
    ],
}


def _model_names(module: str) -> List[str]:
    """Return the configured model names for ``module``.

    Reads ``CONFIG[module]["models"]``; falls back to the local
    ``_MODULE_MODELS`` table if the config cannot be imported.
    """
    try:
        from src.config import get_config

        return list(get_config(module)["models"])
    except Exception:
        if module not in _MODULE_MODELS:
            raise ValueError(
                f"Unknown module {module!r}; expected one of "
                f"{sorted(_MODULE_MODELS)}."
            )
        return list(_MODULE_MODELS[module])


def _scale_pos_weight(y_train) -> Optional[float]:
    """Return ``n_neg / n_pos`` for binary 0/1 labels, else ``None``."""
    y = np.asarray(y_train)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    return n_neg / n_pos


def build_estimators(
    module: str, y_train=None
) -> Dict[str, Any]:
    """Build unfitted estimators for ``module``.

    Args:
        module: One of ``"churn"``, ``"fraud"`` or ``"loan"``. The
            model list comes from ``CONFIG[module]["models"]``.
        y_train: Training labels (optional). Used to resolve the
            XGBoost ``scale_pos_weight="auto"`` sentinel to
            ``n_neg / n_pos``. If omitted, the sentinel key is left
            unset so XGBoost uses its default.

    Returns:
        Dict mapping model name -> unfitted estimator instance.

    Fraud handling: estimators that support ``class_weight`` receive
    ``class_weight="balanced"``; XGBoost receives
    ``scale_pos_weight=n_neg / n_pos`` (about 174 for the fraud data,
    where only 0.573% of rows are fraud).
    """
    estimators: Dict[str, Any] = {}
    for name in _model_names(module):
        if name not in ESTIMATORS:
            raise ValueError(f"Unknown model {name!r} in ESTIMATORS.")
        cls, defaults = ESTIMATORS[name]
        params = dict(defaults)
        if module == "fraud" and name in _CLASS_WEIGHT_MODELS:
            params["class_weight"] = "balanced"
        if params.get("scale_pos_weight") == "auto":
            ratio = _scale_pos_weight(y_train) if y_train is not None else None
            if ratio is None:
                params.pop("scale_pos_weight")
            else:
                params["scale_pos_weight"] = ratio
        estimators[name] = cls(**params)
    return estimators


def _wrap(preprocessor, estimator) -> Pipeline:
    """Wrap ``preprocessor`` + ``estimator`` in a sklearn Pipeline.

    Uses ``src.preprocessing.build.make_pipeline`` when available so
    the step names stay consistent (``"preprocessor"`` / ``"model"``);
    falls back to building the same Pipeline directly.
    """
    try:
        from src.preprocessing.build import make_pipeline

        return make_pipeline(clone(preprocessor), estimator)
    except Exception:
        return Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )


def train_models(
    X_train,
    y_train,
    model_specs: Dict[str, Any],
    preprocessor=None,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, Any]]:
    """Cross-validate and fit each model on the full training set.

    Args:
        X_train: Training features (DataFrame or array).
        y_train: Training labels (0/1).
        model_specs: Dict mapping model name -> unfitted estimator.
            A value may already be a Pipeline (e.g. an imblearn
            Pipeline with SMOTE inside); such a spec is used as-is,
            so resampling happens only inside the training folds and
            never before the split.
        preprocessor: Optional fitted-template ``ColumnTransformer``.
            When given (and the spec is not already a Pipeline), the
            estimator is wrapped with
            ``make_pipeline(preprocessor, estimator)``.
        cv: Number of stratified folds for cross-validation.
        random_state: Seed for the shuffled stratified folds.

    Returns:
        Dict mapping model name -> ``{"pipeline": fitted pipeline,
        "cv_f1_mean": float, "cv_f1_std": float}``. F1 (not accuracy)
        is the cross-validation score: with imbalanced targets such
        as fraud, accuracy is dominated by the majority class and
        says nothing about catching the rare class.
    """
    splitter = StratifiedKFold(
        n_splits=cv, shuffle=True, random_state=random_state
    )
    results: Dict[str, Dict[str, Any]] = {}
    for name, spec in model_specs.items():
        if isinstance(spec, Pipeline):
            pipeline = spec
        elif preprocessor is not None:
            pipeline = _wrap(preprocessor, spec)
        else:
            pipeline = Pipeline(steps=[("model", spec)])
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=splitter, scoring="f1"
        )
        pipeline.fit(X_train, y_train)
        results[name] = {
            "pipeline": pipeline,
            "cv_f1_mean": float(np.mean(scores)),
            "cv_f1_std": float(np.std(scores)),
        }
    return results
