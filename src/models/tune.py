"""Hyperparameter tuning for IntelliML.

Small randomized-search grids per model. Tuning optimises F1, not
accuracy: for fraud (0.573% positives) and loan defaults, accuracy is
dominated by the majority class, while F1 balances catching positives
against false alarms. Only the best two models per module are tuned;
callers decide which two (see ``tune_model``).

Grid keys are plain estimator parameter names (e.g. ``"C"``). When
the tuned object is a Pipeline, :func:`tune_model` prefixes each key
with the final step's name (``"model__C"``), so callers never need to
know the pipeline step layout.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

RANDOM_STATE = 42

#: Small tuning grids, keyed by model name. Values are lists of
#: candidate values for each estimator parameter.
TUNE_GRIDS: Dict[str, Dict[str, list]] = {
    "logistic": {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "class_weight": [None, "balanced"],
    },
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", None],
        "class_weight": [None, "balanced"],
    },
    "extra_trees": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", None],
        "class_weight": [None, "balanced"],
    },
    "hist_gb": {
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [None, 5, 10],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1],
    },
    "xgboost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6, 9],
        "learning_rate": [0.05, 0.1, 0.2],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
}


def _prefix_grid(param_grid: Dict[str, list], step_name: str) -> Dict[str, list]:
    """Prefix unprefixed grid keys with ``"<step_name>__"``."""
    prefixed = {}
    for key, values in param_grid.items():
        if "__" in key:
            prefixed[key] = values
        else:
            prefixed[f"{step_name}__{key}"] = values
    return prefixed


def _total_combinations(param_grid: Dict[str, list]) -> int:
    """Count the full Cartesian product size of a grid of lists."""
    sizes = [len(v) for v in param_grid.values()]
    return int(np.prod(sizes)) if sizes else 1


def tune_model(
    pipeline,
    param_grid: Dict[str, list],
    X_train,
    y_train,
    cv: int = 3,
    n_iter: int = 12,
    random_state: int = RANDOM_STATE,
) -> Tuple[Any, Dict[str, Any], float]:
    """Randomized-search tune a (possibly pipelined) model on F1.

    Args:
        pipeline: Fitted or unfitted estimator / Pipeline to tune.
            When it is a Pipeline, grid keys are prefixed with the
            final step's name automatically.
        param_grid: Dict of estimator parameter name -> candidate
            values (see ``TUNE_GRIDS``).
        X_train: Training features.
        y_train: Training labels (0/1).
        cv: Number of stratified folds.
        n_iter: Random combinations to try; capped at the total
            number of combinations in the grid.
        random_state: Seed for the search and the folds.

    Returns:
        ``(best_pipeline, best_params, best_score)`` where
        ``best_score`` is the best mean cross-validated F1.
    """
    try:
        step_name = pipeline.steps[-1][0]
    except (AttributeError, IndexError, TypeError):
        step_name = "model"
    grid = _prefix_grid(param_grid, step_name)
    n_iter = min(n_iter, _total_combinations(grid))
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=grid,
        n_iter=n_iter,
        scoring="f1",
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, dict(search.best_params_), float(search.best_score_)
