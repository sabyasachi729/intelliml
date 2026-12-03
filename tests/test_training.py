"""Tests for the train/evaluate round trip (src.models/src.evaluation)."""

import numpy as np

from src.evaluation.metrics import evaluate
from src.models.train import build_estimators, train_models
from src.preprocessing.build import build_preprocessor

REQUIRED_METRIC_KEYS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "roc_auc",
    "pr_auc",
    "confusion_matrix",
    "classification_report",
    "y_pred",
    "y_proba",
}


def test_train_evaluate_round_trip_on_synthetic_data(synthetic_dataset):
    """Two models train (cv=2) and evaluate on small synthetic data."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    specs = build_estimators("churn", y_train=data["y_train"])
    assert len(specs) >= 2
    # Keep the round trip fast: any two models will do.
    two_specs = dict(list(specs.items())[:2])
    trained = train_models(
        data["X_train"],
        data["y_train"],
        two_specs,
        preprocessor=preprocessor,
        cv=2,
        random_state=42,
    )
    assert set(trained) == set(two_specs)
    for name, info in trained.items():
        assert "pipeline" in info
        assert "cv_f1_mean" in info
        metrics = evaluate(info["pipeline"], data["X_test"], data["y_test"])
        assert REQUIRED_METRIC_KEYS <= set(metrics)
        assert 0.0 <= metrics["f1"] <= 1.0
        assert len(metrics["y_pred"]) == len(data["y_test"])


def test_evaluate_returns_all_required_metric_keys(synthetic_dataset):
    """evaluate() returns every required key on a fitted pipeline."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    specs = build_estimators("churn", y_train=data["y_train"])
    name = next(iter(specs))
    trained = train_models(
        data["X_train"],
        data["y_train"],
        {name: specs[name]},
        preprocessor=preprocessor,
        cv=2,
        random_state=42,
    )
    metrics = evaluate(
        trained[name]["pipeline"], data["X_test"], data["y_test"]
    )
    missing = REQUIRED_METRIC_KEYS - set(metrics)
    assert not missing, f"missing metric keys: {missing}"
    # confusion_matrix is a 2x2 list of ints (rows = true, cols = pred).
    confusion = np.asarray(metrics["confusion_matrix"])
    assert confusion.shape == (2, 2)
    assert isinstance(metrics["classification_report"], dict)


def test_predict_proba_present_where_supported(synthetic_dataset):
    """Models that support probabilities expose predict_proba."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    specs = build_estimators("churn", y_train=data["y_train"])
    trained = train_models(
        data["X_train"],
        data["y_train"],
        dict(list(specs.items())[:2]),
        preprocessor=preprocessor,
        cv=2,
        random_state=42,
    )
    supported = [
        name
        for name, info in trained.items()
        if hasattr(info["pipeline"], "predict_proba")
    ]
    assert supported, "no trained model exposes predict_proba"
    for name in supported:
        proba = trained[name]["pipeline"].predict_proba(data["X_test"])
        assert proba.shape == (len(data["X_test"]), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
