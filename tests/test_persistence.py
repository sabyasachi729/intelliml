"""Tests for model persistence (src.persistence).

Saves and loads go to a temporary directory, never to the project's
real ``models/`` folder: the central ``MODELS_DIR`` setting in
``src.data.paths`` (which ``src.persistence`` reads) is redirected
to ``tmp_path`` for each test.
"""

import numpy as np
import pytest

import src.data.paths as paths
from src.models.train import build_estimators, train_models
from src.persistence import load_model, save_model
from src.preprocessing.build import build_preprocessor


@pytest.fixture
def isolated_models_dir(tmp_path, monkeypatch):
    """Point model storage at tmp_path for one test."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(paths, "MODELS_DIR", models_dir)
    monkeypatch.chdir(tmp_path)
    return models_dir


def _fit_small_pipeline(synthetic_dataset):
    """Fit one small pipeline on synthetic data and return it."""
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
    return trained[name]["pipeline"]


def test_save_and_load_round_trip(synthetic_dataset, isolated_models_dir):
    """A fitted pipeline survives save/load with identical predictions."""
    pipeline = _fit_small_pipeline(synthetic_dataset)
    before = pipeline.predict(synthetic_dataset["X_test"])
    save_model(pipeline, "churn", "test_best")
    loaded = load_model("churn", "test_best")
    after = loaded.predict(synthetic_dataset["X_test"])
    assert np.array_equal(before, after)


def test_save_writes_a_file(synthetic_dataset, isolated_models_dir):
    """Saving a model creates a file under the models directory."""
    pipeline = _fit_small_pipeline(synthetic_dataset)
    save_model(pipeline, "churn", "test_best")
    saved = list(isolated_models_dir.rglob("*.joblib"))
    assert saved, "no .joblib file was written under the models directory"


def test_load_missing_model_raises(synthetic_dataset, isolated_models_dir):
    """Loading a model that was never saved raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_model("churn", "does_not_exist")
