"""Model persistence for IntelliML.

Saved models are always full sklearn (or imbalanced-learn) pipelines
that include preprocessing, so a saved model can predict directly
from raw cleaned features. Files live at
``models/<module>/<name>.joblib`` and are written with joblib.
"""

from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from src.config import get_config
from src.data import paths
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _model_file(module: str, name: str) -> Path:
    """Return the model path ``models/<module>/<name>.joblib``.

    Resolved through ``src.data.paths`` at call time, so redirecting
    ``paths.MODELS_DIR`` (e.g. in tests) redirects model storage.
    """
    return paths.model_path(module, name)


def save_model(model: Any, module: str, name: str) -> Path:
    """Save a fitted pipeline to ``models/<module>/<name>.joblib``.

    Args:
        model: A fitted sklearn/imblearn ``Pipeline`` that includes
            preprocessing.
        module: One of ``churn``, ``fraud`` or ``loan``.
        name: Model name (without extension).

    Returns:
        The path of the written file.

    Raises:
        ValueError: If ``module`` is unknown.
        TypeError: If ``model`` is not a pipeline.
    """
    get_config(module)  # Validates the module name.
    if not isinstance(model, Pipeline):
        raise TypeError(
            "A saved model must be a full sklearn Pipeline including "
            f"preprocessing; got {type(model).__name__!r} instead."
        )
    path = _model_file(module, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model %s for %s to %s", name, module, path)
    return path


def load_model(module: str, name: str) -> Any:
    """Load a fitted pipeline from ``models/<module>/<name>.joblib``.

    Raises:
        ValueError: If ``module`` is unknown.
        FileNotFoundError: If no saved model exists at that path.
    """
    get_config(module)  # Validates the module name.
    path = _model_file(module, name)
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model found for module {module!r} with name "
            f"{name!r} at {path}. Train and save the model first."
        )
    model = joblib.load(path)
    logger.info("Loaded model %s for %s from %s", name, module, path)
    return model
