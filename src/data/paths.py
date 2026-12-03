"""Project path resolution for IntelliML.

Every path is resolved from ``PROJECT_ROOT``, which is derived from
this file's location, so no absolute paths are hardcoded anywhere in
the shipped code. Importing this module never creates directories.
"""

from pathlib import Path

from src.config import get_config

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

SRC_DIR: Path = PROJECT_ROOT / "src"


def raw_path(module: str) -> Path:
    """Return the raw CSV path for ``module`` (from ``CONFIG``)."""
    return PROJECT_ROOT / get_config(module)["raw_path"]


def processed_path(module: str) -> Path:
    """Return the standard processed CSV path for ``module``.

    Standard name: ``data/processed/<module>/<module>.csv``.
    """
    return PROCESSED_DIR / module / f"{module}.csv"


def cache_dir(module: str) -> Path:
    """Return the version-cache directory for ``module``."""
    return CACHE_DIR / module


def model_path(module: str, name: str) -> Path:
    """Return the saved-model path ``models/<module>/<name>.joblib``."""
    return MODELS_DIR / module / f"{name}.joblib"


def plot_path(module: str, name: str) -> Path:
    """Return a plot path ``outputs/plots/<module>/<name>``."""
    return PLOTS_DIR / module / name


def report_path(module: str, name: str) -> Path:
    """Return a report path ``outputs/reports/<module>/<name>``."""
    return REPORTS_DIR / module / name
