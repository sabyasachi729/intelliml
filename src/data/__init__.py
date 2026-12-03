"""Data layer: paths, loading, validation and processed-file versioning."""

from src.data.loader import load_processed, load_raw
from src.data.paths import (
    CACHE_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REPORTS_DIR,
)
from src.data.validation import validate_dataframe
from src.data.versioning import save_processed

__all__ = [
    "CACHE_DIR",
    "MODELS_DIR",
    "OUTPUTS_DIR",
    "PLOTS_DIR",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "RAW_DIR",
    "REPORTS_DIR",
    "load_processed",
    "load_raw",
    "save_processed",
    "validate_dataframe",
]
