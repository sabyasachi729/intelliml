"""Loading of raw and processed datasets for IntelliML.

Raw files live under ``data/raw/`` and are treated as read-only:
nothing in this project ever writes to them.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import get_config
from src.data import paths


def load_raw(module: str) -> pd.DataFrame:
    """Load the raw CSV for ``module`` (``churn`` | ``fraud`` | ``loan``).

    Raises:
        ValueError: If ``module`` is unknown.
        FileNotFoundError: If the raw file does not exist.
    """
    get_config(module)  # Validates the module name.
    path = paths.raw_path(module)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    return pd.read_csv(path)


def load_processed(module: str) -> Optional[pd.DataFrame]:
    """Load the processed CSV for ``module``, or ``None`` if absent.

    Raises:
        ValueError: If ``module`` is unknown.
    """
    get_config(module)  # Validates the module name.
    path: Path = paths.processed_path(module)
    if not path.exists():
        return None
    return pd.read_csv(path)
