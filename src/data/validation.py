"""Basic validation and profiling of dataframes for IntelliML."""

from typing import Any, Dict

import pandas as pd

from src.config import get_config


def validate_dataframe(df: pd.DataFrame, module: str) -> Dict[str, Any]:
    """Validate ``df`` for ``module`` and return a profiling report.

    The report contains the shape, per-column dtypes, per-column
    missing-value counts, the number of duplicate rows and the target
    value distribution.

    Args:
        df: Dataframe to validate (raw or cleaned).
        module: One of ``churn``, ``fraud`` or ``loan``.

    Returns:
        Dict with keys ``shape``, ``dtypes``, ``missing``, ``duplicates``
        and ``target_distribution``.

    Raises:
        ValueError: If ``df`` is empty or the module's target column
            is missing.
    """
    config = get_config(module)
    target = config["target"]

    if df is None or df.empty:
        raise ValueError(f"Dataframe for module {module!r} is empty.")
    if target not in df.columns:
        raise ValueError(
            f"Target column {target!r} is missing from the dataframe "
            f"for module {module!r}; columns present: {list(df.columns)}."
        )

    target_counts = df[target].value_counts(dropna=False)
    return {
        "shape": tuple(df.shape),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": {col: int(n) for col, n in df.isna().sum().items()},
        "duplicates": int(df.duplicated().sum()),
        "target_distribution": {
            key: int(value) for key, value in target_counts.items()
        },
    }
