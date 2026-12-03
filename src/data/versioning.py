"""Versioned saving of processed datasets for IntelliML.

Rule: the processed file for a module is always
``data/processed/<module>/<module>.csv``. When a new version is saved
over an existing one, the old file is first moved to
``data/cache/<module>/<module>_vN.csv`` with the next free integer
``N`` (existing cached versions are never overwritten). The new file
is written atomically via a temporary file plus ``os.replace``, so a
failure leaves the previous processed file intact.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import get_config
from src.data import paths
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _next_cache_path(cache_dir: Path, stem: str) -> Path:
    """Return the next free versioned path ``<stem>_vN.csv`` in ``cache_dir``."""
    version = 1
    while True:
        candidate = cache_dir / f"{stem}_v{version}.csv"
        if not candidate.exists():
            return candidate
        version += 1


def save_processed(
    df: pd.DataFrame, module: str, filename: Optional[str] = None
) -> Path:
    """Save ``df`` as the processed dataset for ``module``.

    Args:
        df: Cleaned dataframe to save.
        module: One of ``churn``, ``fraud`` or ``loan``.
        filename: Optional processed filename; defaults to the standard
            ``<module>.csv``.

    Returns:
        The final path of the written processed file.

    Raises:
        ValueError: If ``module`` is unknown or ``df`` is empty.
        OSError: If writing fails; in that case the previous processed
            file is left intact and the error is re-raised.
    """
    get_config(module)  # Validates the module name.
    if df is None or df.empty:
        raise ValueError(f"Cannot save an empty dataframe for module {module!r}.")

    target = (
        paths.PROCESSED_DIR / module / filename
        if filename
        else paths.processed_path(module)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.cache_dir(module)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cached_path: Optional[Path] = None
    tmp_path: Optional[Path] = None
    try:
        # 1. Write the new file to a temp file in the same directory
        #    (same filesystem, so os.replace below is atomic).
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent), prefix=f".{target.stem}.", suffix=".tmp"
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        df.to_csv(tmp_path, index=False)

        # 2. Only now that the new version is safely on disk, archive
        #    the old processed file to the version cache.
        if target.exists():
            cached_path = _next_cache_path(cache_dir, target.stem)
            os.replace(target, cached_path)
            logger.info("Archived previous processed file to %s", cached_path)

        # 3. Atomically promote the temp file to the processed location.
        os.replace(tmp_path, target)
        tmp_path = None
    except Exception:
        # Clean up the temp file, and if the old file was already
        # archived, restore it so the processed file stays intact.
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if cached_path is not None and cached_path.exists() and not target.exists():
            os.replace(cached_path, target)
            logger.warning("Restored previous processed file to %s", target)
        raise

    logger.info("Saved processed dataset for %s to %s", module, target)
    return target
