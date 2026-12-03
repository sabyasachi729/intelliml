"""Tests for processed-data versioning (src.data.versioning).

These tests never touch the real project directories: they run inside
``tmp_path`` and redirect the central path settings in
``src.data.paths`` (which ``src.data.versioning`` reads) at the
temporary location.
"""

from pathlib import Path

import pandas as pd
import pytest

import src.data.paths as paths
from src.data.versioning import save_processed


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Point processed/cache storage at tmp_path for one test.

    Patches ``PROCESSED_DIR`` and ``CACHE_DIR`` on ``src.data.paths``
    — the single source of project paths — and changes the working
    directory as well, so relative-path fallbacks stay in ``tmp_path``.
    """
    processed_dir = tmp_path / "data" / "processed"
    cache_dir = tmp_path / "data" / "cache"
    processed_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(paths, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(paths, "CACHE_DIR", cache_dir)
    monkeypatch.chdir(tmp_path)
    return {"processed_dir": processed_dir, "cache_dir": cache_dir}


def _processed_files(dirs):
    """All files currently in the processed directory tree."""
    return list(dirs["processed_dir"].rglob("*.csv"))


def _cached_files(dirs, module="churn"):
    """All cached versions for a module, sorted by name."""
    return sorted((dirs["cache_dir"] / module).glob("*.csv"))


def _frame(marker):
    """A tiny two-row frame whose content identifies which save made it."""
    return pd.DataFrame({"feature": [1, 2], "marker": [marker, marker]})


def test_first_save_creates_processed_file(isolated_dirs):
    """The first save writes the processed file; nothing is cached yet."""
    save_processed(_frame("v1"), "churn")
    assert len(_processed_files(isolated_dirs)) == 1
    assert _cached_files(isolated_dirs) == []


def test_second_save_versions_previous_file(isolated_dirs):
    """A second save moves the old file to cache as version 1."""
    save_processed(_frame("v1"), "churn")
    save_processed(_frame("v2"), "churn")
    cached = _cached_files(isolated_dirs)
    assert len(cached) == 1
    assert cached[0].name == "churn_v1.csv"
    # The cached file still holds the first save's content.
    assert pd.read_csv(cached[0])["marker"].iloc[0] == "v1"
    # The processed file now holds the second save's content.
    processed = pd.read_csv(_processed_files(isolated_dirs)[0])
    assert processed["marker"].iloc[0] == "v2"


def test_third_save_bumps_version_without_overwriting(isolated_dirs):
    """A third save creates version 2 and leaves version 1 untouched."""
    save_processed(_frame("v1"), "churn")
    save_processed(_frame("v2"), "churn")
    save_processed(_frame("v3"), "churn")
    cached = _cached_files(isolated_dirs)
    assert [path.name for path in cached] == ["churn_v1.csv", "churn_v2.csv"]
    assert pd.read_csv(cached[0])["marker"].iloc[0] == "v1"
    assert pd.read_csv(cached[1])["marker"].iloc[0] == "v2"
    processed = pd.read_csv(_processed_files(isolated_dirs)[0])
    assert processed["marker"].iloc[0] == "v3"


def test_existing_cached_version_is_never_overwritten(isolated_dirs):
    """A pre-existing cached version keeps its content after new saves."""
    module_cache = isolated_dirs["cache_dir"] / "churn"
    module_cache.mkdir(parents=True, exist_ok=True)
    sentinel = module_cache / "churn_v1.csv"
    sentinel.write_text("feature,marker\n9,keep-me\n")
    save_processed(_frame("v1"), "churn")
    save_processed(_frame("v2"), "churn")
    # The sentinel v1 file must be byte-identical to what we wrote.
    assert sentinel.read_text() == "feature,marker\n9,keep-me\n"
    cached = _cached_files(isolated_dirs)
    assert len(cached) == 2
    assert cached[1].name == "churn_v2.csv"
