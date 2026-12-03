"""Tests for data loading and validation (src.data.loader/validation)."""

import pandas as pd
import pytest

from src.data.loader import load_raw
from src.data.validation import validate_dataframe


def test_validate_synthetic_churn_frame(synthetic_churn_frame):
    """Validation accepts a synthetic frame that has the target column."""
    validate_dataframe(synthetic_churn_frame, "churn")


def test_validate_raises_on_missing_target(synthetic_churn_frame):
    """Validation raises when the module's target column is absent."""
    frame = synthetic_churn_frame.drop(columns=["Churn"])
    with pytest.raises((ValueError, KeyError, TypeError, AssertionError)):
        validate_dataframe(frame, "churn")


def test_load_raw_churn_shape_and_target():
    """Real churn file loads read-only: 7,043 rows, target present."""
    df = load_raw("churn")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 7043
    assert "Churn" in df.columns
    assert df["Churn"].dropna().isin(["Yes", "No"]).all()


def test_load_raw_churn_does_not_crash_on_reload():
    """Loading the real churn file twice gives the same shape."""
    first = load_raw("churn")
    second = load_raw("churn")
    assert first.shape == second.shape == (7043, 21)
