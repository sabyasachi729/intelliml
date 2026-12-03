"""Tests for preprocessing (src.preprocessing.build/prepare).

Key property under test: the preprocessor is fitted on the training
split only, so no information from the test split leaks into it.
"""

import numpy as np
import pandas as pd

from src.preprocessing.build import build_preprocessor
from src.preprocessing.prepare import clean_churn, clean_loan


def _find_imputer(preprocessor):
    """Return the fitted SimpleImputer inside a ColumnTransformer.

    Walks the fitted transformers and returns the first object with a
    ``statistics_`` attribute (the imputer's per-column statistics).
    Returns ``None`` when no such transformer is present.
    """
    transformers = getattr(preprocessor, "named_transformers_", None) or {}
    candidates = list(transformers.values())
    candidates.extend(
        transformer
        for _, transformer, _ in getattr(preprocessor, "transformers_", [])
    )
    for transformer in candidates:
        if hasattr(transformer, "statistics_"):
            return transformer
        # Pipelines nest the imputer one level deeper.
        for _, step in getattr(transformer, "steps", []):
            if hasattr(step, "statistics_"):
                return step
    return None


def test_preprocessor_fits_on_train_only(synthetic_dataset):
    """Imputer statistics equal the train medians, not the test medians."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    preprocessor.fit(data["X_train"])
    imputer = _find_imputer(preprocessor)
    assert imputer is not None, "no fitted imputer found in preprocessor"
    train_medians = data["X_train"][data["numeric"]].median().to_numpy()
    test_medians = data["X_test"][data["numeric"]].median().to_numpy()
    # The synthetic splits genuinely differ, so this is a real check.
    assert not np.allclose(train_medians, test_medians)
    assert np.allclose(imputer.statistics_, train_medians)
    assert not np.allclose(imputer.statistics_, test_medians)


def test_preprocessor_transforms_test_without_leakage(synthetic_dataset):
    """Transforming the test split works and introduces no NaNs."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    preprocessor.fit(data["X_train"])
    transformed = preprocessor.transform(data["X_test"])
    assert transformed.shape[0] == len(data["X_test"])
    assert not np.isnan(np.asarray(transformed, dtype=float)).any()


def test_unseen_categorical_level_does_not_crash(synthetic_dataset):
    """An unseen category in the test split is ignored, not an error."""
    data = synthetic_dataset
    preprocessor = build_preprocessor(data["numeric"], data["categorical"])
    preprocessor.fit(data["X_train"])
    X_test_unseen = data["X_test"].copy()
    X_test_unseen.loc[X_test_unseen.index[0], "contract"] = "NEVER_SEEN"
    transformed = preprocessor.transform(X_test_unseen)
    assert transformed.shape[0] == len(X_test_unseen)


def test_churn_cleaner_coerces_total_charges(synthetic_churn_frame):
    """TotalCharges-style strings are coerced to numeric by clean_churn.

    clean_churn returns (X, y): X holds the coerced TotalCharges and
    y holds the mapped 0/1 target.
    """
    X, y = clean_churn(synthetic_churn_frame)
    assert pd.api.types.is_numeric_dtype(X["TotalCharges"])
    assert X["TotalCharges"].iloc[0] == 29.85
    assert X["TotalCharges"].iloc[2] == 1887.5
    # The blank entry becomes missing, not a crash or a stray string.
    assert pd.isna(X["TotalCharges"].iloc[1])
    assert y.tolist() == [0, 1, 0]


def test_loan_cleaner_sets_age_above_100_to_missing(synthetic_loan_frame):
    """Loan data-quality rule: person_age above 100 becomes missing.

    Ages 101 and 144 are data-entry errors (valid range tops out at
    100); clean_loan sets them to NaN for median imputation, while
    age 100 itself is kept.
    """
    X, y = clean_loan(synthetic_loan_frame)
    assert X["person_age"].iloc[0] == 25
    assert pd.isna(X["person_age"].iloc[1])
    assert pd.isna(X["person_age"].iloc[2])
    assert X["person_age"].iloc[3] == 100
    assert X["person_age"].iloc[4] == 30
    assert y.tolist() == [0, 1, 0, 1, 0]
