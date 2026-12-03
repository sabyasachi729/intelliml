"""Dataset cleaning and train/test preparation for IntelliML.

Each ``clean_*`` function takes a RAW dataframe, applies the drops,
coercions and feature engineering documented for that module (every
drop decision is also recorded in ``CONFIG[module]["drop_reasons"]``
in ``src/config.py``), maps the target to 0/1, and returns cleaned
``(X, y)`` with ``X`` excluding the target.

Drop summary
------------
churn: ``customerID`` (identifier) is dropped. ``TotalCharges`` is
    stored as a string with blank ``" "`` values for tenure-0
    customers; it is coerced to numeric, blanks becoming ``NaN`` to
    be median-imputed by the preprocessor.
fraud: real ULB credit card data (``Time``, ``V1``--``V28`` PCA
    features, ``Amount``, target ``Class``). No columns are dropped
    and there are no leakage columns. Two features are derived:
    ``hour`` from ``Time`` (seconds since the first transaction;
    ``hour`` is the hour within the 48-hour window, not wall-clock)
    and ``log_amount`` = log1p(``Amount``), because ``Amount`` is
    heavily skewed. Exact duplicate rows are dropped (21 in the
    shipped 20,000-row sample; 1,081 in the full 284,807-row file).
loan: no columns are dropped. 165 duplicate rows are removed.
    Missing values (``person_emp_length``, ``loan_int_rate``) are
    left as ``NaN`` here and median-imputed by the preprocessor.
    ``person_age`` above 100 (5 rows, ages 123/144) is an implausible
    data-entry error and is set to missing for median imputation.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, get_config
from src.data.loader import load_raw

_CLEANERS = {}


def _register(module: str):
    """Decorator registering a cleaner for ``module``."""

    def decorator(func):
        _CLEANERS[module] = func
        return func

    return decorator


def _map_target(series: pd.Series, target_map: Dict) -> pd.Series:
    """Map a target series to 0/1 using ``target_map`` and cast to int."""
    return series.map(target_map).astype(int)


@_register("churn")
def clean_churn(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean the raw churn frame; return ``(X, y)``.

    Drops ``customerID`` (identifier). Coerces ``TotalCharges`` to
    numeric, turning blank ``" "`` values (tenure-0 customers) into
    ``NaN`` for median imputation by the preprocessor. Maps target
    ``Churn``: ``Yes`` -> 1, ``No`` -> 0.
    """
    config = get_config("churn")
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=[c for c in config["drop"] if c in df.columns])
    y = _map_target(df[config["target"]], config["target_map"])
    X = df.drop(columns=[config["target"]])
    return X, y


@_register("fraud")
def clean_fraud(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean the raw fraud frame; return ``(X, y)``.

    Real ULB credit card data: ``Time``, ``V1``--``V28`` (PCA
    features), ``Amount``, target ``Class`` (1 = fraud). No columns
    are dropped and there are no leakage columns in this dataset.
    Derives ``hour`` = (``Time`` // 3600) % 24 (hour within the
    48-hour window; ``Time`` 0 is the first transaction, so this is
    not wall-clock time) and ``log_amount`` = log1p(``Amount``).
    Drops exact duplicate rows (21 in the shipped sample) and logs
    the count. The target ``Class`` is already 0/1 and is cast to
    int. All features are numeric, so the categorical list is empty.
    """
    import logging

    logger = logging.getLogger(__name__)
    config = get_config("fraud")
    df = df.copy()

    n_before = len(df)
    df = df.drop_duplicates()
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.info("fraud: dropped %d exact duplicate rows", n_dropped)

    df["hour"] = (df["Time"] // 3600 % 24).astype(int)
    df["log_amount"] = np.log1p(df["Amount"])

    y = _map_target(df[config["target"]], config["target_map"])
    X = df.drop(columns=[config["target"]])
    return X, y


@_register("loan")
def clean_loan(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean the raw loan frame; return ``(X, y)``.

    Uses the full credit_risk_dataset.csv (32,581 rows: train 26,064 +
    test 6,517). Drops 165 duplicate rows. No columns are dropped.
    Missing values in ``person_emp_length`` and ``loan_int_rate`` are
    left as ``NaN`` for median imputation by the preprocessor.
    Data-quality rule: ``person_age`` above 100 is implausible
    (5 rows in this file, ages 123 and 144) — those values are set to
    missing and median-imputed like the other missing ages. Maps
    target ``loan_status`` to int 0/1.
    """
    config = get_config("loan")
    df = df.copy()
    df = df.drop_duplicates()
    n_invalid_age = int((df["person_age"] > 100).sum())
    if n_invalid_age:
        df.loc[df["person_age"] > 100, "person_age"] = np.nan
    y = _map_target(df[config["target"]], config["target_map"])
    X = df.drop(columns=[config["target"]])
    return X, y


def get_features(
    module: str, df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Clean a raw frame for ``module`` and return ``(X, y, numeric, categorical)``.

    The numeric/categorical lists come from ``CONFIG`` and describe
    the features present in ``X`` after cleaning.
    """
    config = get_config(module)
    cleaner = _CLEANERS[module]
    X, y = cleaner(df)
    return X, y, list(config["numeric"]), list(config["categorical"])


def load_and_prepare(
    module: str, test_size: float = 0.2, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], List[str]]:
    """Load the raw data for ``module``, clean it and split it.

    Returns ``(X_train, X_test, y_train, y_test, numeric, categorical)``
    using a stratified ``train_test_split`` so each split preserves
    the target class balance.
    """
    df = load_raw(module)
    X, y, numeric, categorical = get_features(module, df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, numeric, categorical
