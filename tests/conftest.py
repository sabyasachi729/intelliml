"""Shared pytest fixtures for the IntelliML test suite.

All synthetic data used here is clearly labelled synthetic: it is made
up on the spot with scikit-learn's ``make_classification`` and a small
hand-built churn-like frame, and it never comes from the real datasets.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Make ``import src...`` work when pytest runs from the project root
# (or from anywhere else): the project root is the parent of tests/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def synthetic_dataset():
    """A small synthetic binary-classification dataset.

    Returns a dict with a DataFrame (``df``), feature/target splits
    (``X_train``, ``X_test``, ``y_train``, ``y_test``), and the names of
    the numeric and categorical columns. The categorical column is a
    binned version of one numeric feature, so it is fully synthetic.
    """
    X_raw, y_raw = make_classification(
        n_samples=200,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )
    df = pd.DataFrame(
        X_raw, columns=["age", "income", "tenure", "monthly_charges"]
    )
    df["contract"] = pd.cut(
        df["tenure"],
        bins=[-4, -1, 0, 1, 4],
        labels=["A", "B", "C", "D"],
    ).astype(str)
    df["target"] = y_raw
    numeric = ["age", "income", "tenure", "monthly_charges"]
    categorical = ["contract"]
    X = df[numeric + categorical]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return {
        "df": df,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric": numeric,
        "categorical": categorical,
    }


@pytest.fixture(scope="session")
def synthetic_loan_frame():
    """A tiny synthetic loan-like frame for the loan cleaner.

    ``person_age`` deliberately includes values above 100 (101 and
    144), which the loan data-quality rule treats as data-entry
    errors and sets to missing for median imputation.
    """
    return pd.DataFrame(
        {
            "person_age": [25, 101, 144, 100, 30],
            "person_income": [40000, 50000, 60000, 35000, 45000],
            "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "RENT", "OWN"],
            "person_emp_length": [5.0, 2.0, 10.0, 1.0, 3.0],
            "loan_intent": ["PERSONAL", "EDUCATION", "VENTURE", "PERSONAL", "MEDICAL"],
            "loan_grade": ["B", "A", "C", "B", "A"],
            "loan_amnt": [1000, 5000, 2000, 1500, 3000],
            "loan_int_rate": [10.0, 9.5, 12.0, 11.0, 8.5],
            "loan_status": [0, 1, 0, 1, 0],
            "loan_percent_income": [0.03, 0.10, 0.03, 0.04, 0.07],
            "cb_person_default_on_file": ["N", "Y", "N", "N", "Y"],
            "cb_person_cred_hist_length": [4, 2, 6, 3, 5],
        }
    )


@pytest.fixture(scope="session")
def synthetic_churn_frame():
    """A tiny synthetic churn-like frame for the churn cleaner.

    ``TotalCharges`` is deliberately stored as strings, including a
    blank entry, mirroring the real Telco file's quirk where that
    column needs string-to-numeric coercion.
    """
    return pd.DataFrame(
        {
            "gender": ["Female", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0],
            "tenure": [1, 12, 24],
            "MonthlyCharges": [29.85, 56.95, 89.10],
            "TotalCharges": ["29.85", " ", "1887.5"],
            "Churn": ["No", "Yes", "No"],
        }
    )
