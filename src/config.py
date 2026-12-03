"""Central configuration for IntelliML.

One entry per module (``churn`` | ``fraud`` | ``loan``). Each entry
records the raw file location (relative to the project root), the
target column and its mapping to 0/1, every column dropped during
cleaning together with the reason, the numeric and categorical
feature lists *after* cleaning, and the model names to try.

Feature lists are the contract shared by the preprocessing, modelling,
evaluation and explainability layers: do not change a list here
without updating the matching ``clean_*`` function in
``src/preprocessing/prepare.py``.

Notes on the fraud module (see also ``src/preprocessing/prepare.py``
and ``data/raw/fraud_detection/README.md``): the fraud data is the
REAL ULB credit card dataset (Kaggle ``mlg-ulb/creditcardfraud``).
The shipped file is a 20,000-row sample keeping ALL 492 fraud cases
plus 19,508 legitimate transactions (seed 42), so the sample fraud
rate is 2.46% against 0.173% in the full 284,807-row file -- this
enrichment is documented honestly wherever the sample is described.
There are no leakage columns in this dataset. ``V1``--``V28`` are
PCA-transformed numeric features; ``Amount`` is heavily skewed, so
``log_amount`` is derived and ``Amount`` is scaled by the
preprocessor; ``hour`` is derived from ``Time`` (seconds since the
first transaction).
"""

from typing import Any, Dict, List

RANDOM_STATE = 42

CONFIG: Dict[str, Dict[str, Any]] = {
    "churn": {
        "name": "Customer Churn Prediction",
        "raw_path": "data/raw/customer_churn/Telco-Customer-Churn.csv",
        "target": "Churn",
        "target_map": {"Yes": 1, "No": 0},
        "drop": ["customerID"],
        "drop_reasons": {
            "customerID": "Identifier column; carries no predictive signal.",
        },
        "numeric": ["tenure", "MonthlyCharges", "TotalCharges"],
        "categorical": [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ],
        "models": [
            "logistic",
            "tree",
            "random_forest",
            "extra_trees",
            "grad_boost",
            "hist_gb",
            "xgboost",
            "knn",
            "nb",
        ],
        "random_state": RANDOM_STATE,
    },
    "fraud": {
        "name": "Credit Card Fraud Detection",
        "raw_path": "data/raw/fraud_detection/Fraud-Detection-Dataset.csv",
        "target": "Class",
        "target_map": {0: 0, 1: 1},
        # Real ULB credit card data (Kaggle mlg-ulb/creditcardfraud).
        # Shipped file: 20,000-row sample keeping ALL 492 fraud cases +
        # 19,508 legitimate transactions (seed 42) -> 2.46% fraud in
        # the sample vs 0.173% in the full 284,807-row file. No missing
        # values. 21 exact duplicate rows in the sample (1,081 in the
        # full file) are dropped by clean_fraud(). No leakage columns.
        "drop": [],
        "drop_reasons": {},
        "numeric": (
            ["Time", "hour", "Amount", "log_amount"]
            + [f"V{i}" for i in range(1, 29)]
        ),
        "categorical": [],
        "models": [
            "logistic",
            "random_forest",
            "extra_trees",
            "hist_gb",
            "xgboost",
        ],
        "random_state": RANDOM_STATE,
    },
    "loan": {
        "name": "Loan Default Risk Prediction",
        "raw_path": "data/raw/loan_risk/Loan-Risk.csv",
        "target": "loan_status",
        "target_map": {0: 0, 1: 1},
        # Full credit_risk_dataset.csv (train 26,064 + test 6,517):
        # 32,581 rows, 7,108 defaults (21.82%). Missing: person_emp_length
        # 895, loan_int_rate 3,116 (median-imputed by the preprocessor).
        # 165 duplicate rows are dropped by clean_loan().
        # Data-quality rule: person_age above 100 (5 rows, ages 123/144)
        # is an implausible data-entry error — set to missing and imputed.
        "drop": [],
        "drop_reasons": {},
        "numeric": [
            "person_age",
            "person_income",
            "person_emp_length",
            "loan_amnt",
            "loan_int_rate",
            "loan_percent_income",
            "cb_person_cred_hist_length",
        ],
        "categorical": [
            "person_home_ownership",
            "loan_intent",
            "loan_grade",
            "cb_person_default_on_file",
        ],
        "models": [
            "logistic",
            "tree",
            "random_forest",
            "extra_trees",
            "grad_boost",
            "hist_gb",
            "xgboost",
            "knn",
            "nb",
        ],
        "random_state": RANDOM_STATE,
    },
}

MODULES: List[str] = list(CONFIG.keys())


def get_config(module: str) -> Dict[str, Any]:
    """Return the configuration entry for ``module``.

    Raises:
        ValueError: If ``module`` is not one of ``churn``, ``fraud`` or ``loan``.
    """
    if module not in CONFIG:
        raise ValueError(
            f"Unknown module {module!r}; expected one of {sorted(CONFIG)}."
        )
    return CONFIG[module]
