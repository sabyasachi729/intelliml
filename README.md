# IntelliML

**IntelliML — a reusable, modular Machine Learning classification framework for real-world predictive problems.**

One framework, three classification problems: customer churn prediction, financial fraud detection, and loan risk prediction. Each module has its own dataset, preprocessing, model experiments, evaluation and saved artifacts — but all shared logic lives in reusable Python modules under `src/`, never duplicated across notebooks.

No project here is presented as professional work for a client. These are practice projects, built end to end and tested, with every finding computed from the data.

## The three problems

| Module | Problem | Dataset | Target | Headline |
|---|---|---|---|---|
| Customer churn | Will a telecom customer leave? | IBM Telco, 7,043 customers | `Churn` (Yes = 1, 26.5%) | Naive Bayes, churner recall 0.84, ROC-AUC 0.81 |
| Fraud detection | Is this transaction fraudulent? | ULB credit card, 20,000-row sample (all 492 fraud cases) | `Class` (1 = fraud, 2.46% of sample) | SMOTE random forest, PR-AUC 0.90, recall 0.85 |
| Loan risk | Will this loan default? | Credit risk, 32,581 applications | `loan_status` (1 = default, 21.82%) | XGBoost, default recall 0.81, ROC-AUC 0.95 |

## Languages

- **Python 45%** (110,651 bytes) — `main.py`, `src/`, `tests/`, `scripts/`
- **Jupyter Notebook 55%** (134,554 bytes) — the three analysis notebooks

This is the ratio GitHub shows for a repository, counted the way GitHub counts it: code files only. Documentation (`.md`) and data (`.csv`) files do not count towards it.

## Architecture

```
IntelliML/
├── data/
│   ├── raw/                  # original datasets, never modified
│   │   ├── customer_churn/Telco-Customer-Churn.csv
│   │   ├── fraud_detection/Fraud-Detection-Dataset.csv
│   │   └── loan_risk/Loan-Risk.csv
│   ├── processed/            # ONLY the latest finalised processed dataset
│   └── cache/                # previous processed versions (v1, v2, ...)
├── models/                   # saved pipelines, one folder per module
├── notebooks/
│   ├── 01_customer_churn/customer_churn_analysis.ipynb
│   ├── 02_fraud_detection/fraud_detection_analysis.ipynb
│   └── 03_loan_risk/loan_risk_analysis.ipynb
├── outputs/
│   ├── plots/                # EDA + evaluation charts, per module
│   └── reports/              # model comparison workbooks, per module
├── scripts/
│   └── download_data.py      # fetch the full ULB fraud file
├── src/
│   ├── config.py             # per-module configuration (the single source of truth)
│   ├── data/                 # paths, loading, validation, versioning
│   ├── preprocessing/        # cleaning, feature engineering, pipelines
│   ├── models/               # training, tuning
│   ├── evaluation/           # metrics, plots
│   ├── explainability/       # SHAP (with permutation-importance fallback)
│   ├── utils/                # logging
│   ├── persistence.py        # joblib save/load
│   └── visualization.py      # EDA plots
├── tests/                    # pytest suite (synthetic data, clearly labelled)
├── main.py                   # CLI entry point
├── requirements.txt
└── .gitignore
```

Shared logic lives in `src/`; the notebooks and `main.py` only orchestrate it. Nothing is duplicated across modules.

### How the pieces fit

1. **Load** — `src/data/loader.py` reads the raw CSV; `validation.py` checks shape, types, missing values, duplicates and the target distribution.
2. **Clean** — `src/preprocessing/prepare.py` applies each module's documented cleaning and feature engineering, then `load_and_prepare()` makes a stratified 80/20 train/test split.
3. **Preprocess** — `build_preprocessor()` builds a `ColumnTransformer`: median imputation + standard scaling for numbers, most-frequent imputation + one-hot encoding for categories. It is fitted on training data only — never on test data.
4. **Train** — `train_models()` fits each model inside a full `Pipeline` (preprocessor + estimator) with 5-fold stratified cross-validation scored on F1.
5. **Tune** — the best 2 models per module are tuned with `RandomizedSearchCV` (≤ 12 iterations, 3-fold).
6. **Evaluate** — accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, confusion matrix and classification report; ROC, precision–recall and comparison plots are saved.
7. **Explain** — SHAP summary plots for the final model (permutation importance if SHAP cannot run for a model). Feature importance is never presented as proof of causation.
8. **Save** — the winning model is saved as a complete pipeline (preprocessing included) with joblib, so it can score new rows without any extra code.

### Processed-data versioning

`data/processed/` holds only the latest finalised processed dataset per module. When a new one is saved, the previous file is moved to `data/cache/<module>/` as `<module>_vN.csv` with the next free version number — cached versions are never overwritten, and a failed save leaves the old processed file intact.

## Datasets

### Customer churn — IBM Telco (7,043 rows × 21 cols)

Source: the classic IBM Telco customer churn dataset, via its public mirrors. Target `Churn` (Yes = 1: 1,869, 26.5%). `TotalCharges` is stored as text with blank values for tenure-0 customers; it is coerced to numeric and the blanks are median-imputed. `customerID` is an identifier and is dropped. 0 duplicates, no other missing values.

### Fraud detection — ULB credit card, real data (sample 20,000 rows × 31 cols)

Source: Kaggle `mlg-ulb/creditcardfraud` — 284,807 real European card transactions over 48 hours in September 2013, 492 fraud (0.173%). The full file (150 MB) is over GitHub's 100 MB per-file limit, so the repo ships a documented sample: **all 492 fraud cases plus 19,508 random legitimate transactions** (seed 42), shuffled — see `data/raw/fraud_detection/README.md`.

**Read this before quoting any fraud metric: the sample is fraud-enriched.** Its fraud rate is 2.46%, against 0.173% in the full file. That is deliberate — a random 20,000-row sample would hold only ~35 fraud cases, too few to learn from — but it means precision and recall measured here do not translate directly to the real-world rate. Always quote the sample rate alongside any fraud metric. To get the full file, run `python scripts/download_data.py` (downloads `creditcard.csv` from the Hugging Face mirror `meghloughney/creditcardfraud`).

Columns: `Time` (seconds since the first transaction), `V1`–`V28` (PCA-transformed features), `Amount`, target `Class` (1 = fraud). No missing values; 21 exact duplicate rows in the sample (1,081 in the full file) are dropped by cleaning. There are no leakage columns in this dataset. Derived features: `hour` (hour within the 48-hour window) and `log_amount` (Amount is heavily skewed).

### Loan risk — credit risk (32,581 rows × 12 cols)

Source: the credit risk dataset in `PhilChodrow/ml-notes` (`data/credit-risk`), using the **full** file — train (26,064) + test (6,517) combined, same 12 columns. Target `loan_status` (1 = default: 7,108, 21.82%). Missing: `person_emp_length` 895, `loan_int_rate` 3,116 (median-imputed). 165 duplicate rows are dropped.

Data-quality finding: `person_age` runs 20–144, and ages above 100 (5 rows: 123 and 144) are implausible data-entry errors. They are set to missing and median-imputed, and the finding is reported in the loan notebook.

## Technology stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, matplotlib, seaborn, joblib, SciPy, pytest, Jupyter, openpyxl.

## Installation

```text
git clone <this repo>
cd IntelliML
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
```

No `.venv` is required to share the project — it is only a local copy of the installed packages and can be rebuilt from `requirements.txt`.

## How to run it

No outputs are shipped in this repository. Run the code and the outputs appear — Excel workbooks, charts and saved models are created on run, never shipped.

**See the available modules:**

```text
python main.py --list
```

**Train one module (full run — all models, tuning of the best 2):**

```text
python main.py --module churn --train
python main.py --module fraud --train
python main.py --module loan --train
```

**Quick smoke run (2 models, no tuning):**

```text
python main.py --module fraud --train --fast
```

**Evaluate the saved best model on the held-out test split:**

```text
python main.py --module churn --evaluate
```

**Predict on new rows (a CSV in the module's raw format; never trains):**

```text
python main.py --module loan --predict new_applications.csv
```

If no trained model exists yet, `--predict` and `--evaluate` fail with a clear message telling you to run `--train` first.

**Run the notebooks:** open `notebooks/01_customer_churn/`, `02_fraud_detection/` or `03_loan_risk/` and click **Run > Run All Cells**. Each notebook follows the same 23-step progression: introduction, problem, business understanding, loading, data quality, EDA, preprocessing, split, baseline, model experiments, cross-validation, tuning, comparison, selection, threshold analysis, final evaluation, explainability, prediction examples, saving, findings.

**Run the tests:**

```text
python -m pytest tests/ -q
```

## Results

All numbers below are test-set results (20% stratified holdout) from the full notebook runs, executed end to end and recomputed from the data — nothing typed in by hand. Model selection follows each module's own metric focus, not accuracy.

### Customer churn (test: 1,409 customers, 374 churners)

Final model **Naive Bayes**, selected on recall of churners — the expensive mistake is a churner the model calls safe.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Tuned logistic (C=1.0, balanced) | 0.737 | 0.503 | 0.783 | **0.613** | 0.841 | 0.632 |
| Logistic | 0.806 | 0.657 | 0.559 | 0.604 | — | — |
| **Naive Bayes (final)** | 0.696 | 0.460 | **0.840** | 0.594 | 0.808 | 0.587 |
| Gradient boosting | 0.806 | 0.674 | 0.524 | 0.589 | — | — |
| HistGradientBoosting | 0.793 | 0.633 | 0.529 | 0.576 | — | — |
| XGBoost | 0.745 | 0.516 | 0.650 | 0.575 | — | — |
| KNN | 0.757 | 0.542 | 0.553 | 0.548 | — | — |
| Extra trees | 0.775 | 0.592 | 0.492 | 0.537 | — | — |
| Random forest | 0.781 | 0.615 | 0.471 | 0.533 | — | — |
| Decision tree | 0.725 | 0.483 | 0.505 | 0.494 | — | — |

Tuning improved logistic regression's F1 from 0.604 to 0.613. Confusion matrix for the final model (rows = actual, columns = predicted): [[666, 369], [60, 314]] — 314 of 374 churners caught, 60 missed. SHAP's top drivers: two-year contract, month-to-month contract, tenure, then tech support and streaming add-ons (mostly "no internet service" flags).

### Fraud detection (test: 3,996 transactions, 95 fraud — enriched 2.46% sample)

Final model **SMOTE random forest** (SMOTE applied only inside training folds), selected on PR-AUC.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **SMOTE random forest (final)** | 0.996 | 0.953 | 0.853 | **0.900** | 0.976 | **0.899** |
| Extra trees | — | — | — | 0.898 | 0.962 | 0.898 |
| XGBoost | — | — | — | 0.898 | 0.976 | 0.889 |
| Random forest | — | — | — | 0.894 | 0.970 | 0.896 |
| Tuned extra trees | 0.995 | 0.963 | 0.832 | 0.893 | 0.977 | 0.890 |
| HistGradientBoosting | — | — | — | 0.874 | 0.948 | 0.893 |
| Logistic | 0.974 | 0.470 | 0.905 | 0.619 | 0.969 | 0.892 |

Confusion matrix for the final model: [[3897, 4], [14, 81]] — 81 of 95 frauds caught, 14 missed, only 4 false alarms out of 3,901 legitimate transactions (false-positive rate 0.001). The threshold maximising F1 is 0.54, which gives the same metrics as the 0.5 default here. Plain logistic regression is the cautionary tale: recall 0.905 but precision 0.47 — it catches fraud by crying wolf.

Known weak spot: explainability for the fraud winner fell back to permutation importance (SHAP could not run on the SMOTE pipeline) and the importances came out near zero for every feature, because they were scored on accuracy — on a 97.5%-legitimate test set, permuting a feature barely moves accuracy. The fraud explanation is therefore uninformative in this version; the fix is to score permutation importance on PR-AUC instead.

### Loan risk (test: 6,484 applications, 1,418 defaults)

Final model **XGBoost**, selected on recall of defaults.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Tuned HistGradientBoosting | 0.937 | 0.975 | 0.732 | **0.836** | 0.944 | 0.902 |
| HistGradientBoosting | 0.937 | 0.978 | 0.728 | 0.835 | 0.946 | 0.904 |
| Random forest | 0.935 | 0.972 | 0.722 | 0.828 | 0.930 | 0.883 |
| Tuned random forest | 0.934 | 0.964 | 0.726 | 0.828 | 0.936 | 0.891 |
| **XGBoost (final)** | 0.925 | 0.842 | **0.807** | 0.824 | 0.951 | 0.909 |
| Gradient boosting | — | — | 0.710 | 0.813 | 0.925 | 0.875 |
| Extra trees | — | — | 0.683 | 0.785 | 0.910 | 0.850 |
| Decision tree | — | — | 0.774 | 0.750 | 0.847 | 0.613 |
| KNN | — | — | 0.616 | 0.709 | 0.857 | 0.735 |
| Logistic | — | — | 0.570 | 0.656 | 0.868 | 0.727 |
| Naive Bayes | — | — | 0.465 | 0.550 | 0.825 | 0.584 |

Confusion matrix for the final model: [[4852, 214], [274, 1144]] — 1,144 of 1,418 defaults caught. Cost of its mistakes on the test set: 274 false approvals (defaults called safe) worth $2,522,825 in loan value, against 214 false rejections worth $2,041,225. Raising the threshold to 0.68 (the F1-maximising point) lifts precision to 0.940 and F1 to 0.841, but recall falls to 0.761 — 339 defaults missed instead of 274. SHAP's top drivers: applicant income, loan percent of income, and loan interest rate.

## Evaluation methodology

Models are compared on the held-out test split (20%, stratified), never on training data, and never by accuracy alone:

- **Churn** — judged mainly on recall of churners (a missed churner is lost revenue) together with ROC-AUC.
- **Fraud** — judged on PR-AUC, recall and precision, plus the false-positive rate and threshold tuning. Accuracy is meaningless here: predicting "never fraud" scores ~97.5% accuracy on the sample and ~99.8% on the full file.
- **Loan** — judged on recall of defaults, with the cost of false approvals (a defaulted loan) against false rejections (a good customer turned away).

Preprocessing is fitted on training data only. Resampling (SMOTE) is used only inside an imbalanced-learn pipeline within training folds, as one fraud experiment — never before the split — so validation and test data keep their natural class distributions. Class weighting (`class_weight='balanced'` / `scale_pos_weight`) is used for the fraud models.

## Model persistence

Every saved model is a complete scikit-learn `Pipeline` — preprocessing included — stored with joblib under `models/<module>/best.joblib`. Loading it and calling `predict` on raw-format rows just works; no separate preprocessing step is needed at prediction time. Processed datasets and comparison workbooks are regenerated on every run.

## Example predictions

```text
python main.py --module fraud --train --fast
python main.py --module fraud --predict new_transactions.csv
```

`--predict` prints the predicted class for each row and, where the model supports it, the predicted probabilities.

## Limitations — read before quoting the findings

- **Fraud metrics are on the enriched 2.46% sample**, not the 0.173% real-world rate. Precision in particular would be far lower at the real rate.
- **Churn is a single telecom provider's teaching dataset**, not a live customer base; `TotalCharges` blanks and the 26.5% churn rate are properties of this file.
- **Loan is one credit-risk snapshot** (one file, no time dimension); the age>100 fix touches only 5 rows and cannot move the results.
- **Feature importance is not causation.** SHAP/permutation importance says which inputs the model leans on, not what causes the outcome.
- **No deployment.** There is no API, dashboard or scheduled retraining — the framework trains, evaluates, explains and saves models locally.
- Tuning covers only the best 2 models per module, with small randomized searches (≤ 12 iterations, 3-fold), so better hyperparameters may exist.

## Future improvements

- Train the fraud module on the full 284,807-row file and re-measure precision at the real 0.173% rate.
- Add a calibration step for the fraud model's probabilities.
- Add a simple prediction API (e.g. FastAPI) in front of the saved pipelines.
- Track experiments (parameters, metrics, artifacts) instead of relying on file names.
- Add a dashboard summarising the three modules' latest results.
