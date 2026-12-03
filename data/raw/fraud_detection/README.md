# Fraud Detection Dataset — Sampling Note

## What is in this folder

`Fraud-Detection-Dataset.csv` is a **20,000-row sample** (random seed 42)
of the real ULB credit card fraud dataset (`creditcard.csv`), which has
**284,807 transactions** from European cardholders over 48 hours in
September 2013.

## The sample is fraud-enriched — read this first

The sample keeps **ALL 492 fraud cases** from the full file, plus 19,508
randomly chosen legitimate transactions, shuffled. That makes the sample
much richer in fraud than the real world:

- Fraudulent transactions in the sample: **492 (2.46%)**
- Legitimate transactions in the sample: 19,508 (97.54%)
- Fraudulent transactions in the full file: **492 (0.173%)**
- Legitimate transactions in the full file: 284,315 (99.827%)

The enrichment is deliberate: with only 0.173% fraud, a random 20,000-row
sample would contain about 35 fraud cases — too few to learn from. Keeping
every fraud case makes the sample usable for modelling, but it means the
2.46% rate in this file is **not** the real-world fraud rate. The
framework's train/test split stays stratified, and every evaluation in
this project is reported on the sample — precision and recall here do not
translate directly to the 0.173% real-world rate. Always quote the sample
rate alongside any metric.

## What the full file looks like (verified)

- 284,807 rows × 31 columns, 0 missing values
- 1,081 exact duplicate rows in the full file (21 in this sample) — the
  cleaning step drops exact duplicates and reports the count
- `Time`: seconds since the first transaction, 0–172,792 (48 hours)
- `V1`–`V28`: PCA-transformed numeric features (original features withheld
  for confidentiality)
- `Amount`: mean $88.35, median $22, max $25,691.16 in the full file
  (heavily skewed — the framework derives `log_amount` and scales `Amount`)
- Target `Class`: 1 = fraud, 0 = legitimate
- No leakage columns in this dataset

## Source of the full file

Kaggle dataset `mlg-ulb/creditcardfraud`
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), mirrored on
Hugging Face at
https://huggingface.co/datasets/meghloughney/creditcardfraud
(file `creditcard.csv`).

## Why only a sample is in the repo

The full file is **150 MB**, which exceeds GitHub's 100 MB per-file
limit, so it is **not** included in this repository.

## Getting the full file

Run `python scripts/download_data.py` from the project root. It downloads
`creditcard.csv` from the Hugging Face mirror into
`data/raw/fraud_detection/creditcard_full.csv` (outside the shipped sample)
so you can reproduce the sample or train on the full file.

## Sampling script

The script that drew this sample lives in the builder's work directory,
not in this project. It took all 492 fraud rows and a random sample of
19,508 legitimate rows (seed 42), shuffled the result, and saved it here.
