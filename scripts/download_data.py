"""Download the full ULB credit card fraud dataset.

The shipped file ``data/raw/fraud_detection/Fraud-Detection-Dataset.csv``
is a 20,000-row sample (all 492 fraud cases + 19,508 legitimate rows).
The full file (284,807 rows, ~150 MB) is too large for GitHub's 100 MB
per-file limit, so it is not in the repo. Run this script from the
project root to fetch it from the Hugging Face mirror:

    python scripts/download_data.py

It saves the full file as
``data/raw/fraud_detection/creditcard_full.csv`` (kept out of the
shipped sample; see ``data/raw/fraud_detection/README.md``).

Requires only the standard library (urllib).
"""

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/meghloughney/creditcardfraud"
    "/resolve/main/creditcard.csv"
)
DEST = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "fraud_detection"
    / "creditcard_full.csv"
)


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST} ({DEST.stat().st_size:,} bytes)")
        return 0
    print(f"Downloading {URL}")
    print(f"  -> {DEST} (~150 MB, this takes a while)")
    try:
        urllib.request.urlretrieve(URL, DEST)
    except Exception as exc:  # network or HTTP error: leave no partial file
        if DEST.exists():
            DEST.unlink()
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print(f"Done: {DEST} ({DEST.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
