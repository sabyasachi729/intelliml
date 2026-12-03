# Outputs

This folder is empty in the repository on purpose. Everything under
`outputs/` is generated when you run the code — never shipped.

Run a module and the outputs appear:

```text
python main.py --module churn --train
```

- `outputs/plots/<module>/` — EDA charts (distributions, target, missing
  values, correlations) and evaluation charts (confusion matrix, ROC
  curve, precision–recall curve, model comparison, feature importance /
  SHAP summary).
- `outputs/reports/<module>/model_comparison.xlsx` — one workbook per
  module comparing every trained model on the test set, plus the best
  model's full metrics.

Run a notebook instead and the same files appear, since the notebooks
use the same `src/` code. `data/processed/` and `models/` work the
same way: processed datasets and saved pipelines are created on run.
