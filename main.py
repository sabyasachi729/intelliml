"""Command-line interface for IntelliML.

IntelliML is a modular machine-learning classification framework covering
three modules: churn, fraud and loan.

This module is only a thin CLI: it parses arguments and delegates every
machine-learning step to the ``src`` package. It implements no ML logic
itself.

Usage:
    python main.py --list
    python main.py --module churn --train
    python main.py --module churn --train --fast
    python main.py --module churn --predict new_customers.csv
    python main.py --module churn --evaluate
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Make ``import src...`` work no matter which directory the user runs from.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_DESCRIPTIONS = {
    "churn": "Customer churn prediction.",
    "fraud": "Fraud detection.",
    "loan": "Loan risk prediction.",
}

MODULES = tuple(MODULE_DESCRIPTIONS)

# Models used by the ``--fast`` smoke path (names from CONFIG).
FAST_MODEL_KEYWORDS = ("logistic", "hist_gb", "histgradientboosting", "hist_gradient")


def _load_src():
    """Import the ``src`` package lazily.

    ``--list`` must work even before ``src`` exists, so every other
    command imports ``src`` only when it actually needs it.

    Returns:
        The imported ``src`` package.

    Raises:
        SystemExit: With a clear message when ``src`` cannot be imported.
    """
    try:
        import src  # noqa: F401
    except ImportError as exc:  # pragma: no cover - missing sibling code
        print(
            "Error: the IntelliML source package (src/) could not be "
            f"imported: {exc}\n"
            "The framework modules are not installed yet. Please make "
            "sure you are running this from the project root.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return src


def _get_logger():
    """Return the IntelliML logger, falling back to plain printing."""
    try:
        from src.utils.logging import get_logger

        return get_logger("intelliml.cli")
    except Exception:  # pragma: no cover - defensive fallback
        import logging

        return logging.getLogger("intelliml.cli")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "IntelliML: modular ML classification framework "
            "(churn, fraud, loan)."
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the available modules and exit.",
    )
    parser.add_argument(
        "--module",
        choices=list(MODULES),
        default=None,
        help="Module to work with: churn, fraud or loan.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run the full training flow for the module.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "With --train: smoke path only (LogisticRegression and "
            "HistGradientBoosting, cv=3, no tuning)."
        ),
    )
    parser.add_argument(
        "--predict",
        metavar="CSV_PATH",
        default=None,
        help="Predict on a CSV file of raw-format rows for the module.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the saved best model on the held-out test split.",
    )
    return parser


def list_modules() -> int:
    """Print the available modules with one-line descriptions."""
    print("Available IntelliML modules:")
    for module, description in MODULE_DESCRIPTIONS.items():
        print(f"  {module:<6} {description}")
    return 0


def _clean_function(module: str):
    """Return the raw-row cleaner for a module."""
    from src.preprocessing.prepare import clean_churn, clean_fraud, clean_loan

    cleaners = {"churn": clean_churn, "fraud": clean_fraud, "loan": clean_loan}
    return cleaners[module]


def _rank_key(metrics: dict) -> tuple:
    """Sort key for ranking models: test F1 first, then PR-AUC, ROC-AUC."""
    return (
        metrics.get("f1", 0.0),
        metrics.get("pr_auc", 0.0),
        metrics.get("roc_auc", 0.0),
    )


def _save_comparison_workbook(rows: list, module: str, best_name: str) -> Path:
    """Save per-model comparison metrics as an Excel workbook.

    Args:
        rows: One dict per model with metric columns.
        module: Module name (churn, fraud or loan).
        best_name: Name of the best model.

    Returns:
        Path of the written workbook.
    """
    import pandas as pd

    out_path = (
        PROJECT_ROOT
        / "outputs"
        / "reports"
        / module
        / "model_comparison.xlsx"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows)
    best_rows = [row for row in rows if row["model"] == best_name]
    best = pd.DataFrame(best_rows)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        comparison.to_excel(writer, sheet_name="Model Comparison", index=False)
        best.to_excel(writer, sheet_name="Best Model", index=False)
    return out_path


def _save_plots(module: str, y_test, metrics: dict, comparison_df) -> Path:
    """Save evaluation plots for the best model under outputs/.

    Uses the plot helpers' real signatures (see
    ``src.evaluation.plots``): the confusion matrix is plotted from
    the evaluated ``confusion_matrix``, the ROC/PR curves from
    ``y_proba``, and the model comparison from a one-row-per-model
    DataFrame with an ``f1`` column. Each plot is attempted
    independently; a plot that cannot be produced is logged as a
    warning instead of failing the training run.

    Returns:
        Directory the plots were written to.
    """
    logger = _get_logger()
    plots_dir = PROJECT_ROOT / "outputs" / "plots" / module
    plots_dir.mkdir(parents=True, exist_ok=True)
    try:
        from src.evaluation.plots import (
            plot_confusion_matrix,
            plot_model_comparison,
            plot_pr_curve,
            plot_roc_curve,
        )
    except ImportError as exc:
        logger.warning(
            "Plot helpers (src.evaluation.plots) are not available yet: "
            "%s. Skipping plots.",
            exc,
        )
        return plots_dir

    try:
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            ["0", "1"],
            plots_dir / "confusion_matrix.png",
        )
        logger.info("Saved plot: %s", plots_dir / "confusion_matrix.png")
    except Exception as exc:  # noqa: BLE001 - plots must not fail training
        logger.warning("Could not save confusion matrix plot: %s", exc)

    y_proba = metrics.get("y_proba")
    if y_proba is None:
        logger.warning(
            "Best model provides no probabilities; skipping ROC/PR plots."
        )
    else:
        for filename, func in (
            ("roc_curve.png", plot_roc_curve),
            ("pr_curve.png", plot_pr_curve),
        ):
            try:
                func(y_test, y_proba, plots_dir / filename)
                logger.info("Saved plot: %s", plots_dir / filename)
            except Exception as exc:  # noqa: BLE001 - plots must not fail training
                logger.warning("Could not save plot %s: %s", filename, exc)

    try:
        plot_model_comparison(
            comparison_df, "f1", plots_dir / "model_comparison.png"
        )
        logger.info("Saved plot: %s", plots_dir / "model_comparison.png")
    except Exception as exc:  # noqa: BLE001 - plots must not fail training
        logger.warning("Could not save model comparison plot: %s", exc)
    return plots_dir


def train_module(module: str, fast: bool = False) -> int:
    """Run the full training flow for one module.

    Flow: load raw data, validate it, build the stratified train/test
    split, build the preprocessor and estimators, train with cross
    validation, rank models by test F1 (PR-AUC / ROC-AUC as tie-break
    context), tune the best two, evaluate the tuned models on the test
    set, and save the best model plus a comparison workbook and plots.

    Args:
        module: Module name (churn, fraud or loan).
        fast: Smoke path — only LogisticRegression and
            HistGradientBoosting, cv=3, no tuning.

    Returns:
        Exit code (0 on success, 1 on failure).
    """
    logger = _get_logger()
    from src.config import CONFIG
    from src.data.loader import load_raw
    from src.data.validation import validate_dataframe
    from src.data.versioning import save_processed
    from src.evaluation.metrics import evaluate, summarize_results
    from src.models.train import build_estimators, train_models
    from src.models.tune import TUNE_GRIDS, tune_model
    from src.persistence import save_model
    from src.preprocessing.build import build_preprocessor
    from src.preprocessing.prepare import load_and_prepare

    config = CONFIG[module]
    logger.info("Training module '%s' (%s)", module, config["name"])

    # 1. Load and validate the raw data.
    raw_df = load_raw(module)
    validate_dataframe(raw_df, module)
    logger.info("Loaded raw data: %s rows", len(raw_df))

    # 2. Save the cleaned processed dataset. The cleaners return
    #    (X, y); reattach the target column for the processed file.
    X_clean, y_clean = _clean_function(module)(raw_df)
    processed_df = X_clean.copy()
    processed_df[config["target"]] = y_clean.to_numpy()
    processed_path = save_processed(processed_df, module)
    logger.info("Saved cleaned dataset: %s", processed_path)

    # 3. Stratified train/test split with preprocessing info.
    X_train, X_test, y_train, y_test, numeric, categorical = load_and_prepare(
        module, test_size=0.2, random_state=42
    )
    logger.info(
        "Train/test split: %d train rows, %d test rows",
        len(X_train),
        len(X_test),
    )

    # 4. Preprocessor and model specifications.
    preprocessor = build_preprocessor(numeric, categorical)
    model_specs = build_estimators(module, y_train=y_train)
    cv_folds = 3 if fast else 5
    if fast:
        fast_specs = {
            name: spec
            for name, spec in model_specs.items()
            if any(key in name.lower() for key in FAST_MODEL_KEYWORDS)
        }
        if len(fast_specs) >= 2:
            model_specs = fast_specs
        else:  # Fall back to the first two specs if names differ.
            model_specs = dict(list(model_specs.items())[:2])
        logger.info("Fast mode: training %s", ", ".join(model_specs))

    # 5. Train every model with cross-validation.
    trained = train_models(
        X_train,
        y_train,
        model_specs,
        preprocessor=preprocessor,
        cv=cv_folds,
        random_state=42,
    )

    # 6. Rank the untuned models by test F1.
    rows: list = []
    evaluated: dict = {}
    for name, info in trained.items():
        metrics = evaluate(info["pipeline"], X_test, y_test)
        evaluated[name] = {"pipeline": info["pipeline"], "metrics": metrics}
        rows.append(
            {
                "model": name,
                "tuned": False,
                "cv_f1_mean": info.get("cv_f1_mean"),
                "cv_f1_std": info.get("cv_f1_std"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "specificity": metrics.get("specificity"),
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
            }
        )
        logger.info(
            "Model %-28s test F1=%.4f  PR-AUC=%.4f  ROC-AUC=%.4f",
            name,
            metrics.get("f1", 0.0),
            metrics.get("pr_auc", 0.0),
            metrics.get("roc_auc", 0.0),
        )
    ranked = sorted(
        evaluated.items(),
        key=lambda item: _rank_key(item[1]["metrics"]),
        reverse=True,
    )

    # 7. Tune the best two models (skipped in fast mode).
    tuned: dict = {}
    if not fast:
        for name, info in ranked[:2]:
            param_grid = TUNE_GRIDS.get(name)
            if not param_grid:
                logger.warning(
                    "No tuning grid for model '%s'; skipping tuning.", name
                )
                continue
            best_pipeline, best_params, best_score = tune_model(
                info["pipeline"],
                param_grid,
                X_train,
                y_train,
                cv=3,
                n_iter=12,
                random_state=42,
            )
            metrics = evaluate(best_pipeline, X_test, y_test)
            tuned[name] = {"pipeline": best_pipeline, "metrics": metrics}
            rows.append(
                {
                    "model": name,
                    "tuned": True,
                    "cv_f1_mean": best_score,
                    "cv_f1_std": None,
                    "accuracy": metrics.get("accuracy"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "specificity": metrics.get("specificity"),
                    "roc_auc": metrics.get("roc_auc"),
                    "pr_auc": metrics.get("pr_auc"),
                }
            )
            logger.info(
                "Tuned %-28s test F1=%.4f (best params: %s)",
                name,
                metrics.get("f1", 0.0),
                best_params,
            )

    # 8. Pick the overall best model by test F1 (PR/ROC-AUC tie-break).
    candidates = {**evaluated, **tuned}
    best_name, best_info = max(
        candidates.items(),
        key=lambda item: _rank_key(item[1]["metrics"]),
    )
    best_pipeline = best_info["pipeline"]
    best_metrics = best_info["metrics"]
    logger.info(
        "Best model: %s (test F1=%.4f, PR-AUC=%.4f, ROC-AUC=%.4f)",
        best_name,
        best_metrics.get("f1", 0.0),
        best_metrics.get("pr_auc", 0.0),
        best_metrics.get("roc_auc", 0.0),
    )

    # 9. Save the best model, the comparison workbook and the plots.
    model_path = save_model(best_pipeline, module, "best")
    logger.info("Saved best model (%s): %s", best_name, model_path)
    workbook_path = _save_comparison_workbook(rows, module, best_name)
    logger.info("Saved model comparison workbook: %s", workbook_path)
    # One row per model (tuned metrics win where a model was tuned),
    # sorted by F1, for the comparison plot.
    comparison_df = summarize_results(
        {name: info["metrics"] for name, info in candidates.items()}
    )
    plots_dir = _save_plots(module, y_test, best_metrics, comparison_df)
    logger.info("Saved plots under: %s", plots_dir)

    print(f"\nBest model for '{module}': {best_name}")
    print(f"  Test F1:        {best_metrics.get('f1', float('nan')):.4f}")
    print(f"  Test PR-AUC:    {best_metrics.get('pr_auc', float('nan')):.4f}")
    print(f"  Test ROC-AUC:   {best_metrics.get('roc_auc', float('nan')):.4f}")
    print(f"  Model saved to: {model_path}")
    print(f"  Comparison:     {workbook_path}")
    print(f"  Plots:          {plots_dir}")
    return 0


def predict_module(module: str, csv_path: str) -> int:
    """Predict on a CSV of raw-format rows using the saved best model.

    The CSV rows are cleaned with the module's cleaner first. This
    command never trains a model.

    Args:
        module: Module name (churn, fraud or loan).
        csv_path: Path to the CSV file with raw-format rows.

    Returns:
        Exit code (0 on success, 1 on failure).
    """
    logger = _get_logger()
    from src.config import CONFIG
    from src.persistence import load_model

    path = Path(csv_path)
    if not path.is_file():
        print(f"Error: input file not found: {csv_path}", file=sys.stderr)
        return 1
    try:
        pipeline = load_model(module, "best")
    except FileNotFoundError:
        print(
            f"Error: no saved model found for module '{module}'.\n"
            f"Run training first: python main.py --module {module} --train",
            file=sys.stderr,
        )
        return 1

    import pandas as pd

    try:
        raw_df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - report unreadable input
        print(f"Error: could not read CSV file {csv_path}: {exc}",
              file=sys.stderr)
        return 1
    if raw_df.empty:
        print(f"Error: input file is empty: {csv_path}", file=sys.stderr)
        return 1

    # The cleaners return (X, y) and expect the target column to be
    # present. Prediction rows usually carry no label, so inject a
    # dummy label (a valid mapped value) when it is absent; the
    # resulting y is discarded and only the features are predicted on.
    target = CONFIG[module]["target"]
    if target not in raw_df.columns:
        dummy_label = next(iter(CONFIG[module]["target_map"]))
        raw_df = raw_df.copy()
        raw_df[target] = dummy_label
    features, _ = _clean_function(module)(raw_df)
    predictions = pipeline.predict(features)
    print(f"Predictions for {len(predictions)} rows (module '{module}'):")
    for index, prediction in enumerate(predictions):
        print(f"  row {index}: {prediction}")
    try:
        import pandas as pd

        counts = pd.Series(predictions).value_counts().sort_index()
        print("Prediction counts:")
        for value, count in counts.items():
            print(f"  {value}: {count}")
    except Exception:  # noqa: BLE001 - counts are a nicety, not essential
        pass
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(features)
            print("Probabilities (first 10 rows):")
            for index, row in enumerate(proba[:10]):
                formatted = ", ".join(f"{value:.4f}" for value in row)
                print(f"  row {index}: [{formatted}]")
        except Exception as exc:  # noqa: BLE001 - proba is best-effort
            logger.warning("Could not compute probabilities: %s", exc)
    else:
        print("This model does not provide probabilities (no predict_proba).")
    return 0


def _print_metrics(metrics: dict) -> None:
    """Print an evaluation metric dict in a readable form."""
    print("Evaluation metrics:")
    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    ):
        value = metrics.get(key)
        if value is None:
            print(f"  {key:<12} n/a")
        elif isinstance(value, float):
            print(f"  {key:<12} {value:.4f}")
        else:
            print(f"  {key:<12} {value}")
    confusion = metrics.get("confusion_matrix")
    if confusion is not None:
        print("Confusion matrix:")
        print(confusion)
    report = metrics.get("classification_report")
    if report is not None:
        print("Classification report:")
        if isinstance(report, dict):
            for label, scores in report.items():
                if isinstance(scores, dict):
                    print(
                        f"  {label:<12} precision={scores.get('precision', 0):.4f} "
                        f"recall={scores.get('recall', 0):.4f} "
                        f"f1={scores.get('f1-score', 0):.4f} "
                        f"support={scores.get('support', 0)}"
                    )
                else:
                    print(f"  {label:<12} {scores}")
        else:
            print(report)


def evaluate_module(module: str) -> int:
    """Evaluate the saved best model on the held-out test split.

    Args:
        module: Module name (churn, fraud or loan).

    Returns:
        Exit code (0 on success, 1 on failure).
    """
    from src.evaluation.metrics import evaluate
    from src.persistence import load_model
    from src.preprocessing.prepare import load_and_prepare

    try:
        pipeline = load_model(module, "best")
    except FileNotFoundError:
        print(
            f"Error: no saved model found for module '{module}'.\n"
            f"Run training first: python main.py --module {module} --train",
            file=sys.stderr,
        )
        return 1
    _, X_test, _, y_test, _, _ = load_and_prepare(
        module, test_size=0.2, random_state=42
    )
    metrics = evaluate(pipeline, X_test, y_test)
    print(f"Evaluation of the saved best model (module '{module}'):")
    _print_metrics(metrics)
    return 0


def main(argv: Optional[list] = None) -> int:
    """Entry point for the IntelliML CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        return list_modules()

    if not (args.train or args.predict is not None or args.evaluate):
        parser.error(
            "nothing to do: pass --train, --predict <csv> or --evaluate "
            "(or --list to see the available modules)."
        )
    if args.module is None:
        parser.error("--module {churn,fraud,loan} is required with "
                     "--train, --predict or --evaluate.")
    if args.fast and not args.train:
        parser.error("--fast can only be used together with --train.")
    if args.predict is not None and (args.train or args.evaluate):
        parser.error("--predict cannot be combined with --train or "
                     "--evaluate in one run.")

    _load_src()  # Fail fast with a clear message when src/ is missing.

    if args.train:
        return train_module(args.module, fast=args.fast)
    if args.predict is not None:
        return predict_module(args.module, args.predict)
    if args.evaluate:
        return evaluate_module(args.module)
    return 0  # pragma: no cover - argparse guards above make this unreachable


if __name__ == "__main__":
    raise SystemExit(main())
