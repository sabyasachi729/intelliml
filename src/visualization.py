"""Exploratory data analysis (EDA) plots for IntelliML.

Every function saves PNGs under ``out_dir`` (created if needed),
closes its figures, and returns the list of paths written. Plots are
kept readable: rotated tick labels, titles, and categorical plots
capped at the top 10 categories.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PathLike = Union[str, Path]
_TOP_CATEGORIES = 10


def _save(fig: plt.Figure, out_path: Path) -> Path:
    """Save ``fig`` as a PNG, close it, and return the path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_numeric_distributions(
    df: pd.DataFrame, numeric_cols: Sequence[str], out_dir: PathLike
) -> List[Path]:
    """One histogram (with KDE) per numeric column."""
    out_dir = Path(out_dir)
    paths: List[Path] = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(series, bins=30, edgecolor="white")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {col}")
        fig.tight_layout()
        paths.append(_save(fig, out_dir / f"numeric_{col}.png"))
    return paths


def plot_categorical_counts(
    df: pd.DataFrame, categorical_cols: Sequence[str], out_dir: PathLike
) -> List[Path]:
    """One bar chart per categorical column, capped at the top 10 categories."""
    out_dir = Path(out_dir)
    paths: List[Path] = []
    for col in categorical_cols:
        if col not in df.columns:
            continue
        counts = df[col].astype(str).value_counts().head(_TOP_CATEGORIES)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_title(f"Counts of {col} (top {_TOP_CATEGORIES})")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        paths.append(_save(fig, out_dir / f"categorical_{col}.png"))
    return paths


def plot_target_distribution(y, out_dir: PathLike) -> List[Path]:
    """Bar chart of the target class counts with percentages."""
    out_dir = Path(out_dir)
    series = pd.Series(np.asarray(y))
    counts = series.value_counts().sort_index()
    total = len(series)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index.astype(str), counts.values)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution")
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value} ({100 * value / total:.1f}%)",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    return [_save(fig, out_dir / "target_distribution.png")]


def plot_missing(df: pd.DataFrame, out_dir: PathLike) -> List[Path]:
    """Bar chart of missing-value counts per column.

    Columns with no missing values are omitted; if nothing is
    missing at all, a plot stating that is saved instead so the
    output is never silently empty.
    """
    out_dir = Path(out_dir)
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    if missing.empty:
        ax.text(
            0.5,
            0.5,
            "No missing values",
            ha="center",
            va="center",
            fontsize=14,
        )
        ax.set_axis_off()
        ax.set_title("Missing Values")
    else:
        ax.bar(missing.index.astype(str), missing.values)
        ax.set_xlabel("Column")
        ax.set_ylabel("Missing count")
        ax.set_title("Missing Values per Column")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return [_save(fig, out_dir / "missing_values.png")]


def plot_correlation_heatmap(
    df: pd.DataFrame, numeric_cols: Sequence[str], out_dir: PathLike
) -> List[Path]:
    """Correlation heatmap of the numeric columns (annotated)."""
    out_dir = Path(out_dir)
    cols = [c for c in numeric_cols if c in df.columns]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(cols)), max(5, 0.6 * len(cols))))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    ax.set_title("Correlation Heatmap (numeric features)")
    for i in range(len(cols)):
        for j in range(len(cols)):
            value = corr.values[i, j]
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.5 else "black",
                )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return [_save(fig, out_dir / "correlation_heatmap.png")]
