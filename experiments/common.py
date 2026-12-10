"""Helpers shared by the experiment scripts: paths, reproducible output, contexts.

Conventions
-----------
* ``results/<dataset>/*.csv``  deterministic tables: identical on every run.
* ``results/runtime/*.csv``    wall-clock measurements: differ between runs.
* ``reports/figures/*.png``    figures used by the report and the notebooks.
* ``results/logs/*.log``       console output of long runs.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, reproducible rendering
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.candidate_generation import IntervalContext  # noqa: E402
from src.data import Dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNTIME = RESULTS / "runtime"
FIGURES = ROOT / "reports" / "figures"


def dataset_dir(name: str) -> Path:
    """``results/<name>/``, created on demand."""
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_table(table: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """Write a CSV with a fixed number format so that reruns are byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    table.to_csv(temporary, index=index, float_format="%.10g", lineterminator="\n")
    os.replace(temporary, path)  # atomic: a concurrent reader never sees a half-written table
    return path


def save_figure(fig, name: str) -> Path:
    """Save ``reports/figures/<name>.png`` and close the figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def context_for(dataset: Dataset, train_idx) -> IntervalContext:
    """Training context of one split; identifiers are the dataset's row ids."""
    return IntervalContext(
        dataset.X[train_idx], dataset.y[train_idx], ids=dataset.ids[train_idx], feature_names=dataset.feature_names
    )


def n_jobs(default: int = 2) -> int:
    """Worker processes for split-level parallelism (env ``LAZYFCA_JOBS``); results do not depend on it."""
    return max(1, int(os.environ.get("LAZYFCA_JOBS", default)))
