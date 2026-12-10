"""Scoring helpers shared by all experiments.

The main metric is the F1-score of the positive label; accuracy, precision and
recall are reported next to it. Abstentions (``config.ABSTAIN``) are never
counted as correct: an abstained positive is a false negative, and an abstained
object of either class lowers accuracy. The ``*_answered`` values are computed
only on the objects that received a label, and ``abstention_rate`` says how
many did not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import ABSTAIN, POSITIVE_LABEL


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def classification_scores(y_true, y_pred, *, positive: int = POSITIVE_LABEL) -> dict:
    """Accuracy, precision, recall and F1 of the positive label, with abstention accounting."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    answered = y_pred != ABSTAIN
    is_pos = y_true == positive
    said_pos = answered & (y_pred == positive)

    tp = int((said_pos & is_pos).sum())
    fp = int((said_pos & ~is_pos).sum())
    fn = int((is_pos & ~said_pos).sum())  # includes abstained positives
    precision, recall, f1 = _prf(tp, fp, fn)

    fn_answered = int((is_pos & answered & ~said_pos).sum())
    _, _, f1_answered = _prf(tp, fp, fn_answered)
    n_answered = int(answered.sum())
    correct = int((answered & (y_pred == y_true)).sum())
    return {
        "n": int(len(y_true)),
        "accuracy": correct / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "abstention_rate": 1.0 - n_answered / len(y_true),
        "accuracy_answered": correct / n_answered if n_answered else float("nan"),
        "f1_answered": f1_answered if n_answered else float("nan"),
    }


def summarize(values, confidence: float = 0.95) -> dict:
    """Mean, sample standard deviation and a t-based confidence interval of the mean."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "n": n}


def grid_scores(result, y_true, *, positive: int = POSITIVE_LABEL) -> pd.DataFrame:
    """One row per (metric, strategy, k) of a ``GridResult`` with quality and candidate counts.

    ``mean_retained`` is the average number of candidates kept per query and
    ``mean_generated`` the average number generated; ``strategy="all"`` has
    ``k = 0`` because it ignores the budget.
    """
    rows = []
    for key in result.keys:
        metric, strategy, k = key
        row = {"metric": metric, "strategy": strategy, "k": k}
        row.update(classification_scores(y_true, result.labels[key], positive=positive))
        row["mean_retained"] = float(result.n_retained[key].mean())
        row["mean_generated"] = float(result.n_generated.mean())
        rows.append(row)
    return pd.DataFrame(rows)
