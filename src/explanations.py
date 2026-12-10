"""Readable explanations of top-k lazy predictions (presentation only).

Every number shown here comes from ``LazyTopKClassifier.explain`` or from the
training context the classifier was fitted on; nothing is re-scored.

``annotate``             adds the context facts a reader needs to check an
                         explanation: the training range of every feature, the
                         class sizes, and per retained candidate its relative
                         interval widths, whether it is accepted (at least
                         ``min_support`` supporters and no opposers), whether it
                         covers only copies of its own source (a trivial local
                         candidate) and on which feature its opposers differ
                         most from its supporters.
``describe_candidate``   two plain-English sentences per candidate.
``render_explanation``   Markdown: query, decision, candidate table, evidence.
``compare_k``            the decision of the same classifier for several budgets k.
``render_k_comparison``  Markdown table of ``compare_k``.
``to_jsonable``          the annotated explanation as plain JSON types.
"""
from __future__ import annotations

import copy
from typing import Sequence

import numpy as np

from .candidate_generation import IntervalContext
from .config import K_VALUES

MAX_IDS = 12  # identifiers listed before a supporter or opposer list is truncated


# ---------------------------------------------------------------------------- annotation


def _rows_of(context: IntervalContext, ids: Sequence) -> np.ndarray:
    """Feature values of the training objects with the given identifiers."""
    return context.X[np.isin(context.ids, np.asarray(ids))]


def candidate_contrast(context: IntervalContext, supporter_ids: Sequence, opposer_ids: Sequence) -> dict | None:
    """Feature on which the mean opposer differs most from the mean supporter (relative to the range).

    Returns ``None`` when the candidate has no opposers.
    """
    if len(opposer_ids) == 0:
        return None
    supporters = _rows_of(context, supporter_ids).mean(axis=0)
    opposers = _rows_of(context, opposer_ids).mean(axis=0)
    gaps = context.relative(np.abs(opposers - supporters))
    j = int(np.argmax(gaps))
    return {
        "feature": context.feature_names[j],
        "supporter_mean": float(supporters[j]),
        "opposer_mean": float(opposers[j]),
        "relative_gap": float(gaps[j]),
    }


def source_multiplicity(context: IntervalContext, source_id) -> int:
    """Training objects with exactly the source's description and class (the source included)."""
    g = int(np.flatnonzero(context.ids == source_id)[0])
    same = (context.X == context.X[g]).all(axis=1) & (context.y == context.y[g])
    return int(same.sum())


def annotate(explanation: dict, context: IntervalContext, min_support: int = 2) -> dict:
    """Copy of ``explanation`` with the context facts listed in the module docstring."""
    out = dict(explanation)
    names = context.feature_names
    out["feature_ranges"] = {name: (float(lo), float(hi)) for name, lo, hi in
                             zip(names, context.feature_min, context.feature_max)}
    out["class_sizes"] = {c.item(): int(n) for c, n in zip(context.classes, context.class_counts)}
    out["n_train"] = int(context.n)
    out["min_support"] = min_support
    rows = []
    for row in explanation["candidates"]:
        widths = context.relative(np.asarray(row["box"].widths))
        multiplicity = source_multiplicity(context, row["source_id"])
        rows.append(
            row
            | {
                "relative_widths": {name: float(w) for name, w in zip(names, widths)},
                "accepted": row["tp"] >= min_support and row["fp"] == 0,
                "multiplicity": multiplicity,
                "covers_only_source": row["tp"] + row["fp"] == multiplicity,
                "closure_contains_query": row["closure"].contains(list(explanation["query"].values())),
                "contrast": candidate_contrast(context, row["supporter_ids"], row["opposer_ids"]),
            }
        )
    out["candidates"] = rows
    return out


# ---------------------------------------------------------------------------- sentences


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _count(n: int, noun: str) -> str:
    """``1 opposer`` / ``3 opposers``."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _geometry(candidate: dict) -> str:
    """Which features the box constrains most and least tightly, relative to the training range."""
    widths = candidate["relative_widths"]
    names = sorted(widths, key=lambda name: (widths[name], list(widths).index(name)))
    tight, loose = names[0], names[-1]
    zero = [name for name in names if widths[name] == 0.0]
    text = (
        f"narrowest on {tight} ({_pct(widths[tight])} of its training range), "
        f"widest on {loose} ({_pct(widths[loose])})"
    )
    if len(zero) > 1:
        text += f"; {len(zero)} of {len(names)} features have width 0 (query and source share the value)"
    return text


def _evidence(candidate: dict, class_size: int) -> str:
    """Supporters and opposers in words."""
    tp, fp = candidate["tp"], candidate["fp"]
    if candidate["covers_only_source"]:
        copies = candidate["multiplicity"]
        what = "only its source" if copies == 1 else f"only its source and {copies - 1} identical copies"
        return f"it contains {what} (a trivial local candidate: {tp} supporter, no opposer)"
    opposers = "no counterexample" if fp == 0 else f"{_count(fp, 'counterexample')} of another class (opposers)"
    return (
        f"it contains {_count(tp, 'training object')} of its class (supporters, {_pct(tp / class_size)} of that "
        f"class) and {opposers}"
    )


def _metric_reason(candidate: dict, explanation: dict) -> str:
    """Why the ranking metric gives this candidate its score, using only shown numbers."""
    metric, s = explanation["metric"], candidate["score"]
    p, loc, prox, tp, fp = (candidate[x] for x in ("precision", "locality", "proximity", "tp", "fp"))
    n = explanation["n_train"]
    prior = explanation["class_sizes"][candidate["label"]] / n
    reasons = {
        "qw_precision": f"precision {p:.3f} x locality {loc:.3f} = {s:.3f}, i.e. purity discounted by box width",
        "qwp_log_support": f"precision {p:.3f} x locality {loc:.3f} x log(1 + {tp}) = {s:.3f}",
        "locality": f"locality {loc:.3f}: only the narrowness of the box counts, not the labels inside it",
        "precision": f"precision {p:.3f}: only purity counts",
        "wracc": f"coverage {(tp + fp) / n:.3f} x (precision {p:.3f} - prior {prior:.3f}) = {s:.4f}",
        "wilson": f"the 95% Wilson lower bound of precision {p:.3f} over {tp + fp} covered objects is {s:.3f}",
        "graded_hypothesis": (
            f"certainty {s / prox:.3f} x proximity {prox:.3f} = {s:.3f}" if prox > 0 else f"score {s:.3f}"
        )
        + ("; the box is closed, so it is a strict hypothesis" if candidate["strict_hypothesis"] else ""),
    }
    return reasons.get(metric, f"{metric} = {s:.4f}")


def describe_candidate(candidate: dict, explanation: dict) -> str:
    """Two sentences a non-specialist can check against the table of an annotated explanation."""
    class_size = explanation["class_sizes"][candidate["label"]]
    first = (
        f"Rank {candidate['rank']}, class {candidate['label']}, built from training object "
        f"{candidate['source_id']}: the box is {_geometry(candidate)}; {_evidence(candidate, class_size)}."
    )
    second = f"{explanation['metric']} scores it {_metric_reason(candidate, explanation)}"
    contrast = candidate["contrast"]
    if contrast is not None:
        second += (
            f"; its opposers differ from its supporters most on {contrast['feature']} "
            f"(mean {contrast['opposer_mean']:.4g} versus {contrast['supporter_mean']:.4g})"
        )
    return first + " " + second + "."


# ---------------------------------------------------------------------------- Markdown


def format_ids(ids: Sequence, limit: int = MAX_IDS) -> str:
    """``{1, 2, 3}`` or the first ``limit`` identifiers and how many more there are."""
    ids = list(ids)
    if not ids:
        return "none"
    shown = ", ".join(str(i) for i in ids[:limit])
    return f"{{{shown}}}" if len(ids) <= limit else f"{{{shown}, ...}} ({len(ids) - limit} more, {len(ids)} in total)"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _value(x: float) -> str:
    return f"{x:.4g}"


def decision_summary(explanation: dict) -> str:
    """One paragraph: how the retained candidates split between classes and how the vote ended."""
    labels = [c["label"] for c in explanation["candidates"]]
    counts = ", ".join(f"{labels.count(c)} for class {c}" for c in explanation["class_weights"])
    weights = ", ".join(f"class {c}: {w:.4f}" for c, w in explanation["class_weights"].items())
    verdict = "abstains" if explanation["abstained"] else f"predicts class {explanation['predicted']}"
    split = "all retained candidates agree" if len(set(labels)) <= 1 else "the retained candidates disagree"
    return (
        f"The classifier {verdict}. Of {explanation['n_retained']} retained candidates "
        f"(out of {explanation['n_generated']} generated) {counts}; {split}. "
        f"Vote weights ({explanation['vote']}): {weights}; margin {explanation['margin']:.4f} "
        f"(0 = tie, 1 = unanimous)."
    )


def render_explanation(
    explanation: dict, *, title: str | None = None, true_label=None, max_ids: int = MAX_IDS
) -> str:
    """Markdown rendering of an annotated explanation (see ``annotate``)."""
    names = list(explanation["query"])
    inline_box = len(names) <= 6
    lines = [f"#### {title}", ""] if title else []
    query = ", ".join(f"{name} = {_value(v)}" for name, v in explanation["query"].items())
    lines.append(f"Query: {query}" + ("" if true_label is None else f"; true class {true_label}") + ".")
    lines.append("")
    lines.append(
        f"Configuration: metric `{explanation['metric']}`, strategy `{explanation['strategy']}`, "
        f"k = {explanation['k']}, {explanation['vote']} vote. Training objects: {explanation['n_train']} "
        f"(class sizes {', '.join(f'{c}: {n}' for c, n in explanation['class_sizes'].items())})."
    )
    lines.append("")
    lines.append(decision_summary(explanation))
    lines.append("")
    header = ["rank", "class", "source", *(["box"] if inline_box else []), "tp", "fp", "precision", "support",
              "lift", "locality", "proximity", "score", "unfalsified", "accepted", "closed", "strict hyp."]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---:" if h not in ("box", "class") else "---" for h in header) + "|")
    for c in explanation["candidates"]:
        cells = [c["rank"], c["label"], c["source_id"]]
        if inline_box:
            cells.append(" × ".join(f"[{_value(lo)}, {_value(hi)}]" for lo, hi in c["intervals"].values()))
        cells += [c["tp"], c["fp"], f"{c['precision']:.3f}", f"{c['support']:.4f}", f"{c['lift']:.3f}",
                  f"{c['locality']:.4f}", f"{c['proximity']:.4f}", f"{c['score']:.4f}",
                  _yes(c["unfalsified"]), _yes(c["accepted"]), _yes(c["closed"]), _yes(c["strict_hypothesis"])]
        lines.append("| " + " | ".join(str(x) for x in cells) + " |")
    lines.append("")
    if inline_box:
        lines.append("Box columns follow the feature order " + ", ".join(names) + ".")
        lines.append("")
    for c in explanation["candidates"]:
        lines.append(f"- **Candidate {c['rank']}** (class {c['label']}, source {c['source_id']}): {c['description']}.")
        lines.append(f"  Supporters {format_ids(c['supporter_ids'], max_ids)}; "
                     f"opposers {format_ids(c['opposer_ids'], max_ids)}.")
        inside = "contains" if c["closure_contains_query"] else "does not contain"
        if c["tp"] == 1:
            lines.append(f"  Closure: the description of the single supporter; it {inside} the query.")
        else:
            closure = c["closure"].format(names, ".4g")
            lines.append(f"  Closure (bounding box of the supporters): {closure}; it {inside} the query.")
        lines.append(f"  {describe_candidate(c, explanation)}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- budgets


def compare_k(classifier, query, ks: Sequence[int] = K_VALUES, query_key: int = 0) -> list[dict]:
    """Prediction, margin and retained-candidate classes of ``classifier`` for every budget in ``ks``.

    The classifier is copied for each k; its other settings are unchanged.
    """
    rows = []
    for k in ks:
        variant = copy.copy(classifier)
        variant.k = k
        prediction = variant.predict_one(query, query_key=query_key)
        labels = prediction.candidates.labels[prediction.retained].tolist()
        rows.append(
            {
                "k": k,
                "predicted": prediction.label,
                "margin": float(prediction.margin),
                "class_weights": prediction.class_weights,
                "retained_classes": labels,
                "retained_sources": prediction.candidates.source_ids[prediction.retained].tolist(),
                "unanimous": len(set(labels)) <= 1,
            }
        )
    return rows


def render_k_comparison(rows: list[dict], metric: str, true_label=None) -> str:
    """Markdown table of ``compare_k`` output."""
    lines = [
        "| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |",
        "|---|---:|---:|---|---:|---|---|",
    ]
    for r in rows:
        correct = "-" if true_label is None else _yes(r["predicted"] == true_label)
        lines.append(
            f"| {metric} | {r['k']} | {r['predicted']} | {correct} | {r['margin']:.4f} | "
            f"{' '.join(str(c) for c in r['retained_classes'])} | {format_ids(r['retained_sources'])} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- JSON


def to_jsonable(value):
    """Plain JSON types: boxes become ``{"lo": [...], "hi": [...]}``, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "lo") and hasattr(value, "hi"):
        return {"lo": list(value.lo), "hi": list(value.hi)}
    if isinstance(value, np.generic):
        return value.item()
    return value
