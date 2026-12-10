"""Candidate classifiers versus strict formal FCA hypotheses, measured.

Definitions (as implemented in ``src.candidate_generation``)
-----------------------------------------------------------
* candidate        ``z(q, s) = (delta(q) meet delta(s), class of s)``, one per
                   distinct (description, class) training source;
* unfalsified      no opposers (``fp = 0``);
* accepted         unfalsified with at least two supporters (README reference rule);
* closed           the candidate box equals the meet (bounding box) of its
                   supporters, i.e. it is an intent of the class context
                   (``closure_gaps`` all zero);
* strict           accepted and closed: a strict formal (JSM) hypothesis of the
                   candidate's class that covers the query;
* own source only  the box covers no training object except the source and its
                   identical same-class copies (``tp + fp = multiplicity``).
Because the unlabelled query takes part in the meet, a candidate is generally not
closed. Its closure (the supporters' bounding box) always contains the source but
not necessarily the query; ``proximity`` = 1 - mean relative gap between the
query and that closure (1 iff closed).

When is a candidate closed?
---------------------------
Let ``B = delta(q) meet delta(s)`` have class ``c`` and supporters ``S`` (the
class-``c`` training objects in ``B``, ``s`` among them). Every supporter lies
in ``B`` and ``s`` sits at the source corner, so the closure (bounding box of
``S``) can differ from ``B`` only on the query side: ``B`` is closed iff for
every feature ``j`` with ``q_j != s_j`` some supporter ``g`` has ``g_j = q_j``.
If a class-``c`` training object equals the query, it lies in every box around
the query, so every class-``c`` candidate is closed and every other-class
candidate has an opposer. Otherwise closedness needs per-feature ties between
the query and training objects of class ``c`` inside the box. With continuous
features (banknote, wdbc) such ties essentially come only from exact
duplicates, so closed candidates and strict hypotheses exist only for test
queries that duplicate a training object: on banknote (24 exact duplicate rows)
the "queries with a strict hypothesis" are exactly the duplicate queries in
every split, and wdbc has neither duplicates nor closed candidates. With
integer features with many ties (transfusion) query values usually occur in
training and closed candidates do not need duplicates. The measured numbers
are in ``hypothesis_duplicates.csv`` and in the fixture text.

Corner effect: a training object ``g`` lies in the box of ``q`` and ``s`` only
if it lies on the same side of ``q`` as ``s`` in every feature. Wide boxes from
far wrong-class sources can therefore stay free of the query's own class and be
accepted; ``corner_*`` rows report the class shares and mean relative widths of
accepted candidates (true versus wrong class) to test this.

Protocol
--------
For every dataset and every split of ``src.data.repeated_splits`` (split 0 is the
fixed split) all candidates of every test query are generated on the training
part (no description-size constraint, deduplicated sources, bitset coverage).
Nothing is tuned: there is no data-dependent choice in this script. Per query the
script measures

1. the number of candidates and the shares unfalsified / accepted / closed /
   strict / own-source-only, over all candidates and separately over the
   candidates whose class is the query's true class and the other class;
2. whether accepted candidates (and strict hypotheses) exist for the true class
   only, the wrong class only, both or neither; the accepted version is compared
   split by split with ``lazy_rule_evidence.csv`` of e03;
3. four decisions without ranking: the classical rule (a class wins only if it
   alone has evidence) and the share vote (larger share of the class's training
   objects with evidence wins, equal shares abstain), each on accepted candidates
   and on strict hypotheses. Evidence counts training objects with their
   multiplicity, exactly as ``topk_selection.accepted_class_votes``. The
   accepted versions reproduce e03's ``classical_rule`` and ``accepted_share``
   rows (checked split by split against ``lazy_grid_splits.csv``);
   ``qw_precision/shared/k=5`` is copied from ``lazy_grid_summary.csv``;
4. the distribution of ``proximity`` over the accepted candidates (pooled over
   the test queries of a split);
5. per query whether its description equals that of a training object
   (``duplicate``; needs no label) and, for analysis only because it uses the
   test label, whether that object has the same or the other class; how many of
   its feature values occur in training; closed / strict / evidence_strict
   quantities separately for duplicate and non-duplicate queries; the query
   cross-table (with or without closed / strict candidates x duplicate or not);
6. the corner effect: pooled over queries, the share of accepted candidates of
   the true versus the wrong class and their mean relative widths (and the same
   over all candidates for comparison);
7. per decision the answered queries, how many of them duplicate a training
   object, how many are of the positive class and how many are right.
Per-split values are averaged over queries; tables give mean and std over splits.

Outputs
-------
* ``results/<dataset>/hypothesis_counts.csv``  long table: section, quantity,
  group, mean, std, min, max over splits, value on split 0, and for the
  quantities also measured by e03 the e03 mean and the largest per-split
  absolute difference;
* ``results/<dataset>/hypothesis_duplicates.csv``  same long format (without
  the e03 columns): sections ``query_flags``, ``crosstab_queries`` (query counts
  per split), ``query_group`` (duplicate, non_duplicate, duplicate_same_class,
  duplicate_other_class; NaN in a split where the group is empty, ``n_splits``
  counts the others), ``corner_accepted`` and ``corner_all``;
* ``results/<dataset>/hypothesis_rules.csv``   F1, accuracy over all test
  objects (abstentions count as errors), precision, recall, abstention rate and
  answered-only scores of the four decisions without ranking (with the e03 F1
  and the largest per-split difference from it for the two accepted rules),
  totals over splits of answered / answered duplicate / answered positive /
  answered correct queries with a plain-language ``note``, and the top-k
  reference row;
* ``results/fixture/candidates_vs_hypotheses.md``  the README robot fixture worked
  by the production code, a minimal example where a strict hypothesis covers
  the query although no candidate is accepted, and the closedness condition
  with the measured numbers of every dataset whose table exists (written after
  the datasets);
* ``reports/figures/hypotheses_shares.png``  shares of unfalsified, accepted,
  closed and strict candidates per dataset.

Run: ``python -m experiments.e10_hypotheses [--datasets banknote wdbc] [--splits 10]``
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.common import RESULTS, context_for, dataset_dir, n_jobs, save_figure, save_table
from src.candidate_generation import CandidateSet, IntervalContext, generate_candidates
from src.config import N_SPLITS, POSITIVE_LABEL
from src.data import DATASET_NAMES, Dataset, load_dataset, repeated_splits
from src.evaluation import classification_scores
from src.lazy_classifier import label_array

NOTIONS = ("unfalsified", "accepted", "closed", "strict", "own_source_only")
GROUPS = ("all", "true_class", "wrong_class")
EVIDENCE = ("true_only", "wrong_only", "both", "neither")
EVIDENCE_NOTIONS = ("accepted", "strict")
RULES = ("classical", "share_vote")
SCORES = ("f1", "accuracy", "precision", "recall", "abstention_rate", "f1_answered", "accuracy_answered")
ANSWERED = ("answered", "answered_duplicate", "answered_positive", "answered_correct")  # totals over splits
QUANTILES = {"min": 0.0, "q10": 0.1, "q25": 0.25, "median": 0.5, "q75": 0.75, "q90": 0.9, "max": 1.0}
E03_CHECKS = {  # split quantity -> column of e03's lazy_rule_evidence.csv measuring the same thing
    ("count", "candidates_per_query", "all"): "mean_generated",
    ("count", "accepted_per_query", "all"): "mean_accepted",
    ("evidence_accepted", "neither", "queries"): "frac_no_accepted",
    ("evidence_accepted", "one_class", "queries"): "frac_one_class",
    ("evidence_accepted", "both", "queries"): "frac_contradictory",
}
E03_RULES = {"accepted_classical": "classical_rule", "accepted_share_vote": "accepted_share"}
TOPK_REFERENCE = ("qw_precision", "shared", 5)
MIN_SUPPORT = 2  # README acceptance rule


# ---------------------------------------------------------------------------- notions and decisions


def notion_masks(cs: CandidateSet) -> dict[str, np.ndarray]:
    """Boolean mask of every notion in ``NOTIONS`` over the candidates of one query."""
    return {
        "unfalsified": cs.unfalsified,
        "accepted": cs.accepted(MIN_SUPPORT),
        "closed": cs.closed,
        "strict": cs.strict_hypothesis(MIN_SUPPORT),
        "own_source_only": (cs.tp + cs.fp) == cs.multiplicity,
    }


def class_evidence(cs: CandidateSet, mask: np.ndarray) -> np.ndarray:
    """Per class: training objects (with multiplicity) whose candidate is in ``mask``.

    With ``mask = cs.accepted(2)`` this equals ``topk_selection.accepted_class_votes``.
    """
    votes = np.bincount(cs.label_idx[mask], weights=cs.multiplicity[mask], minlength=cs.context.n_classes)
    return votes.astype(np.int64)


def rule_decision(votes: np.ndarray, class_counts: np.ndarray, rule: str) -> int:
    """Class index decided from per-class evidence counts, or -1 for an abstention.

    ``classical``: a class wins only if it alone has evidence. ``share_vote``: the
    class with the larger share ``votes / class_counts`` wins; no evidence or
    equal top shares abstain. These are ``classical_rule_vote`` and
    ``accepted_share_vote`` of ``src.topk_selection`` with any evidence mask.
    """
    with_evidence = np.flatnonzero(votes > 0)
    if len(with_evidence) == 0:
        return -1
    if rule == "classical":
        return int(with_evidence[0]) if len(with_evidence) == 1 else -1
    if rule == "share_vote":
        shares = votes / class_counts
        ranked = np.argsort(shares, kind="stable")
        return -1 if len(ranked) > 1 and shares[ranked[-1]] == shares[ranked[-2]] else int(ranked[-1])
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


def evidence_category(has_true: bool, has_wrong: bool) -> str:
    """Which classes have evidence for one query: ``true_only``, ``wrong_only``, ``both`` or ``neither``."""
    if has_true and has_wrong:
        return "both"
    if has_true:
        return "true_only"
    return "wrong_only" if has_wrong else "neither"


def group_share(mask: np.ndarray, members: np.ndarray) -> float:
    """Share of ``members`` inside ``mask`` (NaN if there are no members)."""
    return float(mask[members].mean()) if members.any() else float("nan")


def duplicate_flags(cs: CandidateSet, true_idx: int) -> dict:
    """Whether the query coincides with training objects, and how many of its feature values occur in training.

    ``duplicate`` needs no label. ``duplicate_same_class`` / ``duplicate_other_class`` use the query's true
    class and serve the analysis only; no decision may use them.
    """
    equal = cs.context.X == cs.query  # (n, d)
    same_description = equal.all(axis=1)
    same_class = cs.context.y_idx == true_idx
    tied = equal.any(axis=0)
    return {
        "duplicate": bool(same_description.any()),
        "duplicate_same_class": bool((same_description & same_class).any()),
        "duplicate_other_class": bool((same_description & ~same_class).any()),
        "tied_feature_share": float(tied.mean()),
        "all_features_tied": bool(tied.all()),
    }


def corner_sums(cs: CandidateSet, accepted: np.ndarray, same: np.ndarray) -> dict:
    """Counts and summed mean relative widths of the candidates by class (right / wrong) and acceptance.

    Sums, not means, so that the split can pool them over queries.
    """
    width = cs.relative_widths.mean(axis=1)
    sums = {}
    for group, members in (("true_class", same), ("wrong_class", ~same)):
        for scope, mask in (("accepted", accepted & members), ("all", members)):
            sums[f"corner:n:{scope}:{group}"] = int(mask.sum())
            sums[f"corner:width:{scope}:{group}"] = float(width[mask].sum())
    return sums


def query_record(cs: CandidateSet, true_idx: int) -> tuple[dict, np.ndarray]:
    """Per-query measurements and the proximity values of the accepted candidates."""
    masks = notion_masks(cs)
    same = cs.label_idx == true_idx
    groups = {"all": np.ones(len(cs), dtype=bool), "true_class": same, "wrong_class": ~same}
    record = {"n_generated": len(cs)} | duplicate_flags(cs, true_idx) | corner_sums(cs, masks["accepted"], same)
    for notion, mask in masks.items():
        record[f"n_{notion}"] = int(mask.sum())
        for group, members in groups.items():
            record[f"share:{notion}:{group}"] = group_share(mask, members)
    for notion in EVIDENCE_NOTIONS:
        mask = masks[notion]
        record[f"evidence:{notion}"] = evidence_category(bool((mask & same).any()), bool((mask & ~same).any()))
        votes = class_evidence(cs, mask)
        for rule in RULES:
            record[f"decision:{notion}_{rule}"] = rule_decision(votes, cs.context.class_counts, rule)
    return record, cs.proximity[masks["accepted"]]


# ---------------------------------------------------------------------------- one split


def split_quantities(records: pd.DataFrame, proximity: np.ndarray) -> dict:
    """Split-level values keyed by ``(section, quantity, group)``: query means, evidence shares, proximity."""
    out = {("count", "candidates_per_query", "all"): records["n_generated"].mean()}
    for notion in NOTIONS:
        out[("count", f"{notion}_per_query", "all")] = records[f"n_{notion}"].mean()
        for group in GROUPS:
            out[("share", notion, group)] = records[f"share:{notion}:{group}"].mean()
    for notion in EVIDENCE_NOTIONS:
        column = records[f"evidence:{notion}"]
        for category in EVIDENCE:
            out[(f"evidence_{notion}", category, "queries")] = float((column == category).mean())
        out[(f"evidence_{notion}", "one_class", "queries")] = float(column.isin(("true_only", "wrong_only")).mean())
    out[("proximity_accepted", "n_candidates", "pooled")] = float(len(proximity))
    if len(proximity):
        out[("proximity_accepted", "mean", "pooled")] = float(proximity.mean())
        for name, q in QUANTILES.items():
            out[("proximity_accepted", name, "pooled")] = float(np.quantile(proximity, q))
        out[("proximity_accepted", "share_closed", "pooled")] = float((proximity == 1.0).mean())
        out[("proximity_accepted", "share_below_0.9", "pooled")] = float((proximity < 0.9).mean())
    return out


def query_groups(records: pd.DataFrame) -> dict[str, np.ndarray]:
    """Test queries by duplicate flag; the two class-specific groups use the test label (analysis only)."""
    duplicate = records["duplicate"].to_numpy(dtype=bool)
    return {
        "duplicate": duplicate,
        "non_duplicate": ~duplicate,
        "duplicate_same_class": records["duplicate_same_class"].to_numpy(dtype=bool),
        "duplicate_other_class": records["duplicate_other_class"].to_numpy(dtype=bool),
    }


def group_mean(values: pd.Series, members: np.ndarray) -> float:
    """Mean of ``values`` over ``members`` (NaN if the group is empty)."""
    return float(values[members].mean()) if members.any() else float("nan")


def duplicate_quantities(records: pd.DataFrame) -> dict:
    """Split-level values keyed by ``(section, quantity, group)``: duplicate flags, closed / strict
    candidates per duplicate group, the query cross-table, and the pooled corner-effect widths."""
    out = {("query_flags", flag, "queries"): float(records[flag].mean())
           for flag in ("duplicate", "duplicate_same_class", "duplicate_other_class", "all_features_tied")}  # fmt: skip
    out[("query_flags", "tied_feature_share", "queries")] = float(records["tied_feature_share"].mean())
    groups = query_groups(records)
    for notion in ("closed", "strict"):
        has = records[f"n_{notion}"].to_numpy() > 0
        for dup_name in ("duplicate", "non_duplicate"):
            members = groups[dup_name]
            out[("crosstab_queries", f"with_{notion}", dup_name)] = float((has & members).sum())
            out[("crosstab_queries", f"without_{notion}", dup_name)] = float((~has & members).sum())
    evidence = records["evidence:strict"]
    for group, members in groups.items():
        out[("query_group", "n_queries", group)] = float(members.sum())
        for notion in ("closed", "strict"):
            out[("query_group", f"{notion}_per_query", group)] = group_mean(records[f"n_{notion}"], members)
            out[("query_group", f"share_{notion}", group)] = group_mean(records[f"share:{notion}:all"], members)
            out[("query_group", f"queries_with_{notion}", group)] = group_mean(records[f"n_{notion}"] > 0, members)
        for category in EVIDENCE:
            out[("query_group", f"evidence_strict_{category}", group)] = group_mean(evidence == category, members)
    sums = records.filter(like="corner:").sum()
    for scope in ("accepted", "all"):
        n_true, n_wrong = sums[f"corner:n:{scope}:true_class"], sums[f"corner:n:{scope}:wrong_class"]
        total = n_true + n_wrong
        for group, n in (("true_class", n_true), ("wrong_class", n_wrong)):
            out[(f"corner_{scope}", "share_of_candidates", group)] = n / total if total else float("nan")
            width = sums[f"corner:width:{scope}:{group}"]
            out[(f"corner_{scope}", "mean_relative_width", group)] = width / n if n else float("nan")
    return out


def answered_counts(records: pd.DataFrame, decision: str, y_test: np.ndarray, labels: np.ndarray) -> dict:
    """Answered queries of one decision: how many, how many duplicate a training object, how many positive."""
    answered = records[f"decision:{decision}"].to_numpy() >= 0
    duplicate = records["duplicate"].to_numpy(dtype=bool)
    return {
        "answered": int(answered.sum()),
        "answered_duplicate": int((answered & duplicate).sum()),
        "answered_positive": int((answered & (y_test == POSITIVE_LABEL)).sum()),
        "answered_correct": int((answered & (labels == y_test)).sum()),
    }


def run_split(dataset: Dataset, split: int, train, test) -> dict:
    """Measurements and rule scores of one split."""
    context = context_for(dataset, train)
    y_test = dataset.y[test]
    true_idx = np.searchsorted(context.classes, y_test)
    rows, proximity = [], []
    for query, t in zip(dataset.X[test], true_idx):
        record, prox = query_record(generate_candidates(context, query), int(t))
        rows.append(record)
        proximity.append(prox)
    records = pd.DataFrame(rows)
    quantities = split_quantities(records, np.concatenate(proximity))
    rules = []
    for notion in EVIDENCE_NOTIONS:
        for rule in RULES:
            decision = f"{notion}_{rule}"
            labels = label_array(context, records[f"decision:{decision}"].to_numpy())
            scores = classification_scores(y_test, labels)
            answered = answered_counts(records, decision, y_test, labels)
            rules.append({"split": split, "decision": decision} | {s: scores[s] for s in SCORES} | answered)
    return {"split": split, "quantities": quantities, "duplicates": duplicate_quantities(records),
            "rules": pd.DataFrame(rules)}  # fmt: skip


# ---------------------------------------------------------------------------- summaries


def e03_evidence(name: str) -> pd.DataFrame | None:
    """Split-level rule evidence written by e03, or None if it is missing."""
    path = RESULTS / name / "lazy_rule_evidence.csv"
    return pd.read_csv(path).set_index("split") if path.exists() else None


def summary_row(key: tuple, values: pd.Series) -> dict:
    """Section, quantity, group and the summary over splits (NaN splits ignored) of one split quantity."""
    row = dict(zip(("section", "quantity", "group"), key))
    return row | {"n_splits": int(values.notna().sum()), "mean": values.mean(), "std": values.std(ddof=1),
                  "min": values.min(), "max": values.max(), "split0": values.get(0, np.nan)}  # fmt: skip


def per_split_frame(parts: list[dict], field: str) -> pd.DataFrame:
    """Splits as rows, ``(section, quantity, group)`` keys as columns."""
    return pd.DataFrame({p["split"]: p[field] for p in parts}).T.sort_index()


def counts_table(name: str, parts: list[dict]) -> pd.DataFrame:
    """Long summary over splits of every split quantity, with the e03 cross-check where one exists."""
    per_split = per_split_frame(parts, "quantities")
    reference = e03_evidence(name)
    rows = []
    for key in per_split.columns:
        values = per_split[key].astype(float)
        row = summary_row(key, values) | {"e03_mean": np.nan, "e03_max_abs_diff": np.nan}
        if key in E03_CHECKS and reference is not None:
            theirs = reference.loc[per_split.index, E03_CHECKS[key]]
            row |= {"e03_mean": theirs.mean(), "e03_max_abs_diff": float((values - theirs).abs().max())}
        rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(0, "dataset", name)
    return table


def duplicates_table(name: str, parts: list[dict]) -> pd.DataFrame:
    """Long summary over splits of the duplicate-query and corner-effect quantities."""
    per_split = per_split_frame(parts, "duplicates")
    table = pd.DataFrame([summary_row(key, per_split[key].astype(float)) for key in per_split.columns])
    table.insert(0, "dataset", name)
    return table


def answered_note(row: dict) -> str:
    """Plain-language reading of the answered-query totals of one decision (empty if nothing stands out)."""
    notes = []
    if row["answered_total"] == 0:
        notes.append("no query answered")
    elif row["answered_duplicate_total"] == row["answered_total"]:
        notes.append("answers only test queries whose description equals a training object")
    if row["answered_total"] and row["answered_positive_total"] == 0:
        correct = "all answers correct" if row["answered_correct_total"] == row["answered_total"] else "some wrong"
        notes.append(f"no positive-class query answered so F1 = 0 ({correct})")
    return "; ".join(notes)


def rules_table(name: str, parts: list[dict]) -> pd.DataFrame:
    """Mean and std over splits of the four decisions without ranking, plus the top-k reference row."""
    splits = pd.concat([p["rules"] for p in parts], ignore_index=True)
    summary_path, splits_path = RESULTS / name / "lazy_grid_summary.csv", RESULTS / name / "lazy_grid_splits.csv"
    grid = pd.read_csv(summary_path) if summary_path.exists() else None
    e03_splits = pd.read_csv(splits_path) if splits_path.exists() else None
    rows = []
    for decision, group in splits.groupby("decision", sort=False):
        notion, rule = decision.split("_", 1)
        row = {"decision": decision, "evidence": notion, "rule": rule, "ranking": "none", "n_splits": len(group)}
        for score in SCORES:
            row |= {f"{score}_mean": group[score].mean(), f"{score}_std": group[score].std(ddof=1)}
        if e03_splits is not None and decision in E03_RULES:
            e03 = e03_splits[e03_splits["strategy"] == E03_RULES[decision]].set_index("split")["f1"]
            theirs = e03.loc[group["split"]].to_numpy()
            row |= {"e03_f1_mean": theirs.mean(), "e03_f1_max_abs_diff": np.abs(group["f1"].to_numpy() - theirs).max()}
        row |= {f"{count}_total": int(group[count].sum()) for count in ANSWERED}
        row |= {"note": answered_note(row), "source": "e10_hypotheses"}
        rows.append(row)
    if grid is not None:
        metric, strategy, k = TOPK_REFERENCE
        ref = grid[(grid["metric"] == metric) & (grid["strategy"] == strategy) & (grid["k"] == k)].iloc[0]
        row = {"decision": f"{metric}/{strategy}/k={k}", "evidence": "all candidates", "rule": "top-k weighted vote",
               "ranking": metric, "n_splits": int(ref["n_splits"])}  # fmt: skip
        for score in ("f1", "accuracy", "precision", "recall"):
            row |= {f"{score}_mean": ref[f"{score}_mean"], f"{score}_std": ref[f"{score}_std"]}
        row |= {"abstention_rate_mean": ref["abstention_rate_mean"], "source": "lazy_grid_summary.csv (e03)"}
        rows.append(row)
    table = pd.DataFrame(rows)
    columns = ["decision", "evidence", "rule", "ranking", "n_splits"]
    columns += [f"{s}_{stat}" for s in SCORES for stat in ("mean", "std")]
    columns += ["e03_f1_mean", "e03_f1_max_abs_diff"] + [f"{count}_total" for count in ANSWERED] + ["note", "source"]
    table = table.reindex(columns=columns)
    table.insert(0, "dataset", name)
    return table


# ---------------------------------------------------------------------------- fixture


def format_box(lo, hi) -> str:
    """Interval box as ``[a,b] x [c,d] ...`` with compact numbers."""
    return " × ".join(f"[{a:g},{b:g}]" for a, b in zip(lo, hi))


def format_ids(ids) -> str:
    return "{" + ", ".join(str(int(i)) for i in sorted(ids)) + "}" if len(ids) else "∅"


def markdown_table(rows: list[dict]) -> str:
    """Plain GitHub-markdown table of a list of dicts with the same keys."""
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(str(row[h]) for h in header) + " |" for row in rows]
    return "\n".join(lines)


def candidate_rows(cs: CandidateSet) -> list[dict]:
    """One row per candidate of a fixture: box, evidence, closure and the four notions."""
    masks = notion_masks(cs)
    rows = []
    for i in np.argsort(cs.source_ids, kind="stable"):
        closure = cs.closure_box(i)
        rows.append({
            "source": int(cs.source_ids[i]), "class": cs.labels[i], "candidate box": format_box(cs.lo[i], cs.hi[i]),
            "supporters": format_ids(cs.supporters(i)), "opposers": format_ids(cs.opposers(i)),
            "accepted": "yes" if masks["accepted"][i] else "no",
            "closure box": format_box(closure.lo, closure.hi),
            "closure gaps": "(" + ", ".join(f"{g:g}" for g in cs.closure_gaps[i]) + ")",
            "closed": "yes" if masks["closed"][i] else "no",
            "strict hypothesis": "yes" if masks["strict"][i] else "no",
        })  # fmt: skip
    return rows


ROBOTS = {  # README reference fixture: speed, runtime, payload, depth
    1: ((3, 6, 2, 100), "+"), 2: ((2, 6, 3, 200), "+"), 3: ((3, 6, 3, 200), "+"), 4: ((2, 4, 2, 100), "+"),
    5: ((3, 6, 1, 200), "+"), 6: ((1, 2, 1, 300), "−"), 7: ((2, 6, 1, 100), "−"),
}  # fmt: skip
ROBOT_QUERY = (3, 6, 2, 150)
GAP_X, GAP_Y, GAP_QUERY = ((0.0,), (10.0,), (20.0,)), (1, 1, 0), (5.0,)  # minimal "missed hypothesis" example


def robot_candidates() -> CandidateSet:
    """The seven candidates of robot 8 generated by the production code."""
    ids = np.array(list(ROBOTS))
    context = IntervalContext([ROBOTS[i][0] for i in ids], [ROBOTS[i][1] for i in ids], ids=ids,
                              feature_names=("speed", "runtime", "payload", "depth"))  # fmt: skip
    return generate_candidates(context, ROBOT_QUERY)


def missed_hypothesis() -> tuple[CandidateSet, dict]:
    """One feature: class 1 at 0 and 10, class 0 at 20, query 5.

    Returns the candidates of the query and the evidence of the box [0, 10],
    the meet of the two class-1 objects, computed with the production coverage.
    """
    context = IntervalContext(np.array(GAP_X), np.array(GAP_Y), ids=np.array([1, 2, 3]), feature_names=("x",))
    cs = generate_candidates(context, GAP_QUERY)
    members = np.flatnonzero(context.y == 1)
    lo, hi = context.X[members].min(axis=0), context.X[members].max(axis=0)
    label = np.searchsorted(context.classes, [1])
    tp, fp, _ = context.coverage(lo[None, :], hi[None, :], label, backend="numpy")
    contains = bool(((lo <= np.array(GAP_QUERY)) & (np.array(GAP_QUERY) <= hi)).all())
    return cs, {"lo": lo, "hi": hi, "tp": int(tp[0]), "fp": int(fp[0]), "contains_query": contains}


CLOSEDNESS_TEXT = (
    "Let B = delta(q) meet delta(s) = prod_j [min(q_j, s_j), max(q_j, s_j)] be the box of a candidate of class c and "
    "S the class-c training objects in B (its supporters; the source s is one of them). The closure of B in the "
    "class-c context is the bounding box of S. Every supporter lies in B and s sits at the source corner, so the "
    "closure differs from B only on the query side: B is closed iff for every feature j with q_j != s_j some "
    "supporter g in S has g_j = q_j (a different supporter may serve each feature). Two consequences. (1) If a "
    "class-c training object has exactly the query's description, it lies in every box that contains q, so every "
    "class-c candidate is closed, and every candidate of another class has it as an opposer. (2) Otherwise, each "
    "feature in which the source differs from the query needs a class-c training object inside B that ties with "
    "the query in that feature. With continuous features almost all values are distinct, so ties come almost "
    "only from exact duplicates of the query: closed candidates and strict hypotheses then exist essentially for "
    "test queries that duplicate a training object. With integer features with many ties (transfusion: months "
    "and counts) a query value often occurs in training, and closed candidates do not need duplicates."
)
CORNER_TEXT = (
    "Corner effect: a training object g lies in the box of q and s only if, in every feature, g lies between q_j "
    "and s_j, i.e. on the same side of q as s. A far wrong-class source spans a wide box, but objects of the "
    "query's class near q fall into it only if they sit in the same orthant around q as the source, which in many "
    "dimensions is rare; such a box can therefore stay unfalsified (and be accepted) although it is wide."
)
DUPLICATE_ROWS = (  # (label, section, quantity, group) of the summary table in the fixture
    ("test queries equal to a training object", "query_flags", "duplicate", "queries"),
    ("... of the same class (uses the test label)", "query_flags", "duplicate_same_class", "queries"),
    ("... of the other class (uses the test label)", "query_flags", "duplicate_other_class", "queries"),
    ("share of query feature values that occur in training", "query_flags", "tied_feature_share", "queries"),
    ("queries with every feature value occurring in training", "query_flags", "all_features_tied", "queries"),
    ("share of candidates closed, duplicate queries", "query_group", "share_closed", "duplicate"),
    ("share of candidates closed, non-duplicate queries", "query_group", "share_closed", "non_duplicate"),
    ("queries with a strict hypothesis, among duplicate queries", "query_group", "queries_with_strict", "duplicate"),
    ("queries with a strict hypothesis, among non-duplicate queries", "query_group", "queries_with_strict",
     "non_duplicate"),
    ("queries per split: strict and duplicate", "crosstab_queries", "with_strict", "duplicate"),
    ("queries per split: strict and not duplicate", "crosstab_queries", "with_strict", "non_duplicate"),
    ("queries per split: duplicate and not strict", "crosstab_queries", "without_strict", "duplicate"),
    ("queries per split: closed and not duplicate", "crosstab_queries", "with_closed", "non_duplicate"),
    ("accepted candidates of the true class (share, pooled)", "corner_accepted", "share_of_candidates", "true_class"),
    ("accepted candidates of the wrong class (share, pooled)", "corner_accepted", "share_of_candidates",
     "wrong_class"),
    ("mean relative width, accepted true-class", "corner_accepted", "mean_relative_width", "true_class"),
    ("mean relative width, accepted wrong-class", "corner_accepted", "mean_relative_width", "wrong_class"),
    ("mean relative width, all true-class candidates", "corner_all", "mean_relative_width", "true_class"),
    ("mean relative width, all wrong-class candidates", "corner_all", "mean_relative_width", "wrong_class"),
)  # fmt: skip


def closedness_markdown(duplicates: pd.DataFrame) -> list[str]:
    """Section of the fixture text: when a candidate is closed, with the measured shares of every dataset."""
    names = list(dict.fromkeys(duplicates["dataset"]))
    indexed = duplicates.set_index(["dataset", "section", "quantity", "group"])
    rows = []
    for label, section, quantity, group in DUPLICATE_ROWS:
        row = {"quantity (mean over splits)": label}
        for name in names:
            key = (name, section, quantity, group)
            value = indexed.loc[key, "mean"] if key in indexed.index else np.nan
            row[name] = "n/a" if np.isnan(value) else f"{value:.4g}"
        rows.append(row)
    return ["## When is a candidate closed?", "", CLOSEDNESS_TEXT, "", CORNER_TEXT, "",
            "Measured by experiments/e10_hypotheses.py (results/<dataset>/hypothesis_duplicates.csv; n/a = the "
            "group is empty in every split):", "", markdown_table(rows), "",
            *width_sentences(indexed, names)]  # fmt: skip


def corner_width(indexed: pd.DataFrame, name: str, scope: str, group: str) -> float:
    """Mean over splits of the pooled mean relative width of one corner group (NaN if absent)."""
    key = (name, f"corner_{scope}", "mean_relative_width", group)
    return indexed.loc[key, "mean"] if key in indexed.index else np.nan


def width_sentences(indexed: pd.DataFrame, names: list[str]) -> list[str]:
    """Per dataset: width of accepted wrong-class boxes relative to accepted true-class and all wrong-class ones."""
    lines = []
    for name in names:
        wrong = corner_width(indexed, name, "accepted", "wrong_class")
        to_true = wrong / corner_width(indexed, name, "accepted", "true_class")
        to_all = wrong / corner_width(indexed, name, "all", "wrong_class")
        lines.append(f"* {name}: accepted wrong-class boxes are {to_true:.3g} times as wide as accepted true-class "
                     f"boxes and {to_all:.3g} times as wide as all wrong-class candidates (ratios of the mean "
                     "relative widths above).")  # fmt: skip
    return lines + [""]


def fixture_markdown(duplicates: pd.DataFrame | None = None) -> str:
    """Text of ``results/fixture/candidates_vs_hypotheses.md``; the closedness section needs ``duplicates``."""
    robots = robot_candidates()
    gap, hypothesis = missed_hypothesis()
    n_acc, n_strict = int(robots.accepted(MIN_SUPPORT).sum()), int(robots.strict_hypothesis(MIN_SUPPORT).sum())
    return "\n".join([
        "# Candidates versus strict formal hypotheses (generated by experiments/e10_hypotheses.py)",
        "",
        "Definitions: a candidate is (delta(q) meet delta(s), class of s); accepted = no opposers and at least "
        "two supporters (README rule); closed = the candidate box equals the bounding box (meet) of its "
        "supporters; strict hypothesis covering the query = accepted and closed. Closure gaps: per feature, how "
        "far the query lies beyond the supporter that reaches furthest towards it (0 everywhere iff closed).",
        "",
        f"## README robot fixture, query 8 = {ROBOT_QUERY}",
        "",
        markdown_table(candidate_rows(robots)),
        "",
        f"{len(robots)} candidates, {n_acc} accepted, {n_strict} strict hypotheses covering the query. "
        "The closure of an accepted candidate covers the same supporters and no opposer, so it is a strict "
        "hypothesis of its class, but it covers the query only when the candidate is closed: an accepted "
        "candidate that is not closed is a premise candidate, not a hypothesis about the query.",
        "",
        "## A strict hypothesis the candidate set does not see",
        "",
        f"One feature x. Class 1 at x = 0 (id 1) and x = 10 (id 2), class 0 at x = 20 (id 3), query x = "
        f"{GAP_QUERY[0]:g}.",
        "",
        markdown_table(candidate_rows(gap)),
        "",
        f"No candidate is accepted ({int(gap.accepted(MIN_SUPPORT).sum())} of {len(gap)}). Yet the box "
        f"{format_box(hypothesis['lo'], hypothesis['hi'])}, the meet of the two class-1 objects, is closed in the "
        f"class-1 context, has {hypothesis['tp']} supporters and {hypothesis['fp']} opposers, and "
        f"{'contains' if hypothesis['contains_query'] else 'does not contain'} the query. It is a strict formal "
        "hypothesis of class 1 "
        "covering the query. Single-source candidates never produce it, because each one is the meet of the "
        "query with one object; a group source {1, 2} would. Candidate generation is therefore not a search "
        "over all formal hypotheses, and an empty accepted set does not mean that no hypothesis covers the query.",
        "",
    ] + ([] if duplicates is None else closedness_markdown(duplicates)))  # fmt: skip


# ---------------------------------------------------------------------------- figure

PALETTE = ("#257de0", "#f47230")  # dataviz reference slots 1-2 (light), as in e03
INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"
FIGURE_NOTIONS = ("unfalsified", "accepted", "closed", "strict")
FIGURE_GROUPS = {"true_class": "candidate class = query's true class", "wrong_class": "candidate class = other class"}


def figure_shares(counts: pd.DataFrame) -> None:
    """One panel per dataset: share of candidates per notion, split by whether the candidate's class is right."""
    names = list(dict.fromkeys(counts["dataset"]))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8), sharey=True, squeeze=False)
    x = np.arange(len(FIGURE_NOTIONS))
    width = 0.38
    for ax, name in zip(axes[0], names):
        shares = counts[(counts["dataset"] == name) & (counts["section"] == "share")].set_index(["quantity", "group"])
        for offset, (color, (group, label)) in zip((-width / 2, width / 2), zip(PALETTE, FIGURE_GROUPS.items())):
            mean = np.array([shares.loc[(n, group), "mean"] for n in FIGURE_NOTIONS])
            std = np.array([shares.loc[(n, group), "std"] for n in FIGURE_NOTIONS])
            ax.bar(x + offset, mean, width - 0.04, yerr=std, color=color, label=label, edgecolor="white",
                   linewidth=1, error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})  # fmt: skip
            for xi, value, spread in zip(x + offset, mean, std):
                ax.text(xi, value + spread + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=MUTED,
                        rotation=90)  # fmt: skip
        ax.set_xticks(x, FIGURE_NOTIONS)
        ax.set_ylim(0, 1.15)
        ax.set_title(name, fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("share of a query's candidates\n(mean over test queries and splits)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Candidates by notion: unfalsified (fp = 0), accepted (+ tp ≥ 2), closed, strict = accepted and "
                 "closed (error bar = ±1 std over splits)", y=1.08, fontsize=10)  # fmt: skip
    fig.tight_layout()
    save_figure(fig, "hypotheses_shares")


# ---------------------------------------------------------------------------- driver


def run_dataset(dataset: Dataset, n_splits: int, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """All splits of one dataset (in parallel over splits); returns the counts, duplicates and rules tables."""
    splits = repeated_splits(dataset.y, n_splits=n_splits)
    tasks = (delayed(run_split)(dataset, s, train, test) for s, (train, test) in enumerate(splits))
    parts = []
    for part in Parallel(n_jobs=jobs, return_as="generator")(tasks):
        q = part["quantities"]
        print(
            f"{dataset.name} split {part['split']}: accepted {q[('share', 'accepted', 'all')]:.4f}"
            f" closed {q[('share', 'closed', 'all')]:.4f} strict {q[('share', 'strict', 'all')]:.4f}",
            flush=True,
        )
        parts.append(part)
    parts.sort(key=lambda p: p["split"])
    return counts_table(dataset.name, parts), duplicates_table(dataset.name, parts), rules_table(dataset.name, parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    all_counts = []
    for name in args.datasets:
        counts, duplicates, rules = run_dataset(load_dataset(name), args.splits, n_jobs())
        save_table(counts, dataset_dir(name) / "hypothesis_counts.csv")
        save_table(duplicates, dataset_dir(name) / "hypothesis_duplicates.csv")
        save_table(rules, dataset_dir(name) / "hypothesis_rules.csv")
        all_counts.append(counts)
    figure_shares(pd.concat(all_counts, ignore_index=True))
    saved = [RESULTS / name / "hypothesis_duplicates.csv" for name in DATASET_NAMES]  # all datasets run so far
    duplicates = pd.concat([pd.read_csv(path) for path in saved if path.exists()], ignore_index=True)
    fixture = RESULTS / "fixture" / "candidates_vs_hypotheses.md"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(fixture_markdown(duplicates), encoding="utf-8")


if __name__ == "__main__":
    main()
