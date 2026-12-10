"""Every extension of the good and excellent checklists against the initial version, on the fixed split.

README: "Identify which you ran and compare each claimed improvement with the
initial version on the same split." This script builds that table for split 0
of ``src.data.repeated_splits`` (the fixed split, ``random_state = SEED``).

Initial version (the basic solution, fixed in advance): interval meet, lazy
candidate generation, ranking metrics ``precision`` and ``qw_precision``
(precision x locality), strategy ``shared``, score-weighted vote, k in
``K_VALUES``, ``naive`` coverage backend, no description constraint, no
abstention. Its reference row is ``qw_precision/shared`` at the same k; rows
without a budget (rules without ranking, no pruning, abstention) are compared
with the reference at ``REFERENCE_K`` = 5, the reference of e09 fixed in advance.

Sources of the values, stated per row in ``source``:

* ``read``: split 0 of ``results/<dataset>/lazy_grid_splits.csv`` (e03). The
  split is also recomputed here with ``experiments.e03_lazy_grid.score_test_grid``
  and every value used is asserted equal to the file to 1e-9.
* ``computed``: the core API on split 0. Data-dependent settings are chosen on
  the ``INNER_FOLDS`` inner folds of the training part of split 0 only, with the
  selection rules of the experiment that studies them (imported, so the rules
  are identical): constraint values as in e07 (best pooled inner F1, ties to
  the least restrictive value), m of the own metric as in e11 (ties to the
  pre-fixed m = 2, then the smaller m), the margin threshold as in e09 (best
  answered inner F1 with inner coverage >= 0.9, ties to the smallest
  threshold). The choice and the test result are cross-checked against the
  per-split entries of ``constraints_validated.csv``, ``own_metric_m.csv`` and
  ``abstention_validated.csv`` when those files hold them.
* ``pointer``: the extension is a figure or a document; ``evidence`` names it.

The initial version is computed with all three coverage backends; their labels
must be identical (the script stops otherwise). Milliseconds per query are
not quoted: the Markdown file points to ``results/runtime/backend_timing.csv``.

Outputs
-------
``results/<dataset>/extensions_vs_initial.csv``  one row per (tier, extension, k); deterministic.
``results/<dataset>/extensions_vs_initial.md``   the same table grouped by tier; deterministic.

Run: ``python -m experiments.e12_extensions [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.common import context_for, dataset_dir, n_jobs, save_table
from experiments.e03_lazy_grid import N_DRAWS, score_test_grid
from experiments.e07_constraints import SUPPORTS, WIDTHS, lengths_for, top_features, value_label
from experiments.e09_abstention import choose_threshold, operating_point
from experiments.e11_own_metric import M_FIXED, choose_m, m_labels
from src.candidate_generation import IntervalContext
from src.config import ABSTAIN, INNER_FOLDS, K_VALUES
from src.data import DATASET_NAMES, Dataset, inner_folds, load_dataset, repeated_splits
from src.evaluation import classification_scores
from src.lazy_classifier import evaluate_grid
from src.ranking_metrics import METRIC_NAMES

SPLIT = 0  # the fixed split
INITIAL_METRICS = ("precision", "qw_precision")
REFERENCE_METRIC = "qw_precision"
REFERENCE_K = 5  # budget of the reference for rows without k (e09.REFERENCE, fixed in advance)
BACKENDS = ("naive", "numpy", "bitset")
SCORES = ("f1", "accuracy", "precision", "recall")
COUNTS = ("mean_retained", "mean_generated")
TOL = 1e-9  # cross-check tolerance, relative above 1: tables store 10 significant digits (save_table)
READ_RETRIES = 5  # other experiments may be rewriting their tables while this one runs
INNER = f"chosen on the {INNER_FOLDS} inner folds of the training part of split 0 (pooled F1); test part not used"
FIXED = "none: fixed in advance"
COLUMNS = [
    "tier", "extension", "k", "what", "initial_config",
    *(f"initial_{c}" for c in (*SCORES, *COUNTS)),
    "extended_config", *(f"ext_{c}" for c in (*SCORES, *COUNTS)), "delta_f1",
    "ext_f1_std_draws", "ext_f1_std_splits", "ext_abstention_rate", "ext_f1_answered", "ext_accuracy_answered",
    "chosen_setting", "setting_choice", "source", "evidence",
]  # fmt: skip


# ---------------------------------------------------------------------------- reading other tables


def close(a, b) -> bool:
    """``|a - b| <= TOL * max(1, |b|)`` elementwise for all entries (equality up to the stored precision)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return bool((np.abs(a - b) <= TOL * np.maximum(1.0, np.abs(b))).all())


def read_table(path) -> pd.DataFrame | None:
    """CSV written by another experiment, retried while it is being rewritten; ``None`` if it does not exist."""
    for attempt in range(READ_RETRIES):
        try:
            return pd.read_csv(path)
        except FileNotFoundError:
            return None
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"{path} stayed unreadable after {READ_RETRIES} attempts")


def config_name(metric: str, strategy: str, k: int) -> str:
    """Readable configuration, e.g. ``qw_precision/shared/k=5`` (no k for budget-free strategies)."""
    return f"{metric}/{strategy}" if k == 0 else f"{metric}/{strategy}/k={k}"


def outcome(scores: dict, retained: float, generated: float) -> dict:
    """The six quantities reported for a version: F1, accuracy, precision, recall, retained, generated."""
    return {**{c: float(scores[c]) for c in SCORES}, "mean_retained": float(retained), "mean_generated": generated}


def grid_outcome(table: pd.DataFrame, metric: str, strategy: str, k: int) -> dict:
    """Outcome of one configuration in a split-0 grid table (``lazy_grid_splits.csv`` format)."""
    rows = table[(table["metric"] == metric) & (table["strategy"] == strategy) & (table["k"] == k)]
    if len(rows) != 1:
        raise KeyError(f"{config_name(metric, strategy, k)}: {len(rows)} rows in the split-0 grid")
    row = rows.iloc[0]
    return {c: float(row[c]) for c in (*SCORES, *COUNTS)}


def check_grid(computed: pd.DataFrame, stored: pd.DataFrame) -> None:
    """Assert that the recomputed split-0 grid equals ``lazy_grid_splits.csv`` split 0 to ``TOL``."""
    keys = ["metric", "strategy", "k"]
    values = [*SCORES, *COUNTS]
    merged = computed[keys + values].merge(stored[keys + values], on=keys, suffixes=("", "_file"), validate="1:1")
    if len(merged) != len(computed):
        raise RuntimeError(f"lazy_grid_splits.csv split 0 has {len(merged)} of {len(computed)} configurations")
    for column in values:
        if not close(merged[column], merged[f"{column}_file"]):
            gap = float((merged[column] - merged[f"{column}_file"]).abs().max())
            raise RuntimeError(f"recomputed split 0 differs from lazy_grid_splits.csv in {column} (max gap {gap})")


# ---------------------------------------------------------------------------- computations on split 0


def initial_by_backend(dataset: Dataset, train, test) -> dict:
    """Initial version with every coverage backend; asserts identical labels and returns the naive outcomes.

    Returns ``{(metric, k): outcome}`` for the metrics of the initial version.
    """
    context = context_for(dataset, train)
    results = {
        b: evaluate_grid(context, dataset.X[test], metrics=INITIAL_METRICS, strategies=("shared",), backend=b)
        for b in BACKENDS
    }
    naive = results["naive"]
    for backend, result in results.items():
        if not np.array_equal(result.n_generated, naive.n_generated):
            raise AssertionError(f"{backend} generates other candidates than naive")
        for key in naive.keys:
            if not np.array_equal(result.labels[key], naive.labels[key]):
                raise AssertionError(f"{backend} and naive disagree on {key}")
    y_test = dataset.y[test]
    return {
        (metric, k): outcome(
            classification_scores(y_test, naive.labels[(metric, s, k)]),
            naive.n_retained[(metric, s, k)].mean(), float(naive.n_generated.mean()),
        )
        for metric, s, k in naive.keys
    }  # fmt: skip


def constraint_settings(dataset: Dataset) -> list[tuple[str, object, int, dict]]:
    """``(constraint, value, level, evaluate_grid options)`` ordered from least to most restrictive per constraint.

    ``length`` is the number of features kept (top by ANOVA F on the fit part, e07.top_features).
    """
    d = dataset.X.shape[1]
    out = [("width", w, level, {"max_rel_width": w}) for level, w in enumerate(WIDTHS)]
    out += [("support", s, level, {"min_support": s}) for level, s in enumerate(SUPPORTS)]
    lengths = sorted(lengths_for(dataset.name, d), reverse=True)
    out += [("length", length, level, {"length": length}) for level, length in enumerate(lengths)]
    return out


def constrained_grid(dataset: Dataset, fit_rows, query_rows, options: dict):
    """``evaluate_grid`` of the reference configurations (qw_precision, shared, every k) under one constraint."""
    options = dict(options)
    columns = np.arange(dataset.X.shape[1])
    if "length" in options:
        columns = top_features(dataset.X[fit_rows], dataset.y[fit_rows], options.pop("length"))
    names = tuple(dataset.feature_names[j] for j in columns)
    context = IntervalContext(dataset.X[np.ix_(fit_rows, columns)], dataset.y[fit_rows],
                              ids=dataset.ids[fit_rows], feature_names=names)  # fmt: skip
    queries = dataset.X[np.ix_(query_rows, columns)]
    return evaluate_grid(context, queries, metrics=(REFERENCE_METRIC,), strategies=("shared",), **options)


def constraints(dataset: Dataset, train, test) -> list[dict]:
    """Per constraint and k: value chosen on the inner folds of split 0 and its test outcome."""
    y_train, y_test = dataset.y[train], dataset.y[test]
    settings = constraint_settings(dataset)
    pooled = {}
    for fit, val in inner_folds(y_train):
        for name, value, _, options in settings:
            result = constrained_grid(dataset, train[fit], train[val], options)
            for k in K_VALUES:
                store = pooled.setdefault((name, value, k), np.full(len(train), ABSTAIN, dtype=y_train.dtype))
                store[val] = result.labels[(REFERENCE_METRIC, "shared", k)]
    rows = []
    for constraint in ("width", "support", "length"):
        candidates = [(value, options) for name, value, _, options in settings if name == constraint]
        for k in K_VALUES:
            best, best_f1 = None, -np.inf
            for value, options in candidates:  # least restrictive first: strict improvement needed
                f1 = classification_scores(y_train, pooled[(constraint, value, k)])["f1"]
                if f1 > best_f1:
                    best, best_f1 = (value, options), f1
            result = constrained_grid(dataset, train, test, best[1])
            key = (REFERENCE_METRIC, "shared", k)
            rows.append({
                "constraint": constraint, "k": k, "value": value_label(best[0]), "val_f1": best_f1,
                "outcome": outcome(classification_scores(y_test, result.labels[key]),
                                   result.n_retained[key].mean(), float(result.n_generated.mean())),
            })  # fmt: skip
    return rows


def own_metric_m(dataset: Dataset, train, test, n_generated: np.ndarray) -> list[dict]:
    """Per k: m of ``certainty(m) x proximity`` chosen on the inner folds of split 0 (e11 rule) and its test outcome.

    ``n_generated`` holds the candidates generated per test query; ``shared`` retains ``min(k, n_generated)``.
    """
    y_train, y_test = dataset.y[train], dataset.y[test]
    pooled = {}
    for fit, val in inner_folds(y_train):
        for key, labels in m_labels(context_for(dataset, train[fit]), dataset.X[train[val]]).items():
            pooled.setdefault(key, np.empty(len(train), dtype=y_train.dtype))[val] = labels
    test_labels = m_labels(context_for(dataset, train), dataset.X[test])
    rows = []
    for k in K_VALUES:
        group = pd.DataFrame(
            [{"m": m, "val_f1": classification_scores(y_train, labels)["f1"]}
             for (m, s, kk), labels in pooled.items() if s == "shared" and kk == k]
        )  # fmt: skip
        m = choose_m(group)
        scores = classification_scores(y_test, test_labels[(m, "shared", k)])
        fixed = classification_scores(y_test, test_labels[(M_FIXED, "shared", k)])
        retained = np.minimum(k, n_generated).mean()
        rows.append({"k": k, "m": m, "outcome": outcome(scores, retained, float(n_generated.mean())),
                     "f1_fixed_m": fixed["f1"]})  # fmt: skip
    return rows


def margin_abstention(dataset: Dataset, train, test) -> dict:
    """Margin threshold at k = REFERENCE_K chosen on the inner folds of split 0 (e09 rule) and its test outcome."""
    key = (REFERENCE_METRIC, "shared", REFERENCE_K)
    y_train, y_test = dataset.y[train], dataset.y[test]
    labels, margins = np.empty(len(train), dtype=y_train.dtype), np.empty(len(train))
    for fit, val in inner_folds(y_train):
        result = evaluate_grid(context_for(dataset, train[fit]), dataset.X[train[val]], metrics=(REFERENCE_METRIC,),
                               strategies=("shared",), ks=(REFERENCE_K,))  # fmt: skip
        labels[val], margins[val] = result.labels[key], result.margins[key]
    chosen = choose_threshold(y_train, labels, margins)
    result = evaluate_grid(context_for(dataset, train), dataset.X[test], metrics=(REFERENCE_METRIC,),
                           strategies=("shared",), ks=(REFERENCE_K,))  # fmt: skip
    point = operating_point(y_test, result.labels[key], result.margins[key], chosen["threshold"])
    return {
        "threshold": chosen["threshold"], "val_coverage": chosen["val_coverage"], "point": point,
        "outcome": outcome(point, result.n_retained[key].mean(), float(result.n_generated.mean())),
    }  # fmt: skip


def compute(dataset: Dataset, part: str) -> tuple[str, str, object]:
    """One unit of parallel work on split 0: ``part`` is "backends", "grid", "constraints", "own" or "abstention"."""
    train, test = repeated_splits(dataset.y)[SPLIT]
    if part == "backends":
        value = initial_by_backend(dataset, train, test)
    elif part == "grid":
        value = score_test_grid(dataset, SPLIT, train, test, N_DRAWS)[0]
    elif part == "constraints":
        value = constraints(dataset, train, test)
    elif part == "own":
        generated = evaluate_grid(context_for(dataset, train), dataset.X[test], metrics=("graded_hypothesis",),
                                  strategies=("shared",), ks=(1,)).n_generated  # fmt: skip
        value = own_metric_m(dataset, train, test, generated)
    else:
        value = margin_abstention(dataset, train, test)
    return dataset.name, part, value


PARTS = ("backends", "grid", "constraints", "own", "abstention")


# ---------------------------------------------------------------------------- cross-checks with other tables


def check_constraints(name: str, rows: list[dict]) -> str:
    """Compare chosen values and test F1 with split 0 of ``constraints_validated.csv``; returns a note."""
    table = read_table(dataset_dir(name) / "constraints_validated.csv")
    if table is None:
        return "constraints_validated.csv absent: not cross-checked"
    table = table[(table["split"] == SPLIT) & (table["metric"] == REFERENCE_METRIC) & (table["strategy"] == "shared")]
    for row in rows:
        match = table[(table["constraint"] == row["constraint"]) & (table["k"] == row["k"])]
        if len(match) != 1:
            missing = f"{row['constraint']} k={row['k']}"
            return f"constraints_validated.csv has no split-0 row for {missing}: not cross-checked"
        stored = match.iloc[0]
        if str(stored["chosen_value"]) != row["value"] or not close(row["outcome"]["f1"], stored["test_f1_chosen"]):
            raise RuntimeError(f"{name} {row['constraint']} k={row['k']}: choice or test F1 differs from e07")
    return "choice and test F1 equal to constraints_validated.csv split 0"


def check_own_metric(name: str, rows: list[dict], grid: pd.DataFrame) -> str:
    """Compare m = 2 with ``graded_hypothesis`` of the grid and the chosen m with ``own_metric_m.csv`` split 0."""
    for row in rows:
        reference = grid_outcome(grid, "graded_hypothesis", "shared", row["k"])["f1"]
        if not close(row["f1_fixed_m"], reference):
            raise RuntimeError(f"{name} k={row['k']}: m = {M_FIXED} does not reproduce graded_hypothesis")
    table = read_table(dataset_dir(name) / "own_metric_m.csv")
    if table is None or "chosen_per_split" not in table:
        return "own_metric_m.csv absent: chosen m not cross-checked"
    table = table[(table["strategy"] == "shared") & (table["m"].astype(str) == "validated")]
    for row in rows:
        match = table[table["k"] == row["k"]]
        choices = dict(item.split(":") for item in str(match.iloc[0]["chosen_per_split"]).split()) if len(match) else {}
        if str(SPLIT) not in choices:
            return "own_metric_m.csv lists no split-0 choice: chosen m not cross-checked"
        if int(choices[str(SPLIT)]) != row["m"]:
            raise RuntimeError(f"{name} k={row['k']}: chosen m {row['m']} differs from own_metric_m.csv")
    return "chosen m equal to own_metric_m.csv split 0; m = 2 equal to graded_hypothesis of lazy_grid_splits.csv"


def check_abstention(name: str, chosen: dict) -> str:
    """Compare the threshold with the split-0 entry of ``abstention_validated.csv``."""
    table = read_table(dataset_dir(name) / "abstention_validated.csv")
    if table is None or "thresholds" not in table:
        return "abstention_validated.csv has no per-split thresholds: not cross-checked"
    match = table[(table["metric"] == REFERENCE_METRIC) & (table["strategy"] == "shared")
                  & (table["k"] == REFERENCE_K) & (table["criterion"] == "margin")]  # fmt: skip
    if len(match) != 1:
        return "abstention_validated.csv has no margin row at k = 5: not cross-checked"
    stored = float(str(match.iloc[0]["thresholds"]).split(";")[SPLIT])
    if not close(chosen["threshold"], stored):
        raise RuntimeError(f"{name}: margin threshold {chosen['threshold']} differs from e09 ({stored})")
    return "threshold equal to abstention_validated.csv split 0 (thresholds column)"


# ---------------------------------------------------------------------------- rows


def row(tier, extension, k, what, initial: dict, extended: str, ext: dict | None, choice, source, evidence,
        **extra) -> dict:  # fmt: skip
    """One table row; ``initial`` holds the reference config name and outcome, ``ext`` the extended outcome."""
    out = {"tier": tier, "extension": extension, "k": k, "what": what, "initial_config": initial["config"]}
    out.update({f"initial_{c}": initial[c] for c in (*SCORES, *COUNTS)})
    out["extended_config"] = extended
    out.update({f"ext_{c}": (ext[c] if ext else np.nan) for c in (*SCORES, *COUNTS)})
    out["delta_f1"] = ext["f1"] - initial["f1"] if ext else np.nan
    out.update({"setting_choice": choice, "source": source, "evidence": evidence, **extra})
    return out


def build_rows(name: str, parts: dict, stored: pd.DataFrame) -> list[dict]:
    """All rows of one dataset from the split-0 computations and the stored grid."""
    grid = parts["grid"]
    check_grid(grid, stored[stored["split"] == SPLIT])
    initial = {}
    for (metric, k), values in parts["backends"].items():
        reference = grid_outcome(grid, metric, "shared", k)
        if not all(close(values[c], reference[c]) for c in reference):
            raise RuntimeError(f"{name}: naive initial version differs from lazy_grid_splits.csv at {metric} k={k}")
        if metric == REFERENCE_METRIC:
            initial[k] = {"config": config_name(metric, "shared", k), **values}
    out = f"results/{name}"
    grid_file = f"{out}/lazy_grid_splits.csv"
    read = "read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)"
    rows = []

    def strategy_rows(tier, extension, strategy, what, extra=None):
        """One row per k for a strategy of the reference metric; ``extra`` maps k to optional columns."""
        for k in K_VALUES:
            ext = grid_outcome(grid, REFERENCE_METRIC, strategy, k)
            rows.append(row(tier, extension, k, what, initial[k], config_name(REFERENCE_METRIC, strategy, k), ext,
                            FIXED, read, grid_file, **(extra or {}).get(k, {})))  # fmt: skip

    # good tier
    strategy_rows("good", "per-class pools", "per_class", "top-k of every class (up to 2k candidates)")
    strategy_rows("good", "per-class pools", "per_class_split", "budget k split evenly between classes")
    draws = grid[grid["strategy"] == "random"].set_index(["metric", "k"])["f1_std_draws"]
    strategy_rows("good", "random top-k pruning", "random", f"k candidates drawn at random, mean of {N_DRAWS} draws",
                  {k: {"ext_f1_std_draws": float(draws[(REFERENCE_METRIC, k)])} for k in K_VALUES})  # fmt: skip
    for metric in METRIC_NAMES:
        for k in K_VALUES:
            what = "ranking metric of the initial version" if metric in INITIAL_METRICS else "additional ranking metric"
            rows.append(row("good", "more than five ranking metrics", k, what, initial[k],
                            config_name(metric, "shared", k), grid_outcome(grid, metric, "shared", k), FIXED, read,
                            grid_file))  # fmt: skip
    splits = stored[(stored["metric"] == REFERENCE_METRIC) & (stored["strategy"] == "shared")]
    for k in K_VALUES:
        per_split = splits[splits["k"] == k]
        ext = {c: float(per_split[c].mean()) for c in (*SCORES, *COUNTS)}
        rows.append(row("good", "repetition over splits", k, f"same configuration, mean over {len(per_split)} splits",
                        initial[k], f"{initial[k]['config']}, mean of {len(per_split)} splits", ext, FIXED,
                        f"read: lazy_grid_splits.csv splits 0-{per_split['split'].max()}", grid_file,
                        ext_f1_std_splits=float(per_split["f1"].std(ddof=1))))  # fmt: skip
    pointers = (
        ("F1 versus k figures", "test F1 against k per metric and per strategy",
         f"reports/figures/lazy_{name}_f1_vs_k_metrics.png; reports/figures/lazy_{name}_f1_vs_k_strategies.png"),
        ("worked explanations", "retained candidates of selected test objects explained",
         f"{out}/explanations.md" if name == "banknote" else f"{out}/explanation_examples.md"),
        ("compactness comparison", "explanation size against decision tree, kNN, random forest",
         f"{out}/compactness.csv; {out}/tradeoff.csv; reports/figures/tradeoff_{name}.png"),
    )  # fmt: skip
    rows += [_pointer("good", extension, what, initial, evidence) for extension, what, evidence in pointers]

    # excellent tier
    others = ", ".join(n for n in DATASET_NAMES if n != name)
    rows.append(_pointer("excellent", "other datasets", f"same code on {others}", initial,
                         "; ".join(f"results/{n}/extensions_vs_initial.md" for n in DATASET_NAMES if n != name)))
    for k in K_VALUES:
        ext = grid_outcome(grid, REFERENCE_METRIC, "shared", k)
        rows.append(row("excellent", "faster coverage", k, "bitset coverage index; labels identical to naive and numpy",
                        initial[k], f"{initial[k]['config']}, bitset backend", ext, FIXED,
                        "computed: naive, numpy, bitset on split 0, labels asserted identical",
                        f"{out}/backend_agreement.csv; results/runtime/backend_timing.csv"))  # fmt: skip
    note = check_constraints(name, parts["constraints"])
    what = {"width": "maximum relative box width", "support": "minimum number of supporters",
            "length": "number of features (top by ANOVA F on the fit part)"}  # fmt: skip
    for item in parts["constraints"]:
        k, constraint = item["k"], item["constraint"]
        rows.append(row("excellent", "description-size constraint", k, f"{constraint}: {what[constraint]}",
                        initial[k], f"{initial[k]['config']}, {constraint} = {item['value']}", item["outcome"],
                        f"{INNER}; ties to the least restrictive value", f"computed; {note}",
                        f"{out}/constraints_validated.csv", chosen_setting=f"{constraint} = {item['value']}"))
    note = check_own_metric(name, parts["own"], grid)
    for k in K_VALUES:
        rows.append(row("excellent", "own metric", k, "graded_hypothesis = certainty(m = 2) x proximity, m fixed",
                        initial[k], config_name("graded_hypothesis", "shared", k),
                        grid_outcome(grid, "graded_hypothesis", "shared", k), FIXED, read, grid_file,
                        chosen_setting="m = 2"))  # fmt: skip
    for item in parts["own"]:
        k = item["k"]
        rows.append(row("excellent", "own metric", k, "certainty(m) x proximity, m validated", initial[k],
                        f"graded_hypothesis(m = {item['m']})/shared/k={k}", item["outcome"],
                        f"{INNER}; ties to m = 2, then the smaller m", f"computed; {note}",
                        f"{out}/own_metric_m.csv",
                        chosen_setting=f"m = {item['m']}"))  # fmt: skip
    chosen = parts["abstention"]
    point = chosen["point"]
    rows.append(row("excellent", "abstention", REFERENCE_K, "abstain when the vote margin is below the threshold",
                    initial[REFERENCE_K], f"{initial[REFERENCE_K]['config']}, margin >= {chosen['threshold']:g}",
                    chosen["outcome"], f"{INNER}; best answered F1 at inner coverage >= 0.9, ties to the smaller",
                    f"computed; {check_abstention(name, chosen)}", f"{out}/abstention_validated.csv",
                    chosen_setting=f"margin threshold = {chosen['threshold']:g}",
                    ext_abstention_rate=point["abstention_rate"], ext_f1_answered=point["f1_answered"],
                    ext_accuracy_answered=point["accuracy_answered"]))  # fmt: skip
    strategy_rows("excellent", "two-stage selection", "two_stage", "20 most local per class, then top-k by the metric")
    strategy_rows("excellent", "class-normalised ranking", "class_normalized", "scores standardised inside each class")
    reference = initial[REFERENCE_K]
    unranked = (
        (REFERENCE_METRIC, "all", "no pruning: every candidate votes (mean score per class)"),
        ("-", "classical_rule", "classical lazy rule: a class wins only if it alone has accepted candidates"),
        ("-", "accepted_share", "accepted-share vote: larger share of accepted candidates wins"),
    )
    for metric, strategy, what in unranked:
        ext = grid_outcome(grid, metric, strategy, 0)
        stats = stored[(stored["split"] == SPLIT) & (stored["metric"] == metric) & (stored["strategy"] == strategy)]
        abstention = float(stats["abstention_rate"].iloc[0])
        rows.append(row("excellent", "unranked reference", 0, what, reference,
                        strategy if metric == "-" else config_name(metric, strategy, 0), ext, FIXED, read, grid_file,
                        ext_abstention_rate=abstention))  # fmt: skip
    rows.append(_pointer("excellent", "ranking stability", "agreement of rankings and top-k sets across splits",
                         initial, f"{out}/stability_summary.csv; {out}/stability_topk.csv"))
    return rows


def _pointer(tier: str, extension: str, what: str, initial: dict, evidence: str) -> dict:
    """Row of an extension shown by a figure or document; the initial reference is the k = REFERENCE_K row."""
    reference = initial[REFERENCE_K]
    return row(tier, extension, 0, what, reference, "-", None, FIXED, "pointer", evidence)


def assemble(name: str, parts: dict) -> pd.DataFrame:
    """The table of one dataset in the column order of ``COLUMNS``."""
    stored = read_table(dataset_dir(name) / "lazy_grid_splits.csv")
    if stored is None:
        raise FileNotFoundError(f"results/{name}/lazy_grid_splits.csv is missing; run experiments.e03_lazy_grid")
    table = pd.DataFrame(build_rows(name, parts, stored))
    return table.reindex(columns=COLUMNS)


# ---------------------------------------------------------------------------- Markdown rendering

MD_COLUMNS = {
    "k": "k", "extended_config": "extended version", "initial_f1": "initial F1", "ext_f1": "F1",
    "delta_f1": "ΔF1", "ext_accuracy": "accuracy", "ext_precision": "precision", "ext_recall": "recall",
    "ext_mean_retained": "retained", "ext_mean_generated": "generated", "extra": "extra",
}  # fmt: skip
MD_FORMATS = ("g", "", ".4f", ".4f", "+.4f", ".4f", ".4f", ".4f", ".2f", ".2f", "")
NOTES = (("what", "What"), ("setting_choice", "Setting chosen"), ("source", "Source"), ("evidence", "Evidence"))


def extra_text(record: pd.Series) -> str:
    """Short text of the optional columns that a row fills."""
    parts = []
    if pd.notna(record["ext_f1_std_draws"]):
        parts.append(f"F1 std over draws {record['ext_f1_std_draws']:.4f}")
    if pd.notna(record["ext_f1_std_splits"]):
        parts.append(f"F1 std over splits {record['ext_f1_std_splits']:.4f}")
    if pd.notna(record["ext_abstention_rate"]):
        parts.append(f"abstention rate {record['ext_abstention_rate']:.4f}")
    if pd.notna(record["ext_f1_answered"]):
        parts.append(f"F1 answered {record['ext_f1_answered']:.4f}, accuracy answered "
                     f"{record['ext_accuracy_answered']:.4f}")  # fmt: skip
    if isinstance(record["chosen_setting"], str):
        parts.append(f"chosen {record['chosen_setting']}")
    return "; ".join(parts)


def extension_notes(part: pd.DataFrame) -> list[str]:
    """Bullet lines with the distinct descriptions, setting rules, sources and evidence of one extension."""
    lines = []
    for column, label in NOTES:
        values = list(dict.fromkeys(part[column].astype(str)))
        lines.append(f"- {label}: " + "; ".join(f"`{v}`" if column == "evidence" else v for v in values))
    return lines


def timing_note(name: str) -> str:
    """Pointer to the wall-clock timings; no numbers, so that the Markdown file is deterministic."""
    return (f"milliseconds per query of each coverage backend on {name} are in "
            "`results/runtime/backend_timing.csv` (wall clock; they change from run to run, so they are not "
            "quoted in this file).")  # fmt: skip


def markdown(name: str, table: pd.DataFrame, n_test: int, n_train: int) -> str:
    """Readable rendering of the table grouped by tier."""
    refs = table.drop_duplicates("initial_config")
    ref_lines = "\n".join(
        f"| {r.initial_config} | {r.initial_f1:.4f} | {r.initial_accuracy:.4f} | {r.initial_precision:.4f} | "
        f"{r.initial_recall:.4f} | {r.initial_mean_retained:g} | {r.initial_mean_generated:g} |"
        for r in refs.sort_values("initial_mean_retained").itertuples()
    )
    lines = [
        f"# Extensions against the initial version: {name}, fixed split",
        "",
        f"Fixed split: split 0 of `src.data.repeated_splits` (stratified, `random_state = 42`, "
        f"{n_train} training and {n_test} test objects). Every number below is a test score on this split unless "
        "a row says otherwise; data-dependent settings were chosen on the 5 inner folds of its training part.",
        "",
        "**Initial version** (fixed in advance): interval meet, lazy candidate generation, ranking metrics "
        "`precision` and `qw_precision` (precision x locality), strategy `shared`, score-weighted vote, "
        "k in (1, 3, 5, 10), naive coverage backend, no description constraint, no abstention. "
        "Reference row for every comparison: `qw_precision/shared` at the same k; rows without a budget "
        f"(pointers, abstention, unranked references; k = 0 in the tables) use k = {REFERENCE_K}.",
        "",
        "| initial reference | F1 | accuracy | precision | recall | retained | generated |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ref_lines,
        "",
        "ΔF1 = F1 of the extended version minus F1 of the initial reference. `retained` and `generated` are mean "
        "candidates per test query (accepted candidates for the two rules). Abstained objects count as errors in "
        "F1 and accuracy. `source` says whether "
        "the value was read from an existing table (and recomputed) or computed here. Full precision: "
        f"`results/{name}/extensions_vs_initial.csv`.",
    ]
    view = table.assign(extra=table.apply(extra_text, axis=1))
    for tier in ("good", "excellent"):
        lines += ["", f"## {tier.capitalize()} tier"]
        for extension, part in view[view["tier"] == tier].groupby("extension", sort=False):
            lines += ["", f"### {extension}", ""] + extension_notes(part)
            if extension == "faster coverage":
                lines += [f"- Timing: {timing_note(name)}"]
            if part["source"].iloc[0] != "pointer":
                body = part[list(MD_COLUMNS)].rename(columns=MD_COLUMNS)
                lines += ["", body.to_markdown(index=False, floatfmt=MD_FORMATS)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- driver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    datasets = {name: load_dataset(name) for name in args.datasets}
    tasks = (delayed(compute)(datasets[name], part) for name in args.datasets for part in PARTS)
    parts: dict = {}
    for name, part, value in Parallel(n_jobs=n_jobs(), return_as="generator")(tasks):
        print(f"{name}: {part} done", flush=True)
        parts.setdefault(name, {})[part] = value
    for name, dataset in datasets.items():
        table = assemble(name, parts[name])
        out = dataset_dir(name)
        save_table(table, out / "extensions_vs_initial.csv")
        train, test = repeated_splits(dataset.y)[SPLIT]
        (out / "extensions_vs_initial.md").write_text(markdown(name, table, len(test), len(train)), encoding="utf-8")
        ref = table[(table["extension"] == "per-class pools")].drop_duplicates("k")
        f1s = ", ".join(f"k={r.k} F1 {r.initial_f1:.4f}" for r in ref.itertuples())
        print(f"{name}: {len(table)} rows -> {out}/extensions_vs_initial.csv; initial {f1s}", flush=True)


if __name__ == "__main__":
    main()
