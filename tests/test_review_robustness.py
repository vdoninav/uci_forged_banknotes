"""Adversarial review of method edge cases, determinism, data handling, leakage, and scoring.

Every test states the behaviour required by README.md, by a module docstring, or by first principles.
A failing test here documents a defect in ``src/`` or ``tools/``; it is not weakened to pass.
"""
import hashlib
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import src.data as data
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import ABSTAIN, SEED, rng
from src.evaluation import classification_scores, grid_scores, summarize
from src.lazy_classifier import RULES, LazyTopKClassifier, evaluate_grid
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import STRATEGIES, AbstentionRule, Ranking

ROOT = Path(__file__).resolve().parent.parent
GRID_STRATEGIES = tuple(s for s in STRATEGIES if s != "all")


def toy(seed=0, n=60, d=3, n_classes=2):
    """Overlapping classes on a coarse grid; rows 0..4 duplicate rows 10..14 (same label, other ids)."""
    r = np.random.default_rng(seed)
    y = r.integers(0, n_classes, size=n)
    X = np.round(r.normal(size=(n, d)) + y[:, None] * 0.8, 1)
    X[:5], y[:5] = X[10:15], y[10:15]
    return X, y


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    """All three datasets, loaded without rewriting data/processed (redirected to a temp dir)."""
    original = data.PROCESSED_DIR
    data.PROCESSED_DIR = tmp_path_factory.mktemp("processed")
    try:
        return {name: data.load_dataset(name) for name in data.DATASET_NAMES}
    finally:
        data.PROCESSED_DIR = original


# ------------------------------------------------------------------ classifier API edge cases


def test_k_larger_than_candidate_count_keeps_every_candidate():
    X, y = toy()
    X, y = X[5:13], y[5:13]
    for strategy in ("shared", "per_class", "per_class_split", "class_normalized", "two_stage", "random"):
        prediction = LazyTopKClassifier("precision", strategy, 1000).fit(X, y).predict_one(X[0] + 0.05)
        assert prediction.n_retained == prediction.n_generated, strategy
        assert prediction.label in set(y.tolist())


@pytest.mark.parametrize("metric", METRIC_NAMES)
def test_single_class_training_set_predicts_that_class(metric):
    """With one class there is nothing to decide: every metric must return it, not crash."""
    X, _ = toy()
    y = np.full(len(X), 7)
    prediction = LazyTopKClassifier(metric, "shared", 3).fit(X, y).predict(X[:4] + 0.05)
    assert (prediction == 7).all()


@pytest.mark.parametrize("metric", METRIC_NAMES)
def test_single_training_object(metric):
    X, y = toy()
    clf = LazyTopKClassifier(metric, "shared", 3).fit(X[:1], y[:1])
    assert (clf.predict(X[:3] + 0.3) == y[0]).all()


def test_three_classes_with_string_labels():
    X, y = toy(n=90, n_classes=3)
    labels = np.array(["red", "green", "blue"])[y]
    for strategy in STRATEGIES:
        clf = LazyTopKClassifier("laplace", strategy, 2).fit(X, labels)
        prediction = clf.predict(X[:10] + 0.05)
        assert set(prediction.tolist()) <= {"red", "green", "blue"}, strategy
    per_class = LazyTopKClassifier("laplace", "per_class", 2).fit(X, labels).predict_one(X[0] + 0.05)
    assert per_class.n_retained == 6 and set(per_class.class_weights) == {"red", "green", "blue"}
    split = LazyTopKClassifier("laplace", "per_class_split", 3).fit(X, labels).predict_one(X[0] + 0.05)
    assert sorted(split.candidates.labels[split.retained].tolist()) == ["blue", "green", "red"]


def test_abstention_marker_is_recognisable_with_string_labels():
    """``predict`` documents that ``config.ABSTAIN`` marks abstentions; that must hold for any label type."""
    X, y = toy(n=90)
    labels = np.array(["neg", "pos"])[y]
    clf = LazyTopKClassifier("precision", "shared", 5, vote="count", abstention=AbstentionRule(min_margin=0.7))
    clf.fit(X, labels)
    queries = X[20:50] + 0.05
    abstained = np.array([clf.predict_one(q, query_key=i).abstained for i, q in enumerate(queries)])
    assert abstained.any() and not abstained.all()  # the case under test: some, not all, abstain
    assert np.array_equal(clf.predict(queries) == ABSTAIN, abstained)


def test_a_class_labelled_like_the_abstention_marker_is_rejected():
    """Labels in {-1, +1} are common; a class equal to ``ABSTAIN`` could not be told apart from an abstention."""
    X, y = toy(n=80)
    labels = np.where(y == 1, 1, -1)
    with pytest.raises(ValueError, match="reserved for abstentions"):
        LazyTopKClassifier("qw_precision", "shared", 3).fit(X, labels)
    with pytest.raises(ValueError, match="reserved for abstentions"):
        evaluate_grid(IntervalContext(X, labels), X[:3] + 0.05, metrics=("precision",), strategies=("shared",))


def test_grid_rule_labels_mark_unclassified_objects_with_string_labels():
    X, y = toy(n=60)
    labels = np.array(["a", "b"])[y]
    queries = X[:5] + 0.05
    result = evaluate_grid(  # min support above n: no candidate is accepted, every object stays unclassified
        IntervalContext(X, labels), queries, metrics=("precision",), strategies=("shared",), ks=(1,),
        rule_min_support=10_000,
    )
    assert (result.accepted_per_class == 0).all()
    for rule in RULES:
        assert (result.rule_labels[rule] == ABSTAIN).all(), result.rule_labels[rule]


def test_integer_and_float_inputs_give_identical_predictions():
    X, y = toy()
    X_int = np.round(X * 10).astype(np.int64)
    queries = X_int[:15] + 1
    for metric in METRIC_NAMES:
        a = LazyTopKClassifier(metric, "shared", 3).fit(X_int, y).predict(queries)
        b = LazyTopKClassifier(metric, "shared", 3).fit(X_int.astype(np.float64), y).predict(queries.astype(float))
        assert np.array_equal(a, b), metric


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_rejected_clearly(bad):
    X, y = toy()
    clf = LazyTopKClassifier().fit(X, y)
    query = X[0].copy()
    query[1] = bad
    with pytest.raises(ValueError, match="missing or infinite"):
        clf.predict(query[None, :])
    with pytest.raises(ValueError, match="missing or infinite"):
        clf.predict_one(query)
    X_bad = X.copy()
    X_bad[3, 0] = bad
    with pytest.raises(ValueError, match="missing or infinite"):
        LazyTopKClassifier().fit(X_bad, y)


def test_wrong_query_shape_is_rejected():
    X, y = toy()
    clf = LazyTopKClassifier().fit(X, y)
    with pytest.raises(ValueError):
        clf.predict_one(X[0, :2])
    with pytest.raises(RuntimeError):
        LazyTopKClassifier().predict_one(X[0])


def test_predict_on_an_empty_array():
    X, y = toy()
    assert LazyTopKClassifier().fit(X, y).predict(np.empty((0, 3))).shape == (0,)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_eligible_candidate_falls_back_to_the_prior_or_abstains(strategy):
    """Documented in ``vote``: no retained candidate -> larger-prior class, or abstention if a rule is set."""
    X, y = toy()
    majority = np.bincount(y).argmax()
    empty_settings = ({"min_support": 10_000}, {"max_rel_width": 1e-12})
    for settings in empty_settings:
        prediction = LazyTopKClassifier("qw_precision", strategy, 3, **settings).fit(X, y).predict_one(X[0] + 0.05)
        assert prediction.n_retained == 0
        assert prediction.label == majority and prediction.reason == "fallback-prior" and not prediction.abstained
        rule = AbstentionRule(min_score=0.0)
        guarded = LazyTopKClassifier("qw_precision", strategy, 3, abstention=rule, **settings).fit(X, y)
        prediction = guarded.predict_one(X[0] + 0.05)
        assert prediction.abstained and prediction.reason == "no-candidates" and prediction.label is None


def test_abstention_rules_follow_their_definitions():
    X, y = toy(n=90)
    queries = X[20:60] + 0.05
    for rule_kwargs, reason in (({"min_score": 0.9}, "weak"), ({"min_margin": 0.5}, "contradictory")):
        plain = LazyTopKClassifier("qw_precision", "shared", 5).fit(X, y)
        guarded = LazyTopKClassifier("qw_precision", "shared", 5, abstention=AbstentionRule(**rule_kwargs)).fit(X, y)
        for i, q in enumerate(queries):
            p, g = plain.predict_one(q, i), guarded.predict_one(q, i)
            if "min_score" in rule_kwargs:
                expected = p.decision_scores[p.retained].max() < rule_kwargs["min_score"]
            else:
                expected = p.margin < rule_kwargs["min_margin"]
            assert g.abstained == expected and (g.reason == reason) == expected
            if not expected:
                assert g.label == p.label


def test_source_is_always_a_supporter_and_counts_add_up():
    X, y = toy(n=80)
    context = IntervalContext(X, y)
    for q in X[:10] + 0.05:
        cs = generate_candidates(context, q)
        assert (cs.tp >= 1).all()
        assert np.all(cs.tp + cs.fp + cs.fn + cs.tn == context.n)
        for i in range(len(cs)):
            assert cs.source_ids[i] in cs.supporters(i)


def test_closed_flag_equals_box_equals_supporter_bounding_box():
    X, y = toy(n=80)
    context = IntervalContext(X, y)
    for q in X[:8] + 0.05:
        cs = generate_candidates(context, q)
        for i in range(len(cs)):
            closure = cs.closure_box(i)
            same = np.allclose(closure.lo, cs.lo[i]) and np.allclose(closure.hi, cs.hi[i])
            assert bool(cs.closed[i]) == same


# ------------------------------------------------------------------ determinism


def _permuted_classifiers(metric, strategy, k):
    X, y = toy(n=80)
    ids = np.arange(100, 180)
    perm = np.random.default_rng(11).permutation(len(y))
    a = LazyTopKClassifier(metric, strategy, k).fit(X, y, ids=ids)
    b = LazyTopKClassifier(metric, strategy, k).fit(X[perm], y[perm], ids=ids[perm])
    return X, a, b


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_retained_candidates_do_not_depend_on_training_row_order(strategy):
    """Ranking docstring: results never depend on the order of the training rows, explanations included.

    The toy data contains duplicate rows with the same label and different identifiers, so the default
    deduplication is exercised.
    """
    for metric in METRIC_NAMES:
        X, a, b = _permuted_classifiers(metric, strategy, 3)
        for i, q in enumerate(np.vstack([X[:12], X[:12] + 0.05])):
            pa, pb = a.predict_one(q, i), b.predict_one(q, i)
            assert pa.label == pb.label, (metric, i)
            ra = pa.candidates.source_ids[pa.retained].tolist()
            rb = pb.candidates.source_ids[pb.retained].tolist()
            assert ra == rb, (metric, i)


def test_grid_labels_do_not_depend_on_training_row_order():
    X, y = toy(n=80)
    ids = np.arange(len(y))
    perm = np.random.default_rng(5).permutation(len(y))
    queries = np.vstack([X[:15], X[:15] + 0.05])
    a = evaluate_grid(IntervalContext(X, y, ids=ids), queries, min_support=2)
    b = evaluate_grid(IntervalContext(X[perm], y[perm], ids=ids[perm]), queries, min_support=2)
    for key in a.keys:
        assert np.array_equal(a.labels[key], b.labels[key]), key
        assert np.array_equal(a.n_retained[key], b.n_retained[key]), key
    for rule in RULES:
        assert np.array_equal(a.rule_labels[rule], b.rule_labels[rule]), rule
    assert np.array_equal(a.accepted_per_class, b.accepted_per_class)


def test_random_strategy_draw_depends_only_on_seed_query_and_k():
    """``evaluate_grid`` docstring: the random draw for (query, k) is the same for every metric."""
    X, y = toy(n=80)
    context = IntervalContext(X, y)
    cs = generate_candidates(context, X[0] + 0.05)
    drawn = set()
    for metric in METRIC_NAMES:
        retained, _, _ = Ranking(cs, score(cs, metric)).decide("random", 5, rng=rng(SEED, 0, 5))
        drawn.add(tuple(sorted(cs.source_ids[retained].tolist())))
    assert len(drawn) == 1


def test_random_strategy_is_reproducible_and_seed_sensitive():
    X, y = toy(n=80)
    q = X[0] + 0.05
    first = LazyTopKClassifier("precision", "random", 5, seed=1).fit(X, y).predict_one(q, query_key=3)
    again = LazyTopKClassifier("precision", "random", 5, seed=1).fit(X, y).predict_one(q, query_key=3)
    other = [LazyTopKClassifier("precision", "random", 5, seed=s).fit(X, y).predict_one(q, 3) for s in range(2, 8)]
    assert np.array_equal(first.retained, again.retained)
    assert any(not np.array_equal(first.retained, o.retained) for o in other)


def test_identical_results_in_two_fresh_processes(tmp_path):
    script = textwrap.dedent(
        """
        import hashlib, numpy as np, src.data as data
        from pathlib import Path
        data.PROCESSED_DIR = Path(r"{tmp}")
        from src.candidate_generation import IntervalContext
        from src.lazy_classifier import evaluate_grid
        ds = data.load_dataset("banknote")
        train, test = data.fixed_split(ds.y)
        result = evaluate_grid(IntervalContext(ds.X[train], ds.y[train], ids=ds.ids[train]), ds.X[test][:40])
        h = hashlib.sha256()
        for key in result.keys:
            h.update(repr(key).encode()); h.update(result.labels[key].tobytes())
            h.update(result.margins[key].tobytes()); h.update(result.n_retained[key].tobytes())
        for rule in sorted(result.rule_labels):
            h.update(result.rule_labels[rule].tobytes())
        print(h.hexdigest())
        """
    ).format(tmp=tmp_path)
    runs = [
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        for _ in range(2)
    ]
    assert runs[0] == runs[1] and len(runs[0].strip()) == 64


# ------------------------------------------------------------------ leakage


def test_queries_are_classified_independently_of_each_other():
    """Nothing computed from the test set may influence a prediction: one query alone == the same query in a batch."""
    X, y = toy(n=80)
    queries = np.vstack([X[:10] + 0.05, X[:5] * 100.0])  # far-out queries would change any query-based scale
    for strategy in ("shared", "per_class", "class_normalized", "two_stage", "all"):
        clf = LazyTopKClassifier("graded_hypothesis", strategy, 3).fit(X, y)
        batch = clf.predict(queries)
        alone = np.array([clf.predict(q[None, :])[0] for q in queries])
        assert np.array_equal(batch, alone), strategy
        assert np.array_equal(clf.predict(queries[:10]), batch[:10]), strategy


def test_context_statistics_come_from_training_data_only():
    X, y = toy(n=80)
    clf = LazyTopKClassifier().fit(X, y)
    context = clf.context_
    snapshot = (context.feature_min.copy(), context.feature_max.copy(), context.priors.copy(), context.n)
    clf.predict(np.vstack([X[:5] * 50, X[:5] - 100]))
    assert np.array_equal(snapshot[0], X.min(axis=0)) and np.array_equal(snapshot[1], X.max(axis=0))
    assert np.array_equal(context.feature_min, snapshot[0]) and np.array_equal(context.feature_max, snapshot[1])
    assert np.array_equal(context.priors, np.bincount(y) / len(y)) and context.n == len(y)
    cs = generate_candidates(context, X[0] * 50)
    assert cs.mask.shape[1] == len(y)  # coverage counts training rows only, never the query


def test_grid_matches_classifier_with_constraints():
    """Two-stage is computed differently in the grid and in the classifier; with constraints they must agree."""
    X, y = toy(n=80)
    queries = X[:12] + 0.05
    context = IntervalContext(X, y)
    result = evaluate_grid(
        context, queries, metrics=("qw_precision", "certainty"), ks=(1, 3), min_support=2, max_rel_width=0.6,
        two_stage_m=4,
    )
    for metric, strategy, k in result.keys:
        clf = LazyTopKClassifier(metric, strategy, k or 1, min_support=2, max_rel_width=0.6, two_stage_m=4)
        assert np.array_equal(clf.fit(X, y).predict(queries), result.labels[(metric, strategy, k)])


def test_grid_top_score_reproduces_the_classifier_min_score_abstention():
    """``GridResult.top_scores`` exists for post-hoc abstention; it must reproduce ``AbstentionRule(min_score)``."""
    X, y = toy(n=80)
    queries = X[:20] + 0.05
    result = evaluate_grid(IntervalContext(X, y), queries, metrics=("qw_precision",), ks=(3,))
    threshold = 0.95
    for metric, strategy, k in result.keys:
        clf = LazyTopKClassifier(metric, strategy, k or 1, abstention=AbstentionRule(min_score=threshold)).fit(X, y)
        abstained = np.array([clf.predict_one(q, i).abstained for i, q in enumerate(queries)])
        assert np.array_equal(abstained, result.top_scores[(metric, strategy, k)] < threshold), strategy


# ------------------------------------------------------------------ data


EXPECTED = {"banknote": (1372, 4, 762, 610), "transfusion": (748, 3, 570, 178), "wdbc": (569, 30, 357, 212)}


@pytest.mark.parametrize("name", data.DATASET_NAMES)
def test_dataset_parsing(datasets, name):
    ds = datasets[name]
    n, d, n0, n1 = EXPECTED[name]
    assert ds.X.shape == (n, d) and ds.X.dtype == np.float64 and np.isfinite(ds.X).all()
    assert np.bincount(ds.y).tolist() == [n0, n1]
    assert np.array_equal(ds.ids, np.arange(n))
    assert ds.feature_names == data.SPECS[name].features


def test_raw_banknote_rows_match_the_parsed_table(datasets):
    raw = np.loadtxt(ROOT / "data/raw/banknote/data_banknote_authentication.txt", delimiter=",")
    assert np.array_equal(raw[:, :4], datasets["banknote"].X) and np.array_equal(raw[:, 4], datasets["banknote"].y)


def test_transfusion_drops_exactly_the_monetary_column(datasets):
    raw = np.loadtxt(ROOT / "data/raw/transfusion/transfusion.data", delimiter=",", skiprows=1)
    assert np.array_equal(raw[:, 2], 250 * raw[:, 1])
    ds = datasets["transfusion"]
    assert np.array_equal(ds.X, raw[:, [0, 1, 3]]) and np.array_equal(ds.y, raw[:, 4])


def test_transfusion_parse_rejects_a_monetary_mismatch(tmp_path):
    spec = data.SPECS["transfusion"]
    lines = (ROOT / "data/raw/transfusion/transfusion.data").read_text().splitlines()
    fields = lines[1].split(",")
    fields[2] = str(int(fields[2]) + 1)
    lines[1] = ",".join(fields)
    corrupted = tmp_path / spec.member
    corrupted.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match="250"):
        data._parse(spec, corrupted)


@pytest.mark.parametrize("name", data.DATASET_NAMES)
def test_checksum_rejects_a_corrupted_raw_file(tmp_path, monkeypatch, name):
    spec = data.SPECS[name]
    target = tmp_path / name / spec.member
    target.parent.mkdir()
    shutil.copyfile(ROOT / "data/raw" / name / spec.member, target)
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    assert data._fetch(spec) == target  # intact copy passes
    content = bytearray(target.read_bytes())
    content[len(content) // 2] ^= 0x01  # flip one bit
    target.write_bytes(bytes(content))
    with pytest.raises(RuntimeError, match="SHA-256"):
        data._fetch(spec)


def test_pinned_checksums_match_the_repository_files():
    for name, spec in data.SPECS.items():
        digest = hashlib.sha256((ROOT / "data/raw" / name / spec.member).read_bytes()).hexdigest()
        assert digest == spec.member_sha256, name


@pytest.mark.parametrize("name", data.DATASET_NAMES)
def test_repeated_splits_are_stratified_disjoint_sorted_and_reproducible(datasets, name):
    y = datasets[name].y
    splits = data.repeated_splits(y)
    assert len(splits) == 10
    for train, test in splits:
        assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(y)))
        assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)
        assert len(test) == int(np.ceil(0.3 * len(y)))
        expected = np.bincount(y) * 0.3
        assert np.all(np.abs(np.bincount(y[test], minlength=2) - expected) <= 1)
    assert len({tuple(test) for _, test in splits}) == 10  # the splits differ
    again = data.repeated_splits(y)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(splits, again))
    for n_splits in (1, 3, 7):
        assert np.array_equal(data.repeated_splits(y, n_splits=n_splits)[0][1], splits[0][1])
    assert np.array_equal(data.fixed_split(y)[1], splits[0][1]) and np.array_equal(data.fixed_split(y)[0], splits[0][0])


def test_inner_folds_partition_the_training_set(datasets):
    y = datasets["banknote"].y
    train, _ = data.fixed_split(y)
    folds = data.inner_folds(y[train])
    assert len(folds) == 5
    validation = np.concatenate([val for _, val in folds])
    assert np.array_equal(np.sort(validation), np.arange(len(train)))
    for fit, val in folds:
        assert np.array_equal(np.sort(np.concatenate([fit, val])), np.arange(len(train)))
        assert abs(y[train][val].mean() - y[train].mean()) < 0.01
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, data.inner_folds(y[train])))


# ------------------------------------------------------------------ evaluation


def test_scores_match_sklearn_without_abstention():
    r = np.random.default_rng(0)
    y_true, y_pred = r.integers(0, 2, 200), r.integers(0, 2, 200)
    s = classification_scores(y_true, y_pred)
    assert s["f1"] == pytest.approx(f1_score(y_true, y_pred))
    assert s["precision"] == pytest.approx(precision_score(y_true, y_pred))
    assert s["recall"] == pytest.approx(recall_score(y_true, y_pred))
    assert s["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert s["abstention_rate"] == 0 and s["f1_answered"] == pytest.approx(s["f1"])


def test_scores_when_everything_is_abstained():
    s = classification_scores(np.array([1, 0, 1]), np.full(3, ABSTAIN))
    assert s["accuracy"] == 0 and s["f1"] == 0 and s["recall"] == 0 and s["abstention_rate"] == 1
    assert np.isnan(s["accuracy_answered"]) and np.isnan(s["f1_answered"])


def test_summarize_against_scipy():
    values = np.array([0.91, 0.95, 0.93, 0.97, 0.90])
    s = summarize(values)
    low, high = stats.t.interval(0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values))
    assert s["mean"] == pytest.approx(values.mean()) and s["std"] == pytest.approx(np.std(values, ddof=1))
    assert s["ci_low"] == pytest.approx(low) and s["ci_high"] == pytest.approx(high) and s["n"] == 5
    single = summarize([0.5])
    assert single["std"] == 0 and single["ci_low"] == single["ci_high"] == 0.5


def test_grid_scores_rows_and_counts():
    X, y = toy(n=80)
    queries, truth = X[:20] + 0.05, y[:20]
    result = evaluate_grid(IntervalContext(X, y), queries, metrics=("precision", "laplace"), ks=(1, 3))
    table = grid_scores(result, truth)
    assert len(table) == len(result.keys) == 2 * (len(GRID_STRATEGIES) * 2 + 1)
    row = table[(table.metric == "laplace") & (table.strategy == "per_class") & (table.k == 3)].iloc[0]
    assert row["mean_retained"] == pytest.approx(result.n_retained[("laplace", "per_class", 3)].mean())
    assert row["f1"] == pytest.approx(f1_score(truth, result.labels[("laplace", "per_class", 3)]))
