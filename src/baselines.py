"""Standard machine-learning baselines: registry, tuning protocol, explanation size.

Models (``BASELINES``, in this order): kNN, logistic regression, RBF-kernel SVM,
decision tree, random forest and XGBoost.

Preprocessing
-------------
* ``knn``, ``logreg`` and ``svm_rbf`` are distance- or norm-based, so they
  standardise every feature (zero mean, unit variance) with a ``StandardScaler``
  that is the first step of a scikit-learn ``Pipeline``. The scaler is therefore
  fitted on the training rows only (and, during tuning, on the fitting folds only).
* ``decision_tree``, ``random_forest`` and ``xgboost`` split on single-feature
  thresholds, which are invariant to monotone rescaling; they use raw features.
* No feature selection, imputation or resampling: the datasets have no missing
  values and every model sees exactly the same columns and labels as the lazy
  classifier.

Validation protocol
-------------------
Hyper-parameters are chosen by ``GridSearchCV`` with the F1-score of
``config.POSITIVE_LABEL`` on exactly the folds ``data.inner_folds(y_train, seed=seed)``,
the folds the lazy classifier uses to choose its own settings. The best
combination (first one in grid order on ties) is refitted on the whole training
set. The test part is never seen during tuning.

Determinism: every ``random_state`` is the seed and every model runs with one
thread (``n_jobs=1``), so the same seed gives the same predictions.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import POSITIVE_LABEL
from .data import inner_folds

MODEL_STEP = "model"  # name of the estimator step; grid keys are prefixed with it inside pipelines


@dataclass(frozen=True)
class Baseline:
    """One baseline: a seeded factory of an unfitted estimator and its tuning grid."""

    factory: Callable[[int], BaseEstimator]
    grid: dict  # parameter name (without pipeline prefix) -> candidate values
    scaled: bool  # True if the factory returns a StandardScaler + model pipeline


def _scaled(model: BaseEstimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), (MODEL_STEP, model)])


BASELINES: dict[str, Baseline] = {
    # 4 combinations: neighbourhood size.
    "knn": Baseline(
        factory=lambda seed: _scaled(KNeighborsClassifier(n_jobs=1)),
        grid={"n_neighbors": [3, 5, 9, 15]},
        scaled=True,
    ),
    # 5 combinations: L2 regularisation strength (alpha = 1 / C; scikit-learn 1.10 deprecates C).
    "logreg": Baseline(
        factory=lambda seed: _scaled(LogisticRegression(max_iter=5000, random_state=seed)),
        grid={"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scaled=True,
    ),
    # 8 combinations: margin penalty x kernel width.
    "svm_rbf": Baseline(
        factory=lambda seed: _scaled(SVC(kernel="rbf", random_state=seed)),
        grid={"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.1]},
        scaled=True,
    ),
    # 10 combinations: depth limit x minimum leaf size.
    "decision_tree": Baseline(
        factory=lambda seed: DecisionTreeClassifier(random_state=seed),
        grid={"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [1, 5]},
        scaled=False,
    ),
    # 4 combinations: depth limit x minimum leaf size; 100 trees.
    "random_forest": Baseline(
        factory=lambda seed: RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        grid={"max_depth": [6, None], "min_samples_leaf": [1, 5]},
        scaled=False,
    ),
    # 6 combinations: tree depth x learning rate; 200 boosting rounds.
    "xgboost": Baseline(
        factory=lambda seed: XGBClassifier(
            n_estimators=200, random_state=seed, n_jobs=1, tree_method="hist", verbosity=0
        ),
        grid={"max_depth": [2, 3, 5], "learning_rate": [0.05, 0.3]},
        scaled=False,
    ),
}

BASELINE_NAMES = tuple(BASELINES)


def build_search(name: str, y_train: np.ndarray, *, seed: int) -> GridSearchCV:
    """Unfitted grid search of baseline ``name`` on the inner folds of ``y_train``."""
    spec = BASELINES[name]
    prefix = f"{MODEL_STEP}__" if spec.scaled else ""
    return GridSearchCV(
        spec.factory(seed),
        param_grid={prefix + key: values for key, values in spec.grid.items()},
        scoring=make_scorer(f1_score, pos_label=POSITIVE_LABEL),
        cv=inner_folds(y_train, seed=seed),
        refit=True,
        n_jobs=1,
    )


def fit_baseline(name: str, X_train, y_train, *, seed: int, tune: bool = True) -> tuple[BaseEstimator, dict, float]:
    """Fit baseline ``name``; return the fitted model, the chosen parameters and the fit time in seconds.

    With ``tune=False`` the factory defaults are fitted directly and the parameters are empty.
    """
    start = time.perf_counter()
    if tune:
        search = build_search(name, y_train, seed=seed).fit(X_train, y_train)
        model = search.best_estimator_
        params = {key.removeprefix(f"{MODEL_STEP}__"): value for key, value in search.best_params_.items()}
    else:
        model = BASELINES[name].factory(seed).fit(X_train, y_train)
        params = {}
    return model, params, time.perf_counter() - start


def params_json(params: dict) -> str:
    """Chosen parameters as a canonical JSON string (sorted keys) for CSV output."""
    return json.dumps(params, sort_keys=True)


def _estimator(model: BaseEstimator) -> BaseEstimator:
    return model.named_steps[MODEL_STEP] if isinstance(model, Pipeline) else model


def _xgb_leaf_depths(booster) -> list[dict]:
    """For every tree of an XGBoost booster, a map leaf node id -> depth (number of conditions to reach it)."""
    depths = []
    for tree_json in booster.get_dump(dump_format="json"):
        tree_depths: dict = {}
        stack = [(json.loads(tree_json), 0)]
        while stack:
            node, depth = stack.pop()
            if "leaf" in node:
                tree_depths[node["nodeid"]] = depth
            else:
                stack.extend((child, depth + 1) for child in node["children"])
        depths.append(tree_depths)
    return depths


def explanation_size(name: str, model: BaseEstimator, X_test) -> dict:
    """How much a user must read to follow one prediction of a fitted baseline.

    Common keys: ``units_per_prediction`` (mean over ``X_test`` where it varies)
    and ``unit`` (what is counted). Model-specific keys describe the model size.
    """
    est = _estimator(model)
    X_test = np.asarray(X_test)
    if name == "decision_tree":
        path_conditions = np.asarray(est.decision_path(X_test).sum(axis=1)).ravel() - 1
        return {
            "unit": "conditions on the decision path",
            "units_per_prediction": float(path_conditions.mean()),
            "n_leaves": int(est.get_n_leaves()),
            "depth": int(est.get_depth()),
        }
    if name == "random_forest":
        indicator, _ = est.decision_path(X_test)
        n_trees = len(est.estimators_)
        conditions = np.asarray(indicator.sum(axis=1)).ravel() - n_trees  # one leaf per tree is not a condition
        return {
            "unit": "conditions on the decision paths of all trees",
            "units_per_prediction": float(conditions.mean()),
            "n_trees": n_trees,
            "mean_leaves_per_tree": float(np.mean([tree.get_n_leaves() for tree in est.estimators_])),
        }
    if name == "xgboost":
        depths = _xgb_leaf_depths(est.get_booster())
        leaves = est.apply(X_test).reshape(len(X_test), -1).astype(int)
        conditions = np.array([sum(depths[t][leaf] for t, leaf in enumerate(row)) for row in leaves])
        return {
            "unit": "conditions on the decision paths of all trees",
            "units_per_prediction": float(conditions.mean()),
            "n_trees": len(depths),
        }
    if name == "knn":
        k, d = int(est.n_neighbors), int(est.n_features_in_)
        return {"unit": "stored feature values of the k neighbours", "units_per_prediction": float(k * d),
                "n_neighbors": k, "n_features": d}
    if name == "logreg":
        d = int(est.coef_.shape[1])
        return {"unit": "coefficients and intercept", "units_per_prediction": float(d + 1), "n_features": d}
    if name == "svm_rbf":
        n_sv = int(est.support_vectors_.shape[0])
        return {"unit": "support vectors", "units_per_prediction": float(n_sv), "n_support_vectors": n_sv,
                "n_features": int(est.n_features_in_)}
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINE_NAMES}")
