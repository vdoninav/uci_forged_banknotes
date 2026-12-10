"""Baselines: determinism, leakage-free scaling, shared validation folds, label range, explanation size."""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import BASELINE_NAMES, BASELINES, build_search, explanation_size, fit_baseline
from src.config import SEED
from src.data import inner_folds


@pytest.fixture(scope="module")
def data():
    """Small imbalanced binary problem with features on different scales."""
    X, y = make_classification(
        n_samples=160, n_features=4, n_informative=3, n_redundant=0, weights=[0.6], random_state=SEED
    )
    X = X * np.array([1.0, 10.0, 100.0, 0.1])
    return X[:120], y[:120], X[120:], y[120:]


@pytest.fixture(scope="module")
def fitted(data):
    X_train, y_train, _, _ = data
    return {name: fit_baseline(name, X_train, y_train, seed=SEED) for name in BASELINE_NAMES}


def test_registry_order_and_grid_sizes():
    assert BASELINE_NAMES == ("knn", "logreg", "svm_rbf", "decision_tree", "random_forest", "xgboost")
    for spec in BASELINES.values():
        size = int(np.prod([len(values) for values in spec.grid.values()]))
        assert 2 <= size <= 12


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_same_seed_same_predictions(name, data, fitted):
    X_train, y_train, X_test, _ = data
    again, params, _ = fit_baseline(name, X_train, y_train, seed=SEED)
    assert params == fitted[name][1]
    np.testing.assert_array_equal(again.predict(X_test), fitted[name][0].predict(X_test))


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_scaler_inside_pipeline_only_for_scaled_models(name, fitted):
    model = fitted[name][0]
    if name in ("knn", "logreg", "svm_rbf"):
        assert isinstance(model, Pipeline) and isinstance(model.steps[0][1], StandardScaler)
    else:
        assert not isinstance(model, Pipeline)


def test_scaler_fitted_on_training_data_only(data, fitted):
    X_train, _, _, _ = data
    scaler = fitted["knn"][0].named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_search_uses_exactly_inner_folds(name, data):
    _, y_train, _, _ = data
    search = build_search(name, y_train, seed=SEED)
    expected = inner_folds(y_train, seed=SEED)
    assert len(search.cv) == len(expected)
    for (fit_got, val_got), (fit_exp, val_exp) in zip(search.cv, expected):
        np.testing.assert_array_equal(fit_got, fit_exp)
        np.testing.assert_array_equal(val_got, val_exp)


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_predictions_are_binary_labels(name, data, fitted):
    _, _, X_test, _ = data
    assert set(np.unique(fitted[name][0].predict(X_test))) <= {0, 1}


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_explanation_size_positive(name, data, fitted):
    _, _, X_test, _ = data
    size = explanation_size(name, fitted[name][0], X_test)
    assert isinstance(size["unit"], str) and size["unit"]
    numbers = {key: value for key, value in size.items() if key != "unit"}
    assert "units_per_prediction" in numbers
    assert all(value > 0 for value in numbers.values())


def test_xgboost_conditions_bounded_by_depth(data, fitted):
    _, _, X_test, _ = data
    model, params, _ = fitted["xgboost"]
    size = explanation_size("xgboost", model, X_test)
    assert size["units_per_prediction"] <= size["n_trees"] * params["max_depth"]


def test_untuned_fit_has_no_params(data):
    X_train, y_train, _, _ = data
    _, params, seconds = fit_baseline("decision_tree", X_train, y_train, seed=SEED, tune=False)
    assert params == {} and seconds >= 0
