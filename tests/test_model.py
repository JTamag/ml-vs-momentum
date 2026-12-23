"""Tests for the ridge model (made-up data only)."""
import numpy as np
import pandas as pd
import pytest

import model as M


def made_up(n=2000, k=4, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.5, 0.5, size=(n, k))
    w = np.array([0.3, -0.2, 0.0, 0.1])[:k]
    return X, X @ w + noise * rng.standard_normal(n), w


def test_with_no_penalty_ridge_is_least_squares():
    X, y, _ = made_up()
    expected = np.linalg.lstsq(X, y, rcond=None)[0]
    assert M.ridge_weights(X, y, penalty=0.0) == pytest.approx(expected, abs=1e-12)


def test_ridge_is_least_squares_with_one_made_up_row_per_input():
    # A second derivation: adding a row sqrt(penalty) * e_j with label 0 for each input j
    # charges penalty * w_j**2, so least squares on the longer table gives the ridge weights.
    X, y, _ = made_up(n=50)
    penalty = 3.0
    X_long = np.vstack([X, np.sqrt(penalty) * np.eye(X.shape[1])])
    y_long = np.concatenate([y, np.zeros(X.shape[1])])
    expected = np.linalg.lstsq(X_long, y_long, rcond=None)[0]
    assert M.ridge_weights(X, y, penalty) == pytest.approx(expected, abs=1e-12)


def test_a_bigger_penalty_gives_smaller_weights():
    X, y, _ = made_up(n=100)
    sizes = [np.linalg.norm(M.ridge_weights(X, y, p)) for p in [0, 1, 10, 100, 1000]]
    assert all(a > b for a, b in zip(sizes, sizes[1:]))


def test_with_many_rows_the_true_weights_come_back():
    X, y, w = made_up(n=20_000)
    assert M.ridge_weights(X, y) == pytest.approx(w, abs=0.01)


def test_ridge_shares_the_weight_between_two_near_twin_inputs():
    # Two inputs that are almost the same: least squares can give them large opposite weights,
    # ridge gives each about half of what one of them would get alone.
    rng = np.random.default_rng(1)
    a = rng.uniform(-0.5, 0.5, 30)
    X = np.column_stack([a, a + 0.001 * rng.standard_normal(30)])
    y = 0.2 * a + 0.05 * rng.standard_normal(30)
    plain = M.ridge_weights(X, y, penalty=0.0)
    ridge = M.ridge_weights(X, y, penalty=1.0)
    assert abs(plain[0] - plain[1]) > 1.0
    assert abs(ridge[0] - ridge[1]) < 0.01 and ridge.sum() == pytest.approx(0.2, abs=0.1)


def test_fit_skips_rows_with_a_missing_value_and_predict_matches_inputs_by_name():
    X, y, _ = made_up(n=200)
    X = pd.DataFrame(X, columns=["a", "b", "c", "d"], index=[f"S{i}" for i in range(200)])
    y = pd.Series(y, index=X.index)
    X_gaps, y_gaps = X.copy(), y.copy()
    X_gaps.iloc[0, 1] = np.nan
    y_gaps.iloc[1] = np.nan
    model = M.fit_ridge(X_gaps, y_gaps)
    assert list(model.index) == ["a", "b", "c", "d"]
    assert model.to_numpy() == pytest.approx(M.ridge_weights(X.iloc[2:].to_numpy(), y.iloc[2:].to_numpy()))
    scores = M.predict_ridge(model, X[["d", "c", "b", "a"]])         # columns in another order
    assert scores.to_numpy() == pytest.approx(X.to_numpy() @ model.to_numpy())
    assert list(scores.index) == list(X.index)
