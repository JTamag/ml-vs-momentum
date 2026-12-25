"""Tests for the ridge model (made-up data only)."""
import numpy as np
import pandas as pd
import pytest

from mvm.engine import model as M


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


# LightGBM

def panel(months=30, stocks=150, seed=0):
    """Made-up rows indexed by (decision, stock). The result depends on two inputs together:
    up when a and b have the same sign, down when they differ. Neither alone says anything."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2010-01-31", periods=months, freq="ME")
    index = pd.MultiIndex.from_product([days, [f"S{i:03d}" for i in range(stocks)]], names=["decision", "stock"])
    X = pd.DataFrame(rng.uniform(-0.5, 0.5, size=(len(index), 3)), index=index, columns=["a", "b", "c"])
    signal = 0.2 * np.sign(X["a"]) * np.sign(X["b"])
    return X, signal + 0.1 * rng.standard_normal(len(index)), signal


def test_lightgbm_learns_what_depends_on_two_inputs_at_once():
    X, y, _ = panel()
    X_new, _, truth = panel(months=1, seed=9)
    trees = M.fit_lgb(X, y, rounds=100)
    ridge = M.fit_ridge(X, y)
    assert M.predict_lgb(trees, X_new).corr(truth, method="spearman") > 0.8
    assert abs(M.predict_ridge(ridge, X_new).corr(truth, method="spearman")) < 0.2


def test_lightgbm_gives_the_same_predictions_every_time_and_with_any_number_of_threads():
    X, y, _ = panel(months=26)
    first, second = M.fit_lgb(X, y, rounds=50), M.fit_lgb(X, y, rounds=50)
    assert np.array_equal(M.predict_lgb(first, X), M.predict_lgb(second, X))
    one = M.train_lgb(X, y, 15, 200, seed=0, rounds=50, num_threads=1)
    three = M.train_lgb(X, y, 15, 200, seed=0, rounds=50, num_threads=3)
    assert np.array_equal(one.predict(X.to_numpy()), three.predict(X.to_numpy()))


def test_the_choice_is_made_on_the_last_24_months_without_the_month_before(monkeypatch):
    X, y, _ = panel(months=30)
    months = X.index.get_level_values(0).unique()
    seen = []
    real = M.train_lgb

    def spy(X_, y_, leaves, min_rows, seed, rounds=M.ROUNDS, **extra):
        seen.append((X_.index.get_level_values(0).unique(), leaves, min_rows, seed))
        return real(X_, y_, leaves, min_rows, seed, rounds=20, **extra)

    monkeypatch.setattr(M, "train_lgb", spy)
    model = M.fit_lgb(X, y)
    choosing, final = seen[:6], seen[6:]
    assert [(lv, mr) for _, lv, mr, _ in choosing] == [(7, 200), (7, 1000), (15, 200), (15, 1000), (31, 200), (31, 1000)]
    assert all(list(m) == list(months[:5]) and seed == 0 for m, _, _, seed in choosing)   # 30 - 24 - 1 = 5
    assert all(list(m) == list(months) for m, *_ in final) and [s for *_, s in final] == [0, 1, 2, 3, 4]
    assert model.choice == model.validation.idxmax() and len(model.validation) == 6


def test_predictions_are_the_average_of_the_seeds():
    X, y, _ = panel(months=26)
    model = M.fit_lgb(X, y, rounds=30)
    each = np.array([b.predict(X.to_numpy()) for b in model.boosters])
    assert len(model.boosters) == 5 and not np.allclose(each[0], each[1])      # the seeds differ
    assert M.predict_lgb(model, X[["c", "b", "a"]]).to_numpy() == pytest.approx(each.mean(axis=0))


def test_too_few_months_to_hold_back_24_is_an_error():
    X, y, _ = panel(months=25)
    with pytest.raises(ValueError, match="too few"):
        M.fit_lgb(X, y, rounds=10)
