"""Tests for the walk-forward test: labels, the gap, the retraining schedule, and the leak tests."""
import numpy as np
import pandas as pd
import pytest

import baseline as B
import walkforward as WF


def trading_days(start, end):
    """Weekdays without Christmas and New Year's Day, enough for the plan's worked example."""
    days = pd.bdate_range(start, end)
    return days[~((days.month == 12) & (days.day == 25)) & ~((days.month == 1) & (days.day == 1))]


def made_up(n_stocks=200, start="2008-01-01", end="2012-12-31", seed=0):
    index = trading_days(start, end)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.02, size=(len(index), n_stocks))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index,
                        columns=[f"S{i:03d}" for i in range(n_stocks)])


def three_month_return(prices):
    px = B.carry_gaps(prices)
    signal = px.shift(21) / px.shift(84) - 1
    vol = px.pct_change().rolling(63).std()
    return lambda d: pd.DataFrame({"r3": signal.loc[d], "vol": vol.loc[d]})


def fit_ls(X, y):
    A = np.c_[X.fillna(0).to_numpy(), np.ones(len(X))]
    return np.linalg.lstsq(A, y.to_numpy(), rcond=None)[0]


def predict_ls(coef, X):
    return pd.Series(np.c_[X.fillna(0).to_numpy(), np.ones(len(X))] @ coef, index=X.index)


def setup(prices, first="2009-12-31", last="2012-11-30"):
    decisions = WF.decision_days(prices.index)
    allowed = WF.eligible(prices, None, decisions)
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), allowed)
    return decisions, allowed, labels, dict(first=first, last=last)


# Labels and the gap

def test_the_plans_worked_example_for_the_gap():
    index = trading_days("2012-09-01", "2013-02-28")
    decisions = WF.decision_days(index, start="2012-09-28")
    known = WF.known_on(decisions, index)
    assert known[pd.Timestamp("2012-10-31")] == pd.Timestamp("2012-12-03")
    assert known[pd.Timestamp("2012-11-30")] == pd.Timestamp("2013-01-02")


def test_a_december_model_uses_only_months_already_known():
    prices = made_up(n_stocks=20, start="2011-06-01", end="2013-12-31")
    decisions = WF.decision_days(prices.index, start="2011-06-30")
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), WF.eligible(prices, None, decisions))
    months_seen = []                           # every decision whose inputs were asked for

    def features(d):
        months_seen.append(d)
        return pd.DataFrame({"x": 0.0}, index=prices.columns)

    WF.walk_forward(lambda X, y: None, lambda m, X: X["x"], features, labels, decisions, prices.index,
                    first="2012-12-31", last="2013-11-29")
    trained_on = [d for d in months_seen if d < pd.Timestamp("2012-12-31")]
    assert pd.Timestamp("2012-10-31") in trained_on
    assert pd.Timestamp("2012-11-30") not in trained_on


def test_the_model_gets_its_rows_labelled_by_decision_and_stock():
    prices = made_up(n_stocks=20, start="2011-06-01", end="2013-12-31")
    decisions = WF.decision_days(prices.index, start="2011-06-30")
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), WF.eligible(prices, None, decisions))
    given = []

    def fit(X, y):
        given.append((X, y))

    WF.walk_forward(fit, lambda m, X: X["x"], lambda d: pd.DataFrame({"x": 0.0}, index=prices.columns),
                    labels, decisions, prices.index, first="2012-12-31", last="2013-11-29")
    X, y = given[0]
    assert X.index.names == ["decision", "stock"] and X.index.equals(y.index)
    months = X.index.get_level_values("decision").unique()
    assert months[-1] == pd.Timestamp("2012-10-31") and len(months) == 17   # 2011-06 to 2012-10
    assert y.loc[pd.Timestamp("2012-10-31")].equals(labels.loc["2012-10-31"].dropna())


def test_each_december_model_makes_that_decision_and_the_next_eleven():
    prices = made_up(n_stocks=10, start="2011-06-01", end="2014-12-31")
    decisions = WF.decision_days(prices.index, start="2011-06-30")
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), WF.eligible(prices, None, decisions))
    models = iter(range(100))
    preds = WF.walk_forward(lambda X, y: next(models), lambda m, X: pd.Series(float(m), index=X.index),
                            lambda d: pd.DataFrame({"x": 0.0}, index=prices.columns),
                            labels, decisions, prices.index, first="2012-12-31", last="2014-11-28")
    by_model = preds.iloc[:, 0]
    assert by_model.loc["2012-12-31"] == by_model.loc["2013-11-29"] == 0.0
    assert by_model.loc["2013-12-31"] == by_model.loc["2014-11-28"] == 1.0
    assert len(preds) == 24


def test_the_result_runs_from_the_close_after_one_decision_to_the_close_after_the_next():
    index = trading_days("2020-01-01", "2020-03-31")
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=index)
    prices.loc["2020-02-04":, "A"] = 110.0      # after the close of 3 Feb (the trade day): counts
    prices.loc["2020-01-31":, "B"] = 120.0      # on the decision day itself: does not count
    decisions = WF.decision_days(index, start="2020-01-31")
    r = WF.forward_returns(prices, decisions)
    assert r.loc["2020-01-31", "A"] == pytest.approx(0.10) and r.loc["2020-01-31", "B"] == pytest.approx(0.0)


def test_results_follow_the_backtests_rules_when_prices_stop():
    index = trading_days("2020-01-01", "2020-03-31")
    prices = pd.DataFrame({"GONE": 100.0, "BUST": 100.0, "BOUGHT": 100.0}, index=index)
    prices.loc["2020-02-10":, ["GONE", "BUST"]] = np.nan
    prices.loc["2020-02-07":, "BOUGHT"] = 80.0                    # after its last day in the index
    decisions = WF.decision_days(index, start="2020-01-31")
    r = WF.forward_returns(prices, decisions, bankrupt={"BUST"},
                           last_day={"BOUGHT": pd.Timestamp("2020-02-06")})
    assert r.loc["2020-01-31"].round(6).to_dict() == {"GONE": 0.0, "BUST": -1.0, "BOUGHT": 0.0}


def test_results_are_ranked_among_the_stocks_that_could_be_picked():
    values = pd.DataFrame({"A": [0.1], "B": [0.3], "C": [0.2], "D": [9.9]}, index=[pd.Timestamp("2020-01-31")])
    allowed = pd.DataFrame({"A": [True], "B": [True], "C": [True], "D": [False]}, index=values.index)
    out = WF.rank_scale(values, allowed).iloc[0]
    assert out[["A", "C", "B"]].tolist() == [-0.5, 0.0, 0.5] and np.isnan(out["D"])


# Leak tests (the plan: 200 made-up stocks, 60 months, a fixed seed)

def test_changing_later_prices_changes_no_earlier_prediction():
    prices = made_up()
    decisions, _, labels, window = setup(prices)
    before = WF.walk_forward(fit_ls, predict_ls, three_month_return(prices), labels, decisions,
                             prices.index, **window)
    cut = pd.Timestamp("2011-06-15")
    changed = prices.copy()
    changed.loc[changed.index > cut] *= np.random.default_rng(9).uniform(0.5, 1.5, size=changed.shape[1])
    decisions2, _, labels2, _ = setup(changed)
    after = WF.walk_forward(fit_ls, predict_ls, three_month_return(changed), labels2, decisions2,
                            changed.index, **window)
    earlier = before.index[before.index < cut]
    assert len(earlier) > 12
    pd.testing.assert_frame_equal(before.loc[earlier], after.loc[earlier])
    assert not before.loc[before.index > cut].equals(after.loc[after.index > cut])


def test_shuffled_results_score_about_zero():
    prices = made_up()
    decisions, _, labels, window = setup(prices)
    rng = np.random.default_rng(1)
    shuffled = labels.apply(lambda row: pd.Series(rng.permutation(row.to_numpy()), index=row.index), axis=1)
    preds = WF.walk_forward(fit_ls, predict_ls, three_month_return(prices), shuffled, decisions,
                            prices.index, **window)
    assert abs(WF.monthly_scores(preds, shuffled).mean()) < 0.03


def test_a_planted_answer_scores_about_one():
    prices = made_up()
    decisions, _, labels, window = setup(prices)
    planted = lambda d: pd.DataFrame({"answer": labels.loc[d] if d in labels.index else np.nan},
                                     index=prices.columns)
    preds = WF.walk_forward(fit_ls, predict_ls, planted, labels, decisions, prices.index, **window)
    assert WF.monthly_scores(preds, labels).mean() > 0.95


# Momentum through the walk-forward test gives the backtest's momentum

def test_momentum_through_the_walk_forward_test_matches_the_backtest(monkeypatch):
    prices = made_up(n_stocks=40, start="2011-01-03", end="2014-12-31", seed=3)
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    members.iloc[:, :5] = False
    monkeypatch.setattr(B.C, "TOP_N", 8)
    W_wf = WF.momentum_through_walk_forward(prices, members, first="2012-12-31", last="2014-11-28", top_n=8)
    W_bt = B.target_weights(prices, list(prices.columns), 8, B.C.LOOKBACK, B.C.SKIP, members=members)
    W_bt.loc[W_bt.index < pd.Timestamp("2012-12-31")] = np.nan
    W_bt.loc[W_bt.index > pd.Timestamp("2014-11-28")] = np.nan
    tests = W_wf.dropna(how="all").index
    pd.testing.assert_frame_equal(W_wf.loc[tests], W_bt.loc[tests])
    a = B.backtest(prices, W_wf, 20, B.C.DELAY)
    b = B.backtest(prices, W_bt, 20, B.C.DELAY)
    assert np.abs(a["net"] - b["net"]).max() < 1e-12


# Running a model as an experiment (step 6)

@pytest.fixture
def member_history(tmp_path, monkeypatch):
    """Made-up member prices from 2006 to mid-2024 in a temporary folder, so the full 2013-2023
    schedule runs without the real data; results are saved to a temporary folder too."""
    import matplotlib
    matplotlib.use("Agg")
    import config as C
    import data as D
    import experiment as E
    import inference as I
    import universe as U
    monkeypatch.setattr(D, "PRICES_DIR", tmp_path / "member_prices")
    days = pd.bdate_range("2006-12-01", "2024-06-28")
    rng = np.random.default_rng(3)
    tickers = [f"C{i:02d}" for i in range(25)]
    for name in tickers + ["SPY", "RSP"]:
        adj = 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, len(days)))
        volume = rng.uniform(5e5, 2e6, len(days))
        D.write_price_file(name, pd.DataFrame({"adj_close": adj, "close": adj, "volume": volume}, index=days), "yahoo")
    symbols = pd.DataFrame([{"company_id": t, "name": t, "index_ticker": t, "start_date": "2005-01-03",
                             "end_date": "", "source": "yahoo", "source_symbol": t, "note": ""} for t in tickers])
    symbols[U.COLUMNS].to_csv(tmp_path / "symbols.csv", index=False)
    monkeypatch.setattr(U, "SYMBOLS_FILE", tmp_path / "symbols.csv")
    monkeypatch.setattr(C, "TOP_N", 5)
    monkeypatch.setattr(I, "RESAMPLES", 100)
    monkeypatch.setattr(C, "ROOT", tmp_path)                             # results are saved here
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(E, "_data_fingerprint", lambda: "made-up")
    return tmp_path


def test_a_model_runs_through_2013_to_2023_and_is_saved(member_history, capsys):
    import json
    WF.main(["--model", "ridge", "--save", "ridge test", "--note", "made-up prices"])
    out = capsys.readouterr().out
    period = next(line for line in out.splitlines() if line.startswith("Period:"))
    assert period.endswith("to 2023-12-29")                              # nothing from 2024
    assert "The plan's verdict:" in out and "Ridge weights learnt each December" in out
    folder = member_history / "results" / "exp_001_ridge_test"
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "stats.csv", "comparison.csv",
                                                   "output.txt", "equity.png"}
    snap = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snap["model"] == "Ridge" and snap["model_settings"] == {"penalty": 1.0, "intercept": False}
    assert snap["retrain_days"][0] == "2012-12-31" and snap["retrain_days"][-1] == "2022-12-30"
    assert len(snap["retrain_days"]) == 11 and len(snap["ridge_weights"]) == 11
    strategies = pd.read_csv(folder / "stats.csv")["strategy"].tolist()
    assert strategies[:4] == ["Ridge (no costs)", "Ridge (10 bps)", "Ridge (20 bps)", "Ridge (40 bps)"]
    assert "Equal weight (with costs)" in strategies and "Momentum (with costs)" in strategies
    comparison = pd.read_csv(folder / "comparison.csv")
    assert comparison["versus"].tolist() == ["Equal weight (with costs)", "Momentum (with costs)"]
    assert (comparison["strategy"] == "Ridge (20 bps)").all()
    assert "exp_001_ridge_test" in (member_history / "results" / "runs.csv").read_text(encoding="utf-8")


def test_lightgbm_runs_too_and_reports_its_yearly_choices(member_history, monkeypatch, capsys):
    import functools
    import model as M
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))   # quick
    WF.main(["--model", "lightgbm"])
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("Settings chosen"))
    assert line.count("/") == 11 and not (member_history / "results").exists()   # nothing saved


def test_save_needs_a_model():
    with pytest.raises(SystemExit):
        WF.main(["--save", "x"])
