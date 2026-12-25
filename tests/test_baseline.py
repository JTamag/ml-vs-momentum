"""Tests for the momentum baseline, run on small synthetic price tables (no downloads)."""
import numpy as np
import pandas as pd
import pytest

from mvm.engine import baseline as B


def make_prices(daily_growth: dict[str, float], start="2023-01-02", periods=300) -> pd.DataFrame:
    """Prices that grow at a constant daily rate per ticker."""
    index = pd.bdate_range(start, periods=periods)
    steps = np.arange(periods)
    return pd.DataFrame({t: 100 * (1 + g) ** steps for t, g in daily_growth.items()}, index=index)


# Signals

def test_month_end_dates_picks_last_trading_day_of_each_month():
    index = pd.bdate_range("2024-01-01", "2024-03-31")
    result = B.month_end_dates(index)
    assert list(result) == list(pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"]))


def test_momentum_signal_matches_definition():
    prices = make_prices({"A": 0.001}, periods=60)
    lookback, skip = 20, 5
    mom = B.momentum_signal(prices, lookback, skip)
    t = 50
    expected = prices["A"].iloc[t - skip] / prices["A"].iloc[t - skip - lookback] - 1
    assert mom["A"].iloc[t] == pytest.approx(expected)
    assert mom["A"].iloc[: skip + lookback].isna().all()


def test_momentum_signal_ignores_prices_after_the_skip_window():
    prices = make_prices({"A": 0.001}, periods=60)
    lookback, skip, t = 20, 5, 50
    before = B.momentum_signal(prices, lookback, skip)["A"].iloc[t]
    changed = prices.copy()
    changed.iloc[t - skip + 1:, 0] *= 3  # change everything after day t - skip
    after = B.momentum_signal(changed, lookback, skip)["A"].iloc[t]
    assert after == pytest.approx(before)


def test_target_weights_hold_top_n_equally_and_only_at_month_ends():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001, "D": -0.001})
    universe = ["A", "B", "C", "D"]
    W = B.target_weights(prices, universe, top_n=2, lookback=40, skip=5)

    month_ends = B.month_end_dates(prices.index)
    last = month_ends[-1]
    assert W.loc[last].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0}
    assert W.drop(index=month_ends).isna().all().all()
    assert (W.loc[month_ends].sum(axis=1) <= 1.0 + 1e-12).all()


def test_target_weights_go_to_cash_without_enough_history():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001})
    W = B.target_weights(prices, ["A", "B", "C"], top_n=2, lookback=40, skip=5)
    first_month_end = B.month_end_dates(prices.index)[0]  # only ~21 days of data
    assert (W.loc[first_month_end] == 0.0).all()


def test_target_weights_go_to_cash_when_benchmark_is_below_its_average():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001, "SPY": -0.002})
    W = B.target_weights(prices, ["A", "B", "C"], top_n=2, lookback=40, skip=5,
                         benchmark="SPY", trend_window=50)
    month_ends = B.month_end_dates(prices.index)
    assert (W.loc[month_ends] == 0.0).all().all()


# Backtest

def single_entry(prices: pd.DataFrame, ticker: str, row: int) -> pd.DataFrame:
    """Weights: fully in `ticker` from `row` on."""
    W = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    W.iloc[0] = 0.0
    W.iloc[row] = 0.0
    W.iloc[row, prices.columns.get_loc(ticker)] = 1.0
    return W


def test_backtest_delay_prevents_trading_on_the_decision_day_move():
    prices = make_prices({"A": 0.0}, periods=10)
    prices.iloc[6:, 0] = 110.0  # +10% between row 5 and row 6
    prices.iloc[7:, 0] = 121.0  # +10% between row 6 and row 7
    W = single_entry(prices, "A", row=5)  # decided at the close of row 5

    bt = B.backtest(prices, W, cost_bps=0, delay=2)
    assert bt["gross"].iloc[6] == 0.0  # the move right after the decision is not captured
    assert bt["gross"].iloc[7] == pytest.approx(0.10)  # position is live from row 7


def test_backtest_charges_costs_per_side_on_turnover():
    prices = make_prices({"A": 0.001}, periods=10)
    W = single_entry(prices, "A", row=2)
    bt = B.backtest(prices, W, cost_bps=20, delay=1)

    entry = 3
    assert bt["turnover"].iloc[entry] == pytest.approx(1.0)
    assert bt["net"].iloc[entry] == pytest.approx(bt["gross"].iloc[entry] - 20 / 1e4)
    assert bt["turnover"].drop(bt.index[entry]).sum() == pytest.approx(0.0)


# Metrics

def test_perf_stats_constant_return():
    r = 0.0005
    daily = pd.Series([r] * 252)
    stats = B.perf_stats(daily)
    assert stats["CAGR"] == pytest.approx((1 + r) ** 252 - 1)
    assert stats["MaxDD"] == pytest.approx(0.0)
    assert np.isnan(stats["Sharpe"])  # zero volatility


def test_perf_stats_sharpe_matches_definition():
    daily = pd.Series([0.01, -0.005, 0.002, 0.004] * 63)
    expected = daily.mean() / daily.std() * np.sqrt(252)
    assert B.perf_stats(daily)["Sharpe"] == pytest.approx(expected)


def test_perf_stats_subtracts_cash_in_the_sharpe_ratio_only():
    daily = pd.Series([0.01, -0.005, 0.002, 0.004] * 63)
    cash = pd.Series([0.0001, 0.0002] * 126)
    plain, out = B.perf_stats(daily), B.perf_stats(daily, cash=cash)
    over = daily - cash
    assert out.pop("Sharpe") == pytest.approx(over.mean() / over.std() * np.sqrt(252))
    plain.pop("Sharpe")
    assert out == plain


def test_perf_stats_sharpe_is_nan_for_a_strategy_in_cash():
    stats = B.perf_stats(pd.Series([0.0] * 252))
    assert stats["CAGR"] == pytest.approx(0.0)
    assert np.isnan(stats["Sharpe"])


def test_perf_stats_max_drawdown_and_turnover():
    daily = pd.Series([0.10, -0.50, 0.20])
    turnover = pd.Series([1.0, 0.0, 1.0])
    stats = B.perf_stats(daily, turnover)
    assert stats["MaxDD"] == pytest.approx(-0.5)
    assert stats["Turnover/yr"] == pytest.approx(2.0 / (3 / 252))


def test_run_end_to_end_on_synthetic_prices(monkeypatch):
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=600)
    tickers = [f"S{i}" for i in range(12)]
    rets = rng.normal(0.0004, 0.015, size=(len(index), len(tickers)))
    adj = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index, columns=tickers)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(index))), index=index)
    rsp = pd.Series(100 * np.cumprod(1 + rng.normal(0.0004, 0.011, len(index))), index=index)
    members = pd.DataFrame(True, index=index, columns=tickers)
    members["S11"] = False                                  # never in the index: never picked
    monkeypatch.setattr(B.C, "BENCHMARK", "SPY")
    monkeypatch.setattr(B.C, "TOP_N", 3)

    daily, table = B.run(adj, members, spy, rsp, first_decision="2020-12-31")

    assert list(table.index) == ["Momentum (no costs)", "Momentum (with costs)", "Equal weight (with costs)",
                                 "Buy & hold SPY", "Buy & hold RSP"]          # no trend filter
    assert daily.index[0] == pd.Timestamp("2021-01-04")    # decision 31 Dec, trade 1 Jan, earn from 4 Jan
    assert table.loc["Momentum (with costs)", "CAGR"] < table.loc["Momentum (no costs)", "CAGR"]
    assert table.loc["Momentum (with costs)", "Turnover/yr"] > 0
    assert table.loc["Buy & hold SPY", "Turnover/yr"] == pytest.approx(1 / (len(daily) / 252))   # bought once
    assert table.loc["Buy & hold RSP", "Turnover/yr"] == pytest.approx(1 / (len(daily) / 252))


def test_momentum_can_hold_another_number_of_stocks_than_the_setting(monkeypatch):
    prices = random_prices()
    benchmark = prices["S0"].rename("SPY")

    def momentum_and_the_rest(setting, **chosen):
        monkeypatch.setattr(B.C, "TOP_N", setting)
        daily, _ = B.run(prices, None, benchmark, first_decision="2021-12-31", **chosen)     # no member list
        return daily.filter(like="Momentum"), daily.drop(columns=daily.filter(like="Momentum").columns)

    two, rest = momentum_and_the_rest(2)
    three, _ = momentum_and_the_rest(3)
    chosen, rest_of_chosen = momentum_and_the_rest(3, top_n=2)
    pd.testing.assert_frame_equal(chosen, two)
    pd.testing.assert_frame_equal(rest_of_chosen, rest)              # equal weight and the benchmark do not change
    assert not two.equals(three)


def test_a_saved_run_subtracts_cash_and_says_so(member_history, monkeypatch):
    import json
    from mvm.sources import data as D
    months = pd.period_range("2013-01", "2023-12", freq="M")
    monkeypatch.setattr(D, "french_momentum", lambda: pd.Series(np.arange(len(months)) / 1e4, index=months))
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.05, index=days))     # 5% a day: nothing beats it
    monkeypatch.setattr(B.C, "FIG_DIR", member_history / "figures")
    monkeypatch.setattr(B.plt, "show", lambda: B.plt.close("all"))
    B.main(["--save", "with cash"])
    folder = member_history / "results" / "exp_001_with_cash"
    sharpe = pd.read_csv(folder / "stats.csv").set_index("strategy")["sharpe"]
    ranges = pd.read_csv(folder / "comparison.csv")
    gap = sharpe[ranges["strategy"]].to_numpy() - sharpe[ranges["versus"]].to_numpy()
    assert (sharpe < 0).all() and np.allclose(ranges["sharpe_diff"], gap, atol=0.011)    # both tables agree
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["sharpe"] == D.CASH_NOTE


def test_nothing_is_decided_before_the_first_decision(monkeypatch):
    prices = make_prices({f"S{i}": 0.0005 * (i + 1) for i in range(5)}, start="2020-01-01", periods=400)
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    monkeypatch.setattr(B.C, "TOP_N", 2)
    spy = prices["S0"].rename("SPY")
    daily, _ = B.run(prices, members, spy, first_decision="2020-10-30")
    assert daily.index[0] == pd.Timestamp("2020-11-03")
    assert daily["Momentum (with costs)"].iloc[0] != 0.0   # positions earn from the first day of the window


# Step 3: the backtest with drift, departures and index membership

import old_baseline as OLD


def random_prices(n_stocks=8, periods=500, seed=1):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2021-01-01", periods=periods)
    rets = rng.normal(0.0004, 0.02, size=(periods, n_stocks))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index,
                        columns=[f"S{i}" for i in range(n_stocks)])


def test_without_drift_the_new_backtest_matches_the_old_one():
    prices = random_prices()
    universe = list(prices.columns)
    W_old = OLD.target_weights(prices, universe, top_n=3, lookback=60, skip=10)
    W_new = B.target_weights(prices, universe, top_n=3, lookback=60, skip=10)
    pd.testing.assert_frame_equal(W_new, W_old)
    old = OLD.backtest(prices, W_old, cost_bps=20, delay=2)
    new = B.backtest(prices, W_new, cost_bps=20, delay=2, drift=False)
    assert np.abs(new["gross"] - old["gross"]).max() < 1e-10
    assert np.abs(new["net"] - old["net"]).max() < 1e-10
    assert np.abs(new["turnover"] - old["turnover"]).max() < 1e-10


def test_contributions_add_up_to_the_gross_returns():
    prices = random_prices()
    W = B.target_weights(prices, list(prices.columns), top_n=3, lookback=60, skip=10)
    bt = B.backtest(prices, W, cost_bps=20, delay=2)
    contribution = bt.attrs["contribution"]
    assert list(contribution.index) == list(prices.columns)
    assert contribution.sum() == pytest.approx(bt["gross"].sum(), abs=1e-12)


def steady(prices_by_day: dict[str, list[float]]) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(next(iter(prices_by_day.values()))))
    return pd.DataFrame(prices_by_day, index=index, dtype=float)


def decide(prices, row, weights: dict[str, float]) -> pd.DataFrame:
    W = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    W.iloc[row] = 0.0
    for t, w in weights.items():
        W.iloc[row, prices.columns.get_loc(t)] = w
    return W


def test_weights_drift_and_the_rebalance_pays_for_the_real_trades():
    # A and B at 50% each; A gains 10% on day 3, then both are reset to 50% on day 5
    prices = steady({"A": [100, 100, 100, 110, 110, 110, 110, 110], "B": [100] * 8})
    W = decide(prices, 1, {"A": 0.5, "B": 0.5})
    W.iloc[4] = 0.0
    W.iloc[4, :] = 0.5
    bt = B.backtest(prices, W, cost_bps=20, delay=1)
    assert bt["gross"].iloc[3] == pytest.approx(0.05)
    drifted_a = 0.5 * 1.1 / 1.05                       # 0.5238...
    assert bt["turnover"].iloc[5] == pytest.approx(2 * (drifted_a - 0.5))
    assert bt["net"].iloc[5] == pytest.approx(-2 * (drifted_a - 0.5) * 20 / 1e4)


def test_cash_earns_nothing():
    prices = steady({"A": [100, 100, 100, 110, 110]})
    bt = B.backtest(prices, decide(prices, 1, {"A": 0.5}), cost_bps=0, delay=1)
    assert bt["gross"].iloc[3] == pytest.approx(0.05)


def test_a_gap_inside_a_series_carries_the_last_price():
    prices = steady({"A": [100, 100, 100, np.nan, 110, 110]})
    bt = B.backtest(prices, decide(prices, 1, {"A": 1.0}), cost_bps=0, delay=1)
    assert bt["gross"].iloc[3] == 0.0 and bt["gross"].iloc[4] == pytest.approx(0.10)


def test_a_holding_whose_prices_stop_becomes_cash_at_no_cost():
    prices = steady({"A": [100, 100, 100, 110, np.nan, np.nan, np.nan, np.nan], "B": [100] * 8})
    W = decide(prices, 1, {"A": 0.5, "B": 0.5})
    W.iloc[5] = 0.0
    W.iloc[5, 1] = 1.0                                  # next rebalance: all in B
    bt = B.backtest(prices, W, cost_bps=20, delay=1)
    assert bt["gross"].iloc[3] == pytest.approx(0.05) and bt["gross"].iloc[4:].abs().max() == 0.0
    # A was already cash: the rebalance only buys B, from about 0.476 to 1
    cash_after = 0.5 * 1.1 / 1.05
    assert bt["turnover"].iloc[6] == pytest.approx(1 - (1 - cash_after))


def test_a_bankruptcy_whose_prices_stop_loses_everything():
    prices = steady({"A": [100, 100, 100, 90, np.nan, np.nan], "B": [100] * 6})
    W = decide(prices, 1, {"A": 0.5, "B": 0.5})
    bt = B.backtest(prices, W, cost_bps=0, delay=1, bankrupt={"A"})
    weight_a = 0.5 * 0.9 / 0.95
    assert bt["gross"].iloc[4] == pytest.approx(-weight_a)
    assert bt["gross"].iloc[5] == 0.0


def test_a_bankrupt_company_that_keeps_trading_uses_its_real_prices():
    prices = steady({"A": [100, 100, 100, 90, 45, 50]})
    bt = B.backtest(prices, decide(prices, 1, {"A": 1.0}), cost_bps=0, delay=1, bankrupt={"A"})
    assert bt["gross"].iloc[4] == pytest.approx(-0.5) and bt["gross"].iloc[5] == pytest.approx(50 / 45 - 1)


def test_a_company_bought_out_becomes_cash_at_its_last_price_in_the_index():
    # Sprint-like: prices go on after it left, with a move that is not the company's own
    prices = steady({"A": [100, 100, 100, 105, 92, 93]})
    last_day = {"A": prices.index[3]}
    bt = B.backtest(prices, decide(prices, 1, {"A": 1.0}), cost_bps=0, delay=1, last_day=last_day)
    assert bt["gross"].iloc[3] == pytest.approx(0.05) and bt["gross"].iloc[4:].abs().max() == 0.0


def test_a_stock_gone_before_the_trade_day_leaves_its_slice_in_cash():
    # picked at the close of row 2, traded at the close of row 3; A's last price is row 2
    prices = steady({"A": [100, 100, 100, np.nan, np.nan, np.nan], "B": [100, 100, 100, 100, 110, 110]})
    bt = B.backtest(prices, decide(prices, 2, {"A": 0.5, "B": 0.5}), cost_bps=20, delay=2)
    assert bt["turnover"].iloc[4] == pytest.approx(0.5)          # only B is bought
    assert bt["gross"].iloc[4] == pytest.approx(0.05)


def test_only_index_members_with_a_price_and_a_signal_can_be_picked():
    prices = make_prices({"A": 0.004, "B": 0.003, "C": 0.002, "D": 0.001})
    prices.loc[prices.index[-1], "B"] = np.nan                  # no price on the last decision day
    prices.loc[prices.index[:200], "C"] = np.nan                 # too short for a 40+5 day signal at first
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    members["A"] = False                                         # best momentum, but not in the index
    W = B.target_weights(prices, ["A", "B", "C", "D"], top_n=1, lookback=40, skip=5, members=members)
    last = B.month_end_dates(prices.index)[-1]
    assert W.loc[last].idxmax() == "C"
    first_full = B.month_end_dates(prices.index)[6]
    assert W.loc[first_full].idxmax() == "B"


def test_equal_weight_holds_every_member_with_a_price():
    prices = make_prices({"A": 0.001, "B": 0.002, "C": 0.003})
    prices.loc[prices.index[-1], "C"] = np.nan
    members = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    members["A"] = False
    W = B.equal_weights(prices, ["A", "B", "C"], members)
    last = B.month_end_dates(prices.index)[-1]
    assert W.loc[last].to_dict() == {"A": 0.0, "B": 1.0, "C": 0.0}
    assert W.loc[B.month_end_dates(prices.index)[0]].to_dict() == {"A": 0.0, "B": 0.5, "C": 0.5}


def test_a_missing_price_that_comes_back_later_does_not_count_on_the_decision_day():
    """Nobody knows on the day itself whether a missing price will come back, so that cannot change the pick."""
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001})
    stocks, (day, following) = list(prices), B.month_end_dates(prices.index)[8:10]
    prices.loc[day, "A"] = np.nan                                # the best momentum, and its price is back a day later
    prices.iloc[prices.index.get_loc(following) - 5, 0] = np.nan     # a gap in its past, over by the next decision
    for history in (prices, prices.loc[:day]):                   # with the later prices and without them
        assert B.target_weights(history, stocks, top_n=1, lookback=40, skip=5).loc[day].idxmax() == "B"
        assert B.equal_weights(history, stocks).loc[day].to_dict() == {"A": 0.0, "B": 0.5, "C": 0.5}
    assert B.target_weights(prices, stocks, top_n=1, lookback=40, skip=5).loc[following].idxmax() == "A"


def test_momentum_looks_back_six_months_unless_told_otherwise():
    prices = make_prices({"EARLY": 0.0, "LATE": 0.001})          # EARLY rose a lot, but more than six months ago
    prices.loc[prices.index[100]:, "EARLY"] = 200.0
    picks = {}
    for months, options in {6: {}, 12: {"lookback": 231}}.items():
        daily, table = B.run(prices, None, prices["LATE"], first_decision=str(prices.index[-30].date()), top_n=1,
                             **options)
        picks[months] = daily[B.MOMENTUM].iloc[-1]
        assert table.loc[B.MOMENTUM, "CAGR"] == pytest.approx((1 + daily[B.MOMENTUM]).prod() ** (252 / len(daily)) - 1)
    assert picks[6] == pytest.approx(0.001) and picks[12] == pytest.approx(0.0)       # LATE, then EARLY, now flat


def test_departures_come_from_the_exit_reasons():
    index = pd.bdate_range("2020-01-01", periods=10)
    members = pd.DataFrame({"X": [True] * 4 + [False] * 6, "Y": [True] * 10, "Z": [True] * 3 + [False] * 7},
                           index=index)
    last_day, bankrupt = B.departures(members, {"X": "acquired", "Y": "", "Z": "bankruptcy"})
    assert last_day == {"X": index[3]} and bankrupt == {"Z"}


def test_tracking_compares_monthly_returns():
    index = pd.bdate_range("2013-01-01", "2014-12-31")
    fund = pd.Series(100 * 1.0003 ** np.arange(len(index)), index=index)
    ours = fund.pct_change().fillna(0.0)
    out = B.tracking(ours, fund, "2013-02", "2014-12")
    assert out["months"] == 23 and abs(out["difference_per_year"]) < 1e-12
    assert out["correlation"] == pytest.approx(1.0) or np.isnan(out["correlation"])
