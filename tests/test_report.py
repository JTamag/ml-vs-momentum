"""Tests for the model report (made-up data only)."""
import numpy as np
import pandas as pd
import pytest

from mvm.engine import baseline as B
from mvm.engine import report as R
from mvm.engine import walkforward as WF


def made_up(n_stocks=60, seed=0):
    index = pd.bdate_range("2008-01-01", "2010-12-31")
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.02, size=(len(index), n_stocks))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index,
                        columns=[f"S{i:03d}" for i in range(n_stocks)])


def setup(prices):
    decisions = WF.decision_days(prices.index, start="2008-01-31")
    allowed = WF.eligible(prices, None, decisions)
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), allowed)
    perfect = labels.loc["2009-01-01":].dropna(how="all")          # a model that knows next month
    eq = B.backtest(prices, B.equal_weights(prices, list(prices.columns)), 20, 2)["net"]
    others = pd.DataFrame({"Equal weight": eq, "Momentum": eq.shift(1).fillna(0.0)})
    return allowed, labels, perfect, others


def test_ic_summary_by_hand():
    s = R.ic_summary(pd.Series([0.1, -0.05, 0.2, 0.0]))
    assert s["months"] == 4 and s["average"] == pytest.approx(0.0625)
    assert s["months_positive"] == 0.5                                  # 0.0 is not above zero
    assert s["t_stat"] == pytest.approx(0.0625 / np.std([0.1, -0.05, 0.2, 0.0], ddof=1) * 2)


def test_fifths_cut_the_ranked_stocks_into_equal_groups():
    d = pd.Timestamp("2010-01-29")
    index = pd.DatetimeIndex([pd.Timestamp("2010-01-28"), d])
    names = [f"S{i}" for i in range(12)]
    predictions = pd.DataFrame([list(range(1, 11)) + [99.0, np.nan]], index=[d], columns=names)
    allowed = pd.DataFrame([[True] * 10 + [False, True]], index=[d], columns=names)   # S10 not allowed
    groups = R.fifth_weights(predictions, allowed, index)
    assert groups[0].loc[d, ["S0", "S1"]].tolist() == [0.5, 0.5]       # the two lowest scores
    assert groups[4].loc[d, ["S8", "S9"]].tolist() == [0.5, 0.5]       # the two highest
    assert all(g.loc[d, ["S10", "S11"]].eq(0).all() for g in groups)   # not allowed, no score
    assert all(g.loc[d].sum() == pytest.approx(1.0) for g in groups)
    assert groups[0].loc[index[0]].isna().all()                          # no decision that day


def test_a_model_that_knows_the_future_steps_up_through_the_fifths():
    prices = made_up()
    allowed, labels, perfect, others = setup(prices)
    out = R.model_report(perfect, labels, prices, allowed, others, top_n=10, resamples=200)
    assert out["ic"]["average"] == pytest.approx(1.0)
    f = out["fifths"].to_numpy()
    assert (np.diff(f) > 0).all() and list(out["fifths"].index)[0] == "fifth 1 (lowest)"
    cagr = out["costs"]["CAGR"]
    assert cagr["no costs"] > cagr["10 bps"] > cagr["20 bps"] > cagr["40 bps"]
    assert list(out["ranges"]["versus"]) == ["Equal weight", "Momentum"]
    assert out["daily"].index[0] == prices.index[prices.index.get_loc(perfect.index[0]) + 2]


def test_without_the_best_stock_removes_the_one_that_added_the_most():
    prices = made_up(seed=1)
    jump = prices.index.get_loc(pd.Timestamp("2009-06-15"))
    prices.iloc[jump:, 0] *= 3.0                                          # S000 triples in one day
    allowed, labels, perfect, others = setup(prices)
    out = R.model_report(perfect, labels, prices, allowed, others, top_n=10, resamples=200)
    assert out["best_stock"] == "S000" and out["best_contribution"] > 0.1
    assert out["without_best"]["CAGR"] < out["costs"].loc["20 bps", "CAGR"]


def test_the_report_stops_at_end():
    prices = made_up(seed=2)
    allowed, labels, perfect, others = setup(prices)
    out = R.model_report(perfect.loc[:"2009-11-30"], labels, prices, allowed, others,
                         end="2009-12-31", top_n=10, resamples=200)
    assert out["daily"].index[-1] == pd.Timestamp("2009-12-31")


def test_the_verdict_follows_the_plans_rule():
    def ranges(lows):
        return pd.DataFrame({"versus": ["Equal weight", "Momentum"], "sharpe_low": lows})
    assert R.verdict(ranges([0.01, 0.02])).startswith("better: its Sharpe beats Equal weight and Momentum")
    assert R.verdict(ranges([0.01, -0.02])).startswith("better than Equal weight only")
    assert R.verdict(ranges([-0.01, -0.02])).startswith("no evidence that the model helps")
    assert R.verdict(ranges([0.0, 0.3])).startswith("better than Momentum only")      # touching zero is not above it


def test_cash_changes_only_the_sharpe_ratios_of_the_report():
    prices = made_up(seed=3)
    allowed, labels, perfect, others = setup(prices)
    plain, out = (R.model_report(perfect, labels, prices, allowed, others, top_n=10, resamples=200, cash=cash)
                  for cash in (None, pd.Series(0.0002, index=prices.index)))
    assert (out["costs"].pop("Sharpe") < plain["costs"].pop("Sharpe")).all()
    pd.testing.assert_frame_equal(out["costs"], plain["costs"])
    assert out["without_best"]["Sharpe"] < plain["without_best"]["Sharpe"]
    assert (out["ranges"]["sharpe_diff"] != plain["ranges"]["sharpe_diff"]).all()
    assert out["ranges"]["cagr_diff"].equals(plain["ranges"]["cagr_diff"])
