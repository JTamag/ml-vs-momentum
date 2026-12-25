"""Tests for the model's ten inputs: each formula, no peeking, ranking and missing values."""
import numpy as np
import pandas as pd
import pytest

from mvm.engine import features as F

DAYS = pd.bdate_range("2019-01-01", periods=400)
LAST = DAYS[-1]


def steady(g, start=100.0):
    return pd.Series(start * (1 + g) ** np.arange(len(DAYS)), index=DAYS)


def inputs_on(prices, market, dv=None, day=LAST):
    dv = dv if dv is not None else pd.DataFrame(1e6, index=prices.index, columns=prices.columns)
    raw = F.raw_inputs(prices, dv, market, [day])
    return pd.DataFrame({k: v.loc[day] for k, v in raw.items()})


def test_returns_volatility_high_and_largest_gain_follow_their_formulas():
    g = 0.001
    prices = pd.DataFrame({"A": steady(g)})
    out = inputs_on(prices, steady(0.0005)).loc["A"]
    assert out["ret_12m"] == pytest.approx((1 + g) ** (252 - 21) - 1)
    assert out["ret_6m"] == pytest.approx((1 + g) ** (147 - 21) - 1)
    assert out["ret_3m"] == pytest.approx((1 + g) ** (84 - 21) - 1)
    assert out["ret_1m"] == pytest.approx((1 + g) ** 21 - 1)
    assert out["volatility"] == pytest.approx(0.0, abs=1e-12)        # the same return every day
    assert out["max_gain"] == pytest.approx(g)
    assert out["from_high"] == pytest.approx(1.0)                    # always at its high


def test_beta_measures_how_much_a_stock_moves_with_the_market():
    rng = np.random.default_rng(0)
    m = rng.normal(0.0005, 0.01, len(DAYS))
    market = pd.Series(100 * np.cumprod(1 + m), index=DAYS)
    prices = pd.DataFrame({"TWICE": 100 * np.cumprod(1 + 2 * m),
                           "OWN": 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(DAYS)))}, index=DAYS)
    out = inputs_on(prices, market)
    assert out.loc["TWICE", "beta"] == pytest.approx(2.0)
    assert abs(out.loc["OWN", "beta"]) < 0.2


def test_trading_value_and_volume_trend():
    prices = pd.DataFrame({"A": steady(0.0), "B": steady(0.0)})
    dv = pd.DataFrame({"A": 1e6, "B": 1e6}, index=DAYS)
    dv.loc[DAYS[-21:], "B"] = 3e6                                     # B's volume tripled last month
    out = inputs_on(prices, steady(0.0), dv)
    assert out.loc["A", "trading_value"] == 1e6 and out.loc["A", "volume_trend"] == pytest.approx(1.0)
    assert out.loc["B", "volume_trend"] == pytest.approx(3e6 / ((231 * 1e6 + 21 * 3e6) / 252))


def test_nothing_after_the_day_is_used():
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(DAYS), 5)), axis=0),
                          index=DAYS, columns=list("ABCDE"))
    market = prices.mean(axis=1)
    dv = pd.DataFrame(rng.uniform(1e6, 2e6, prices.shape), index=DAYS, columns=prices.columns)
    day = DAYS[300]
    before = inputs_on(prices, market, dv, day)
    later = prices.index > day
    p2, m2, dv2 = prices.copy(), market.copy(), dv.copy()
    p2.loc[later] *= 3
    m2.loc[later] *= 0.5
    dv2.loc[later] *= 10
    pd.testing.assert_frame_equal(before, inputs_on(p2, m2, dv2, day))


def test_inputs_are_ranked_from_minus_half_to_half_and_missing_values_sit_in_the_middle():
    out = F.scaled_ranks(pd.Series({"A": 1.0, "B": 3.0, "C": 2.0, "D": np.nan}))
    assert out.to_dict() == {"A": -0.5, "B": 0.5, "C": 0.0, "D": 0.0}


def test_features_cover_only_the_stocks_that_could_be_picked():
    rng = np.random.default_rng(2)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(DAYS), 4)), axis=0),
                          index=DAYS, columns=list("ABCD"))
    prices.loc[DAYS[:300], "D"] = np.nan                               # D is too new for most inputs
    allowed = pd.DataFrame(True, index=[LAST], columns=prices.columns)
    allowed["A"] = False                                               # not in the index that day
    feats = F.Features(prices, prices * 1e4, prices.mean(axis=1), allowed)
    table = feats(LAST)
    assert list(table.index) == ["B", "C", "D"] and list(table.columns) == F.INPUTS
    assert table.abs().max().max() <= 0.5
    assert table.loc["D", "ret_12m"] == 0.0                            # no 252-day history: the middle


def test_each_days_table_is_worked_out_once_and_cannot_be_changed_from_outside(monkeypatch):
    rng = np.random.default_rng(4)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(DAYS), 4)), axis=0),
                          index=DAYS, columns=list("ABCD"))
    allowed = pd.DataFrame(True, index=[LAST], columns=prices.columns)
    feats = F.Features(prices, prices * 1e4, prices.mean(axis=1), allowed)
    first = feats(LAST)
    expected = first.copy()
    first.loc["A"] = 99.0                                              # only the caller's copy changes
    monkeypatch.setattr(feats, "raw_table", None)                      # working it out again would fail
    pd.testing.assert_frame_equal(feats(LAST), expected)


def test_extra_inputs_come_after_the_ten_and_are_ranked_the_same_way():
    rng = np.random.default_rng(5)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(DAYS), 4)), axis=0),
                          index=DAYS, columns=list("ABCD"))
    allowed = pd.DataFrame(True, index=[LAST], columns=prices.columns)
    allowed["A"] = False
    more = {"swing": pd.DataFrame([[9.0, 3.0, 1.0, np.nan]], index=[LAST], columns=prices.columns)}
    args = prices, prices * 1e4, prices.mean(axis=1), allowed
    table = F.Features(*args, extra=more)(LAST)
    assert list(table.columns) == [*F.INPUTS, "swing"]
    assert table["swing"].to_dict() == {"B": 0.5, "C": -0.5, "D": 0.0}
    pd.testing.assert_frame_equal(table[F.INPUTS], F.Features(*args)(LAST))        # the ten do not change
