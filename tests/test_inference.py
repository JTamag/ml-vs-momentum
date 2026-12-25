"""Tests for the 90% ranges: circular block bootstrap of differences between two strategies."""
import numpy as np
import pandas as pd
import pytest

from mvm.engine import baseline as B
from mvm.engine import inference as I


def daily(seed, n=600, mean=0.0004, sd=0.01):
    index = pd.bdate_range("2013-01-03", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, n), index=index)


def test_resamples_are_blocks_of_consecutive_days_that_wrap_around():
    starts = np.array([[8, 0, 5]])
    days = I.resampled_days(starts, n=10, block=4)
    assert days.shape == (1, 10)
    assert days[0].tolist() == [8, 9, 0, 1, 0, 1, 2, 3, 5, 6]


def test_sharpe_and_yearly_return_match_perf_stats():
    r = daily(1)
    stats = B.perf_stats(r)
    assert I.sharpe(r.to_numpy()) == pytest.approx(stats["Sharpe"])
    assert I.cagr(r.to_numpy()) == pytest.approx(stats["CAGR"])


def test_the_same_series_differs_by_nothing_in_every_resample():
    r = daily(2)
    out = I.compare(r, r, resamples=200)
    assert out["sharpe_diff"] == 0.0 and out["sharpe_low"] == 0.0 and out["sharpe_high"] == 0.0
    assert out["cagr_low"] == 0.0 and out["cagr_high"] == 0.0


def test_a_clearly_better_strategy_has_a_range_above_zero():
    b = daily(3)
    a = b + 0.0008                                   # about 20 points a year better, every day
    out = I.compare(a, b, resamples=500)
    assert 0 < out["cagr_low"] <= out["cagr_diff"] <= out["cagr_high"]
    assert out["sharpe_low"] > 0


def test_noise_alone_gives_a_range_that_includes_zero():
    out = I.compare(daily(4), daily(5), resamples=500)
    assert out["sharpe_low"] < 0 < out["sharpe_high"]


def test_the_range_is_reproducible_with_the_seed():
    a, b = daily(6), daily(7)
    assert I.compare(a, b, resamples=300) == I.compare(a, b, resamples=300)
    assert I.compare(a, b, resamples=300, seed=1) != I.compare(a, b, resamples=300)


def test_chunks_do_not_change_the_result():
    a, b = daily(8), daily(9)
    assert I.compare(a, b, resamples=300, chunk=7) == I.compare(a, b, resamples=300, chunk=300)


def test_the_comparison_table_has_the_plans_columns():
    frame = pd.DataFrame({"M": daily(10), "EW": daily(11), "SPY": daily(12)})
    table = I.comparison_table(frame, "M", ["EW", "SPY"], resamples=100)
    assert list(table.columns) == ["strategy", "versus", "sharpe_diff", "sharpe_low", "sharpe_high",
                                   "cagr_diff", "cagr_low", "cagr_high", "block_days", "resamples", "seed"]
    assert table["versus"].tolist() == ["EW", "SPY"]
    assert (table[["block_days", "resamples", "seed"]].iloc[0] == [21, 100, 0]).all()


def test_cash_is_subtracted_in_the_sharpe_ratios_and_nowhere_else():
    a, b = daily(13), daily(14)
    cash = pd.Series(np.linspace(0, 0.0002, len(a)), index=a.index)
    out, plain, by_hand = (I.compare(a, b, resamples=200, cash=cash), I.compare(a, b, resamples=200),
                           I.compare(a - cash, b - cash, resamples=200))
    for part in ("diff", "low", "high"):
        assert out[f"sharpe_{part}"] == pytest.approx(by_hand[f"sharpe_{part}"])
        assert out[f"sharpe_{part}"] != plain[f"sharpe_{part}"]
        assert out[f"cagr_{part}"] == plain[f"cagr_{part}"]


def test_a_day_without_a_cash_rate_is_an_error():
    r = daily(15)
    with pytest.raises(ValueError, match="no cash rate for 1 of the 600 days"):
        I.over_cash(r, pd.Series(0.0001, index=r.index[1:]))


def test_the_range_of_a_monthly_average():
    rng = np.random.default_rng(16)
    months = pd.Series(rng.normal(0.05, 0.1, 131))
    average, low, high = I.mean_range(months, block=6)
    assert average == pytest.approx(months.mean())
    by_hand = 1.645 * months.std() / np.sqrt(131)                    # months that are unrelated: the usual formula
    assert average - low == pytest.approx(by_hand, rel=0.15) and high - average == pytest.approx(by_hand, rel=0.15)
    assert I.mean_range(months, block=6) == (average, low, high)     # the same seed, the same range
    runs = pd.Series(np.repeat(rng.normal(0, 0.1, 22), 6))           # six equal months in a row
    assert np.ptp(I.mean_range(runs, block=6)[1:]) > 1.5 * np.ptp(I.mean_range(runs, block=1)[1:])
