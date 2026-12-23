"""The backtest functions as they were before step 3, copied unchanged from baseline.py.

Kept only so tests can check that the new backtest, with drift switched off, gives the
same daily returns as the old one.
"""
import numpy as np
import pandas as pd


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last day of each calendar month present in the index"""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)


def momentum_signal(prices: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return from (t-skip-lookback) to (t-skip). Uses only data up to day t"""
    return prices.shift(skip) / prices.shift(skip + lookback) - 1


def target_weights(prices, universe, top_n, lookback, skip, benchmark=None, trend_window=None):
    """Weights decided at the close of each month-end. NaN on all other days."""
    mom = momentum_signal(prices[universe], lookback, skip)
    trend_ok = None

    if benchmark is not None and trend_window:
        b = prices[benchmark]
        trend_ok = b > b.rolling(trend_window).mean()

    W = pd.DataFrame(np.nan, index=prices.index, columns=universe)
    for d in month_end_dates(prices.index):
        W.loc[d] = 0.0
        if trend_ok is not None and not trend_ok.loc[d]:
            continue  # downtrend : opt for cash
        scores = mom.loc[d].dropna()
        if len(scores) < top_n:
            continue  # not enough info : opt for cash
        W.loc[d, scores.nlargest(top_n).index] = 1.0 / top_n

    return W


def backtest(prices: pd.DataFrame, W: pd.DataFrame, cost_bps: float, delay: int) -> pd.DataFrame:
    """Daily gross and net returns.
    Weights chosen at the close of day t only become positions `delay` rows later
    (shift), so the strategy never trades on information it would not have had.
    """
    rets = prices[W.columns].pct_change().fillna(0.0)
    pos = W.ffill().fillna(0.0).shift(delay).fillna(0.0)
    gross = (pos * rets).sum(axis=1)
    turnover = pos.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover * cost_bps / 1e4
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})
