"""The model's ten inputs, computed for each stock on each decision day from price and volume.

P is the adjusted close on the decision day and P(n) the adjusted close n trading days earlier.
Every input uses only data up to the decision day's close. Each one is then ranked among that
day's eligible stocks (in the index, with a price) and scaled from -0.5 to 0.5, the same way as
the labels; a missing value (too little history) becomes 0, the middle.

    input            formula                                         the effect behind it
    ret_12m          P(21) / P(252) - 1                              momentum, classic 12-1 months
    ret_6m           P(21) / P(147) - 1                              momentum, the baseline's signal
    ret_3m           P(21) / P(84) - 1                               momentum, short horizon
    ret_1m           P / P(21) - 1                                   short-term reversal
    volatility       std of daily returns, 63 days                   low-volatility effect
    beta             cov(stock, SPY) / var(SPY), 252 days            low-beta effect
    max_gain         largest daily return, 21 days                   "lottery" stocks
    from_high        P / highest adjusted close in 252 days          nearness to the yearly high
    trading_value    median dollar volume, 63 days                   size and liquidity
    volume_trend     mean dollar volume 21 days / 252 days           attention, volume shocks
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mvm.engine import baseline as B

INPUTS = ["ret_12m", "ret_6m", "ret_3m", "ret_1m", "volatility", "beta",
          "max_gain", "from_high", "trading_value", "volume_trend"]
VOLUME_SHARE = 0.8      # a dollar-volume window needs 80% of its days (volume gaps are not filled)


def raw_inputs(prices: pd.DataFrame, dollar_volume: pd.DataFrame, market: pd.Series, days) -> dict:
    """Each input's raw value on the given days: {input: days x stocks}.

    Rolling windows end on the day itself, and shifts look back, so nothing after a day is used.
    The full daily panels are computed one at a time and only the requested days are kept.
    """
    days = pd.DatetimeIndex(days)
    px = B.carry_gaps(prices)
    r = px.pct_change()
    m = market.reindex(px.index).ffill().pct_change()
    dv = dollar_volume.reindex(index=px.index, columns=px.columns)
    keep = lambda panel: panel.reindex(days)
    out = {
        "ret_12m": keep(px.shift(21) / px.shift(252) - 1),
        "ret_6m": keep(px.shift(21) / px.shift(147) - 1),
        "ret_3m": keep(px.shift(21) / px.shift(84) - 1),
        "ret_1m": keep(px / px.shift(21) - 1),
        "volatility": keep(r.rolling(63).std()),
        "beta": keep(r.rolling(252).cov(m) / m.rolling(252).var().to_numpy()[:, None]),
        "max_gain": keep(r.rolling(21).max()),
        "from_high": keep(px / px.rolling(252).max()),
        "trading_value": keep(dv.rolling(63, min_periods=int(63 * VOLUME_SHARE)).median()),
        "volume_trend": keep(dv.rolling(21, min_periods=int(21 * VOLUME_SHARE)).mean()
                             / dv.rolling(252, min_periods=int(252 * VOLUME_SHARE)).mean()),
    }
    return out


def scaled_ranks(values: pd.Series) -> pd.Series:
    """Rank among the given stocks and scale from -0.5 to 0.5; a missing value becomes 0."""
    n = values.notna().sum()
    if n < 2:
        return pd.Series(0.0, index=values.index)
    return ((values.rank(method="average") - 1) / (n - 1) - 0.5).fillna(0.0)


class Features:
    """features(d): the eligible stocks of decision day d, one column per input, ranked and scaled.

    Built once for all decision days. Each day's table is kept the first time it is asked for,
    because the walk-forward test needs the same months again at every retraining. extra adds more
    raw inputs, {name: decision days x stocks}, after the ten; danger.py adds past swings.
    """

    def __init__(self, prices: pd.DataFrame, dollar_volume: pd.DataFrame, market: pd.Series,
                 allowed: pd.DataFrame, extra: dict | None = None):
        self.allowed = allowed.astype(bool)
        raw = raw_inputs(prices, dollar_volume, market, allowed.index)
        self.raw = {**{k: raw[k] for k in INPUTS}, **(extra or {})}
        self.ranked = {}                    # day -> its finished table

    def raw_table(self, d) -> pd.DataFrame:
        """The raw (unranked) inputs of day d's eligible stocks."""
        stocks = self.allowed.columns[self.allowed.loc[d].to_numpy()]
        return pd.DataFrame({k: v.loc[d, stocks] for k, v in self.raw.items()})

    def __call__(self, d) -> pd.DataFrame:
        if d not in self.ranked:
            self.ranked[d] = self.raw_table(d).apply(scaled_ranks)
        return self.ranked[d].copy()
