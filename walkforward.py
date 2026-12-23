"""Walk-forward test: retrain each December on earlier months only, then use that model for a year.

What a model predicts: for decision day d and the next decision day e, each stock's return from
the close after d to the close after e (the backtest's two-day delay), ranked among the stocks
that could be picked on d and scaled from -0.5 to 0.5. If prices stop in between, the backtest's
rules apply: cash at the last price, a bankruptcy loses everything, a company bought out is cash
from its last day in the index.

The gap: a month is used for training only once its result is known, on the close after e. A
model trained on 31 December 2012 can use the decision of 31 October 2012 (known 3 December),
but not 30 November (known 2 January).

Months: training starts with the decision of 31 January 2008. The model trained at the end of a
December makes that decision and the next eleven: tests run from 31 December 2012 to 30 November
2023, so returns cover January 2013 to December 2023. The decision of 29 December 2023 belongs
to the final check (step 7).

Score: the Spearman rank correlation between prediction and result, each month, then averaged.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import baseline as B
import config as C

TRAIN_START = "2008-01-31"
FIRST_TEST = C.FIRST_DECISION            # 31 December 2012
LAST_TEST = "2023-11-30"


def decision_days(index: pd.DatetimeIndex, start: str = TRAIN_START) -> pd.DatetimeIndex:
    """Month-end decision days from start (the last trading day of each month)."""
    days = B.month_end_dates(index)
    return days[days >= pd.Timestamp(start)]


def eligible(prices: pd.DataFrame, members: pd.DataFrame | None, decisions) -> pd.DataFrame:
    """True where a stock could be picked on a decision day: a price that day and, with members, in the index."""
    px = B.carry_gaps(prices)
    return pd.DataFrame({d: B._eligible(px, d, members) for d in decisions}).T


def forward_returns(prices: pd.DataFrame, decisions, delay: int = C.DELAY,
                    last_day: dict | None = None, bankrupt=()) -> pd.DataFrame:
    """For each decision d and the next one e: each stock's return from the close after d to the
    close after e (rows d + delay .. e + delay - 1), with the backtest's rules for prices that stop."""
    R, _ = B.holding_returns(prices, last_day, bankrupt)
    growth = np.log1p(R.clip(lower=-1 + 1e-12)).cumsum()            # log growth up to each day's close
    pos = [prices.index.get_loc(d) for d in decisions]
    out = {}
    for d, i, j in zip(decisions, pos, pos[1:]):
        a, b = i + delay - 1, j + delay - 1                          # buy at close a, sell at close b
        if b < len(prices):
            out[d] = np.expm1(growth.iloc[b] - growth.iloc[a])
    return pd.DataFrame(out).T.reindex(columns=prices.columns)


def rank_scale(values: pd.DataFrame, allowed: pd.DataFrame) -> pd.DataFrame:
    """Rank each row among its allowed stocks and scale from -0.5 to 0.5 (NaN elsewhere)."""
    v = values.where(allowed.reindex_like(values).fillna(False).astype(bool))
    n = v.notna().sum(axis=1)
    r = v.rank(axis=1, method="average")
    return (r.sub(1).div((n - 1).where(n > 1), axis=0) - 0.5)


def known_on(decisions, index: pd.DatetimeIndex, delay: int = C.DELAY) -> pd.Series:
    """The day each decision's result is known: the close after the next decision day."""
    pos = [index.get_loc(d) for d in decisions]
    out = {d: index[j + delay - 1] for d, j in zip(decisions, pos[1:]) if j + delay - 1 < len(index)}
    return pd.Series(out)


def retrain_days(decisions, first: str = FIRST_TEST, last: str = LAST_TEST) -> list[pd.Timestamp]:
    """December decision days from first to last: each one starts a new model."""
    return [d for d in decisions if d.month == 12 and pd.Timestamp(first) <= d <= pd.Timestamp(last)]


def walk_forward(fit: Callable, predict: Callable, features: Callable[[pd.Timestamp], pd.DataFrame],
                 labels: pd.DataFrame, decisions, index: pd.DatetimeIndex,
                 first: str = FIRST_TEST, last: str = LAST_TEST) -> pd.DataFrame:
    """Predictions for every test decision, one row per decision.

    features(d) gives a stock-by-input table for decision d. fit(X, y) trains on stacked rows of
    the months already known, indexed by (decision, stock) so a model can tell the months
    apart; predict(model, X) scores one decision's stocks. Each December's model makes that
    decision and the next eleven, up to last.
    """
    known = known_on(decisions, index)
    tests = [d for d in decisions if pd.Timestamp(first) <= d <= pd.Timestamp(last)]
    starts = retrain_days(decisions, first, last)
    out = {}
    for k, start in enumerate(starts):
        until = starts[k + 1] if k + 1 < len(starts) else pd.Timestamp(last) + pd.Timedelta(days=1)
        months = [d for d in labels.index if d in known.index and known[d] <= start]
        X, y, used = [], [], []
        for d in months:
            row = labels.loc[d].dropna()
            if len(row):
                X.append(features(d).reindex(row.index))
                y.append(row)
                used.append(d)
        keys = dict(keys=used, names=["decision", "stock"])
        model = fit(pd.concat(X, **keys) if X else None, pd.concat(y, **keys) if y else None)
        for d in tests:
            if start <= d < until:
                out[d] = predict(model, features(d))
    return pd.DataFrame(out).T


def monthly_scores(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    """Spearman rank correlation between prediction and result, for each month with both."""
    out = {}
    for d in predictions.index:
        if d in labels.index:
            both = pd.concat([predictions.loc[d], labels.loc[d]], axis=1).dropna()
            if len(both) > 2:
                out[d] = both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())
    return pd.Series(out, dtype=float)


def top_weights(predictions: pd.DataFrame, allowed: pd.DataFrame, index: pd.DatetimeIndex,
                top_n: int = C.TOP_N) -> pd.DataFrame:
    """The top_n predictions among allowed stocks, equally weighted, on each decision day (NaN elsewhere)."""
    W = pd.DataFrame(np.nan, index=index, columns=predictions.columns)
    for d in predictions.index:
        scores = predictions.loc[d][allowed.loc[d].reindex(predictions.columns, fill_value=False).astype(bool)].dropna()
        W.loc[d] = 0.0
        if len(scores) >= top_n:
            W.loc[d, scores.nlargest(top_n).index] = 1.0 / top_n
    return W


def momentum_through_walk_forward(prices: pd.DataFrame, members: pd.DataFrame | None,
                                  first: str = FIRST_TEST, last: str = LAST_TEST,
                                  top_n: int = C.TOP_N) -> pd.DataFrame:
    """Momentum as a 'model' that learns nothing: its prediction is the momentum signal.

    Its weights must match baseline.target_weights for the same months (step 5's check).
    """
    px = B.carry_gaps(prices)
    mom = B.momentum_signal(px, C.LOOKBACK, C.SKIP)
    decisions = decision_days(prices.index)
    allowed = eligible(prices, members, decisions)
    labels = forward_returns(prices, decisions)
    preds = walk_forward(lambda X, y: None, lambda model, X: X["momentum"],
                         lambda d: pd.DataFrame({"momentum": mom.loc[d]}),
                         labels, decisions, prices.index, first, last)
    return top_weights(preds, allowed, prices.index, top_n)


def main() -> None:
    """Step 5's check on the real data: momentum through the walk-forward test against the backtest.

    Prints only the largest daily difference between the two (no strategy results).
    """
    import data as D
    adj, members, last_day, bankrupt = B.load_members()
    W = momentum_through_walk_forward(adj, members)
    wf = B.backtest(adj, W, C.COST_BPS_PER_SIDE, C.DELAY, last_day=last_day, bankrupt=bankrupt)["net"]
    daily, _ = B.run(adj, members, D.benchmark_prices(C.BENCHMARK), None, last_day, bankrupt,
                     first_decision=C.FIRST_DECISION)
    diff = (wf.reindex(daily.index) - daily[B.MOMENTUM]).abs()
    print(f"Momentum through the walk-forward test against the backtest, {daily.index[0].date()} to "
          f"{daily.index[-1].date()}: largest daily difference {diff.max():.1e} over {len(diff)} days "
          f"({'the same' if diff.max() < 1e-10 else 'DIFFERENT'})")


if __name__ == "__main__":
    main()
