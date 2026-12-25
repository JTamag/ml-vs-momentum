"""The plan's report for a model run through the walk-forward test (step 6).

ic_summary()    how well the scores ranked next month's results: the average monthly rank
                correlation, the share of months above zero and its t-statistic
fifth_of()      the stocks of one month split into five groups by score
fifth_weights() the same groups every month as portfolios, each equally weighted
model_report()  everything for one model's predictions: rank correlation, fifths before costs,
                the top 50 after costs of 10, 20 and 40 bps, the top 50 without the stock that
                added the most, and 90% ranges against equal weight and momentum
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import inference as I
from mvm.engine import walkforward as WF

COSTS_BPS = (10, 20, 40)
GROUPS = 5


def ic_summary(scores: pd.Series) -> pd.Series:
    """Monthly rank correlations summed up. The t-statistic is the average divided by its
    standard error (std / sqrt(months)); about 2 or more is the usual bar for 'not luck'."""
    s = scores.dropna()
    n, sd = len(s), s.std()
    return pd.Series({"months": n, "average": s.mean(), "months_positive": (s > 0).mean(),
                      "t_stat": s.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan})


def fifth_of(scores: pd.Series, groups: int = GROUPS) -> pd.Series:
    """Each stock's group: 0 for the lowest scores up to groups - 1, all of equal size."""
    return ((scores.rank(method="first") - 1) * groups // len(scores)).astype(int)


def fifth_weights(predictions: pd.DataFrame, allowed: pd.DataFrame, index: pd.DatetimeIndex,
                  groups: int = GROUPS) -> list[pd.DataFrame]:
    """One weight table per group, lowest scores first. On each decision day the allowed stocks
    with a score are ranked and cut into groups of equal size, each stock equally weighted."""
    out = [pd.DataFrame(np.nan, index=index, columns=predictions.columns) for _ in range(groups)]
    for d in predictions.index:
        ok = allowed.loc[d].reindex(predictions.columns, fill_value=False).astype(bool)
        scores = predictions.loc[d][ok].dropna()
        group = fifth_of(scores, groups)
        for g in range(groups):
            names = group.index[group == g]
            out[g].loc[d] = 0.0
            if len(names):
                out[g].loc[d, names] = 1.0 / len(names)
    return out


def model_report(predictions: pd.DataFrame, labels: pd.DataFrame, prices: pd.DataFrame,
                 allowed: pd.DataFrame, others: pd.DataFrame, last_day: dict | None = None,
                 bankrupt=(), end=None, top_n: int = C.TOP_N, resamples: int = I.RESAMPLES,
                 cash: pd.Series | None = None) -> dict:
    """The plan's report for one model.

    predictions: one row per test decision (walk_forward's output). labels: next month's
    results for the rank correlation. others: daily returns after costs of the strategies to
    compare with (columns such as equal weight and momentum), covering the same days.
    Returns run from the first day the first decision earns (its row + DELAY) to end, by
    default the last price; every portfolio goes through the step 3 backtest. With cash, the
    Sharpe ratios use the returns minus cash (baseline.perf_stats).
    """
    end = pd.Timestamp(end) if end is not None else prices.index[-1]
    prices = prices.loc[:end]
    index = prices.index
    start = index[index.get_loc(predictions.index[0]) + C.DELAY]
    exits = dict(last_day=last_day, bankrupt=bankrupt)

    def run(W, cost_bps):
        bt = B.backtest(prices, W, cost_bps, C.DELAY, **exits)
        return bt.loc[start:], bt.attrs["contribution"]

    ic = ic_summary(WF.monthly_scores(predictions, labels))

    fifths = {}
    for g, W in enumerate(fifth_weights(predictions, allowed, index), start=1):
        name = f"fifth {g}" + (" (lowest)" if g == 1 else " (highest)" if g == GROUPS else "")
        fifths[name] = B.perf_stats(run(W, 0.0)[0]["gross"])["CAGR"]

    W = WF.top_weights(predictions, allowed, index, top_n)
    bt, contribution = run(W, 0.0)
    costs = {"no costs": B.perf_stats(bt["gross"], bt["turnover"], cash)}
    at_cost = {c: run(W, c)[0] for c in COSTS_BPS}
    for c, bt in at_cost.items():
        costs[f"{c} bps"] = B.perf_stats(bt["net"], bt["turnover"], cash)

    best = contribution.idxmax()                    # rebuilt without it, with no retraining
    W_without = WF.top_weights(predictions.drop(columns=best), allowed, index, top_n)
    bt = run(W_without, C.COST_BPS_PER_SIDE)[0]
    without = B.perf_stats(bt["net"], bt["turnover"], cash)

    main = at_cost[C.COST_BPS_PER_SIDE]
    model = main["net"]
    rows = [{"strategy": "model", "versus": v,
             **I.compare(model, others[v].reindex(model.index), resamples=resamples, cash=cash)}
            for v in others.columns]
    ranges = pd.DataFrame(rows, columns=I.COLUMNS)
    return {"ic": ic, "fifths": pd.Series(fifths), "costs": pd.DataFrame(costs).T,
            "best_stock": best, "best_contribution": float(contribution[best]),
            "without_best": pd.Series(without), "ranges": ranges, "daily": model, "backtest": main}


def verdict(ranges: pd.DataFrame) -> str:
    """The plan's rule: the model counts as better only if its Sharpe after costs beats both
    equal weight and momentum, with both 90% ranges fully above zero. If only one range is,
    say which comparison it won; if neither is, there is no evidence that the model helps."""
    won = ranges.loc[ranges["sharpe_low"] > 0, "versus"].tolist()
    lost = [v for v in ranges["versus"] if v not in won]
    if not lost:
        return f"better: its Sharpe beats {' and '.join(won)}, with every 90% range fully above zero"
    if won:
        return (f"better than {' and '.join(won)} only (90% range fully above zero); "
                f"not shown against {' and '.join(lost)}")
    return "no evidence that the model helps: no 90% range of the Sharpe difference is fully above zero"
