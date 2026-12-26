"""The paper's numbers that no other file shows, so that anyone can check them.

This script starts from what the earlier runs saved in results/ and works out, with 90% and 95% ranges:

    winners                   the average score of ridge and LightGBM on the S&P 500 stocks
    danger                    the average score of the five rankings, each one minus the standard formula (HAR), and
                              LightGBM minus ridge, which was compared after the results were known
    industries                the average score of ridge and LightGBM on the industry groups, and how much it fell
                              from the first period to the second
    before costs              what every strategy on the stocks earned a year before costs, and the Sharpe ratio of
                              ridge and of LightGBM minus that of equal weight
    after costs               the same two Sharpe ratios after costs
    industries before costs   what every strategy on the industry groups earned a year before costs
    industries after costs    ridge's Sharpe ratio minus that of equal weight, and momentum over 12 months since 2000
    training                  how well each ridge model of experiment 4 scored on the very months it had learned from

It prints them and saves them in results/paper_numbers.csv, one number per row. low and high are the ends of the
90% range, low_95 and high_95 those of the 95% range. Both come from the same resamples, drawn as in inference.py.
The columns first, last and count say which months or days are behind the number; a month goes by the day of its
decision. The decision of 30 November 2023 has no score, because its result came in January 2024, after the first
period.

It is not an experiment, so it gets no number. Like explain.py, it reads the saved results of the final years,
but it runs no final test again, and it does not train or predict on those years.

The industry years after January 2000 were kept for one final run. This script opens them again, only for the
simple rules, which learn nothing: momentum and equal weight. The models' returns are the saved ones. Momentum
over 12 months was not part of that run. It was worked out for the paper on 26 December 2026, after every other
result was known, so its rows since 2000 say "added later".

The cash rate and the industry returns are free files from Kenneth French's website. Only the training part needs
more: it trains ridge again on the months behind experiment 4, January 2008 to October 2022. That takes the price
files of the saved runs, which are not in this repo. Without them, the script prints all the other numbers and
saves nothing.

Run: python -m mvm.experiments.paper_numbers   about a minute; downloads the two free files (4 MB) the first time
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import experiment as E
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import walkforward as WF
from mvm.experiments import danger as DG
from mvm.experiments import industries as IND
from mvm.experiments import replay as RP
from mvm.sources import data as D
from mvm.sources import universe as U

STOCKS = ("2013 to 2023", "2024 to 2026")                    # the two periods of the S&P 500 stocks
INDUSTRIES = ("1950 to 1999", "2000 to 2026")
INDUSTRY_RUNS = ("exp_009_industries", "industries_final")
FINAL_DECISION = RP.PERIODS[1][0]                            # the first one of 2024 to 2026: 29 December 2023
SIX, TWELVE, EQUAL = "Momentum over 6 months", "Momentum over 12 months", RP.NAMES[B.EQUAL_WEIGHT]
ADDED_LATER = f"{TWELVE} (added later)"                      # its name since 2000
ENDS = {"low": I.LOW, "high": I.HIGH, "low_95": 2.5, "high_95": 97.5}       # the percentiles of the two ranges
STYLE = {"score": "{:+.3f}", "Sharpe": "{:+.2f}", "yearly return": "{:.1%}", "worst fall": "{:.1%}"}


def saved(folder: str, file: str = "monthly_scores") -> pd.DataFrame:
    """A table that an earlier run saved, by decision day or day."""
    return pd.read_csv(E.RESULTS / folder / f"{file}.csv", index_col=0, parse_dates=True)


def split(table: pd.DataFrame, first: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows before the day first, and those from it on."""
    return table[table.index < first], table[table.index >= first]


def row(part: str, period: str, name: str, measure: str, value: float, behind: pd.Index, minus: str = "",
        resampled: np.ndarray | None = None) -> dict:
    """One line of the table. resampled is the same number in every resample, which gives its two ranges."""
    ranges = {end: None if resampled is None else np.percentile(resampled, at) for end, at in ENDS.items()}
    return {"part": part, "period": period, "name": name, "minus": minus, "measure": measure, "value": value,
            **ranges, "first": behind[0].date(), "last": behind[-1].date(), "count": len(behind)}


def averages(monthly: pd.Series, seed: int = I.SEED) -> np.ndarray:
    """The average month in every resample, as in inference.mean_range with blocks of 6 months."""
    n, block = len(monthly), DG.BLOCK_MONTHS
    return monthly.to_numpy()[I.resampled_days(I.block_starts(n, block, I.RESAMPLES, seed), n, block)].mean(axis=1)


def average_scores(part: str, period: str, scores: pd.DataFrame, minus: str = "") -> list[dict]:
    """The average month of each column, or of each other column minus the one called minus."""
    if minus:
        scores = scores.drop(columns=minus).sub(scores[minus], axis=0)
    return [row(part, period, name, "score", monthly.mean(), scores.index, minus, averages(monthly))
            for name, monthly in scores.items()]


def yearly_returns(part: str, period: str, daily: pd.DataFrame) -> list[dict]:
    """What each column earned a year."""
    return [row(part, period, name, "yearly return", I.cagr(returns.to_numpy()), daily.index)
            for name, returns in daily.items()]


def minus_equal_weight(part: str, period: str, name: str, strategy: pd.Series, equal: pd.Series,
                       cash: pd.Series) -> dict:
    """A strategy's Sharpe ratio minus equal weight's, as in inference.compare: over cash, in blocks of 21 days, the
    same days for both."""
    x, y = (I.over_cash(daily, cash).to_numpy() for daily in (strategy, equal))
    starts = I.block_starts(len(x), resamples=I.RESAMPLES)
    days = (I.resampled_days(some, len(x)) for some in np.array_split(starts, 20))     # in 20 parts, to save memory
    gaps = np.concatenate([I.sharpe(x[d]) - I.sharpe(y[d]) for d in days])
    return row(part, period, name, "Sharpe", I.sharpe(x) - I.sharpe(y), strategy.index, EQUAL, gaps)


# The numbers from the saved files

def from_the_saved_files() -> list[dict]:
    """Every number that needs only the saved files and the cash rate."""
    rows = []
    for period, scores in zip(STOCKS, split(saved("replay"), FINAL_DECISION)):
        rows += average_scores("winners", period, scores)
    for period, folder in zip(STOCKS, ("exp_007_danger", "danger_final")):
        scores = saved(folder)
        rows += average_scores("danger", period, scores) + average_scores("danger", period, scores, DG.FORMULA)
        rows += average_scores("danger", period, scores[[DG.LGB, DG.MAIN]], DG.MAIN)
    before, since = (saved(folder) for folder in INDUSTRY_RUNS)
    for period, scores in zip(INDUSTRIES, (before, since)):
        rows += average_scores("industries", period, scores)
    for model in before:                    # the fall: each period is resampled on its own, with seeds 0 and 1
        rows.append(row("industries", " minus ".join(INDUSTRIES), model, "score",
                        before[model].mean() - since[model].mean(), before.index.append(since.index),
                        resampled=averages(before[model], seed=0) - averages(since[model], seed=1)))
    for part in ("before costs", "after costs"):
        daily = saved("replay", part.replace(" ", "_"))
        cash = D.daily_cash(daily.index)
        for period, days in zip(STOCKS, split(daily, C.HOLDOUT_START)):
            if part == "before costs":
                rows += yearly_returns(part, period, days)
            rows += [minus_equal_weight(part, period, model, days[model], days[EQUAL], cash) for model in RP.MODEL_RUNS]
    return rows


# The industry groups, with the years after January 2000

def simple_rules(prices: pd.DataFrame, market: pd.Series, first: str) -> list[pd.DataFrame]:
    """The daily returns of the simple rules on the industry groups, before costs and after, from the functions of
    experiments 9 and 11. They learn nothing: every month they rank the groups by past prices, or hold them all."""
    six, twelve = (B.simple_strategies(prices, None, market, first_decision=first, top_n=IND.TOP_N, lookback=days)
                   for days in (C.LOOKBACK, IND.LOOKBACK_12))
    rules = {SIX: six[B.MOMENTUM], TWELVE: twelve[B.MOMENTUM], EQUAL: six[B.EQUAL_WEIGHT]}
    return [pd.DataFrame({name: rule[costs] for name, rule in rules.items()}) for costs in ("gross", "net")]


def industry_returns() -> tuple[list[dict], bool]:
    """What the strategies on the industry groups earned, before costs and after. The models' returns are those
    that experiment 9 and the final run saved: only the simple rules are worked out again.

    It also says if 6-month momentum and equal weight are still the saved ones, day by day. If they are not,
    Kenneth French has changed the file since those runs."""
    prices, market = IND.as_prices(IND.load_groups(final=True))         # opens the years after January 2000
    cash, before, after, same_file = D.daily_cash(prices.index), [], [], True
    for period, folder, (first, _, end) in zip(INDUSTRIES, INDUSTRY_RUNS, (IND.TEST, IND.FINAL)):
        daily = saved(folder, "daily_returns")
        gross, net = simple_rules(prices.loc[:end], market, first)
        old = daily[[B.MOMENTUM, B.EQUAL_WEIGHT]].reindex(net.index)
        same_file &= np.allclose(net[[SIX, EQUAL]], old, rtol=0, atol=1e-7)                 # saved with 8 digits

        since_2000 = period == INDUSTRIES[1]
        stats = pd.read_csv(E.RESULTS / folder / "stats.csv", index_col="strategy")["cagr"]
        before += [row("industries before costs", period, model, "yearly return", stats[f"{model} (no costs)"],
                       daily.index) for model in RP.MODEL_RUNS]
        before += yearly_returns("industries before costs", period,
                                 gross.rename(columns={TWELVE: ADDED_LATER} if since_2000 else {}))
        after.append(minus_equal_weight("industries after costs", period, "Ridge", daily["Ridge (20 bps)"],
                                        daily[B.EQUAL_WEIGHT], cash))
        if since_2000:                                                  # before 2000, experiment 11 has these
            about, found = ("industries after costs", period, ADDED_LATER), B.perf_stats(net[TWELVE], cash=cash)
            after += [row(*about, measure, found[key], net.index)
                      for measure, key in (("yearly return", "CAGR"), ("Sharpe", "Sharpe"), ("worst fall", "MaxDD"))]
            after.append(minus_equal_weight(*about, net[TWELVE], net[EQUAL], cash))
    return before + after, same_file


# Ridge on its own training months

def training_scores() -> dict[pd.Timestamp, pd.Series]:
    """The ridge models of experiment 4, trained again: {December: its model's score in each month it learned
    from}. Nothing from 2024 on is loaded, and the weights must be the ones that experiment 4 saved."""
    adj, dollar_volume, members = D.load_panel()
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    decisions = WF.decision_days(adj.index)
    allowed = WF.eligible(adj, members, decisions)
    labels = WF.rank_scale(WF.forward_returns(adj, decisions, last_day=last_day, bankrupt=bankrupt), allowed)
    features = F.Features(adj, dollar_volume, D.benchmark_prices(C.BENCHMARK), allowed)
    weights, scores = [], []

    def fit_and_score(X, y):
        weights.append(M.fit_ridge(X, y))
        scores.append(WF.monthly_scores(M.predict_ridge(weights[-1], X).unstack(), y.unstack()))
        return weights[-1]

    WF.walk_forward(fit_and_score, M.predict_ridge, features, labels, decisions, adj.index)
    days = WF.retrain_days(decisions)
    snapshot = json.loads((E.RESULTS / RP.MODEL_RUNS["Ridge"] / "config_snapshot.json").read_text(encoding="utf-8"))
    if snapshot["ridge_weights"] != {str(d.date()): {k: round(float(v), 4) for k, v in w.items()}
                                     for d, w in zip(days, weights)}:
        raise ValueError("these are not the ridge models that experiment 4 saved")
    return dict(zip(days, scores))


def training(scores: dict[pd.Timestamp, pd.Series]) -> list[dict]:
    """The average of all the models, and each one on its own. The last one learned from every month."""
    part, period, every_month = "training", "own training months", list(scores.values())[-1].index
    overall = np.mean([monthly.mean() for monthly in scores.values()])
    return [row(part, period, f"Ridge, average of the {len(scores)} models", "score", overall, every_month),
            *(row(part, period, f"Ridge trained in {d:%B %Y}", "score", monthly.mean(), monthly.index)
              for d, monthly in scores.items())]


# The run

def report(table: pd.DataFrame) -> str:
    """The text to print: one small table for each part, with the 90% ranges in brackets and the 95% ranges below."""
    out = [f"The paper's numbers that no other file shows, with 90% ranges ({I.RESAMPLES:,} resamples)"]
    for part, rows in table.groupby("part", sort=False):
        lines = {}
        for r in rows.itertuples():
            value, *ends = (STYLE[r.measure].format(x) for x in (r.value, r.low, r.high, r.low_95, r.high_95))
            line = f"{r.name} minus {r.minus}, {r.measure}" if r.minus else f"{r.name}, {r.measure}"
            if pd.isna(r.low):
                lines.setdefault(line, {})[r.period] = value
            else:
                lines.setdefault(line, {})[r.period] = f"{value} [{ends[0]}, {ends[1]}]"
                lines.setdefault(f"{line}, 95% range", {})[r.period] = f"[{ends[2]}, {ends[3]}]"
        out += ["", part.capitalize(), pd.DataFrame(lines).T.fillna("").to_string()]
    return "\n".join(out)


def main() -> None:
    industries, same_file = industry_returns()
    rows = from_the_saved_files() + industries
    our_prices = E._data_fingerprint() == RP.FINGERPRINT
    if our_prices:
        rows += training(training_scores())
    table = pd.DataFrame(rows)
    print("\n" + report(table))
    file = E.RESULTS / "paper_numbers.csv"
    why_not = []
    if not our_prices:
        why_not.append("ridge's score on its own training months needs the price files behind the saved runs, which "
                       "are not in this repo")
    if not same_file:
        why_not.append("the industry file has changed since the saved runs, so the simple rules can differ a little")
    if why_not:
        print(f"\nNot saved: {'. Also, '.join(why_not)}. The saved numbers are in results/{file.name}")
        return
    table.to_csv(file, index=False, float_format="%.8g")
    print(f"\nSaved {len(table)} numbers in results/{file.name}")


if __name__ == "__main__":
    main()
