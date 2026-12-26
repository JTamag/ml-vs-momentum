"""The paper's numbers that no other file shows, so that anyone can check them.

This script starts from what the earlier runs saved in results/ and works out, with the 90% ranges of
inference.py:

    winners        the average score of ridge and LightGBM on the S&P 500 stocks
    danger         the average score of the five rankings, and each one minus the standard formula (HAR)
    industries     the average score of ridge and LightGBM on the industry groups, and how much it fell from
                   the first period to the second
    before costs   what every strategy on the stocks earned a year before costs, and the Sharpe ratio of ridge
                   and of LightGBM minus that of equal weight
    training       how well each ridge model of experiment 4 scored on the very months it had learned from

It prints them and saves them in results/paper_numbers.csv, one number per row. The columns first, last and
count say which months or days are behind it; a month goes by the day of its decision. The decision of 30
November 2023 has no score, because its result came in January 2024, after the first period.

It is not an experiment, so it gets no number. Like explain.py, it reads the saved results of the final years,
but it runs no final test again, and it does not train or predict on those years. Only the training part needs
more than the saved files and the cash rate: it trains ridge again on the months behind experiment 4, January
2008 to October 2022. That takes the price files of the saved runs, which are not in this repo. Without them,
the script prints all the other numbers and saves nothing.

Run: python -m mvm.experiments.paper_numbers   less than a minute; downloads the cash rate the first time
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
from mvm.experiments import replay as RP
from mvm.sources import data as D
from mvm.sources import universe as U

STOCKS = ("2013 to 2023", "2024 to 2026")                    # the two periods of the S&P 500 stocks
INDUSTRIES = ("1950 to 1999", "2000 to 2026")
FINAL_DECISION = RP.PERIODS[1][0]                            # the first one of 2024 to 2026: 29 December 2023
STYLE = {"score": "{:+.3f}", "Sharpe": "{:+.2f}", "yearly return": "{:.1%}"}


def saved(folder: str, file: str = "monthly_scores") -> pd.DataFrame:
    """A table that an earlier run saved, by decision day or day."""
    return pd.read_csv(E.RESULTS / folder / f"{file}.csv", index_col=0, parse_dates=True)


def split(table: pd.DataFrame, first: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows before the day first, and those from it on."""
    return table[table.index < first], table[table.index >= first]


def row(part: str, period: str, name: str, measure: str, numbers: tuple, behind: pd.Index, minus: str = "") -> dict:
    """One line of the table. numbers has the value and, if there is one, the two ends of its 90% range."""
    value, low, high = (*numbers, None, None)[:3]
    return {"part": part, "period": period, "name": name, "minus": minus, "measure": measure, "value": value,
            "low": low, "high": high, "first": behind[0].date(), "last": behind[-1].date(), "count": len(behind)}


# The numbers from the saved files

def average_scores(part: str, period: str, scores: pd.DataFrame, minus: str = "") -> list[dict]:
    """The average month of each column, or of each other column minus the one called minus."""
    if minus:
        scores = scores.drop(columns=minus).sub(scores[minus], axis=0)
    return [row(part, period, name, "score", I.mean_range(monthly, DG.BLOCK_MONTHS, I.RESAMPLES, I.SEED),
                scores.index, minus) for name, monthly in scores.items()]


def fall(before: pd.Series, since: pd.Series) -> tuple[float, float, float]:
    """How much the average month fell from one period to the next, with its 90% range. Each period is resampled
    on its own, the first with seed 0 and the second with seed 1, and the averages are subtracted."""
    first, second = (s.to_numpy()[I.resampled_days(I.block_starts(len(s), DG.BLOCK_MONTHS, I.RESAMPLES, seed),
                                                   len(s), DG.BLOCK_MONTHS)].mean(axis=1)
                     for seed, s in enumerate((before, since)))
    low, high = np.percentile(first - second, [I.LOW, I.HIGH])
    return before.mean() - since.mean(), low, high


def before_costs(daily: pd.DataFrame, cash: pd.Series) -> list[dict]:
    """Every strategy's yearly return, and the models' Sharpe ratios minus equal weight's, in both periods."""
    part, equal, rows = "before costs", RP.NAMES[B.EQUAL_WEIGHT], []
    for period, days in zip(STOCKS, split(daily, C.HOLDOUT_START)):
        rows += [row(part, period, name, "yearly return", (I.cagr(returns.to_numpy()),), days.index)
                 for name, returns in days.items()]
        for model in RP.MODEL_RUNS:
            gap = I.compare(days[model], days[equal], resamples=I.RESAMPLES, cash=cash)
            numbers = gap["sharpe_diff"], gap["sharpe_low"], gap["sharpe_high"]
            rows.append(row(part, period, model, "Sharpe", numbers, days.index, equal))
    return rows


def from_the_saved_files() -> list[dict]:
    """Every number that needs only the saved files and the cash rate."""
    rows = []
    for period, scores in zip(STOCKS, split(saved("replay"), FINAL_DECISION)):
        rows += average_scores("winners", period, scores)
    for period, folder in zip(STOCKS, ("exp_007_danger", "danger_final")):
        scores = saved(folder)
        rows += average_scores("danger", period, scores) + average_scores("danger", period, scores, DG.FORMULA)
    before, since = saved("exp_009_industries"), saved("industries_final")
    for period, scores in zip(INDUSTRIES, (before, since)):
        rows += average_scores("industries", period, scores)
    rows += [row("industries", " minus ".join(INDUSTRIES), model, "score", fall(before[model], since[model]),
                 before.index.append(since.index)) for model in before]
    daily = saved("replay", "before_costs")
    return rows + before_costs(daily, D.daily_cash(daily.index))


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
    return [row(part, period, f"Ridge, average of the {len(scores)} models", "score", (overall,), every_month),
            *(row(part, period, f"Ridge trained in {d:%B %Y}", "score", (monthly.mean(),), monthly.index)
              for d, monthly in scores.items())]


# The run

def report(table: pd.DataFrame) -> str:
    """The text to print: one small table for each part, with the 90% ranges in brackets."""
    out = [f"The paper's numbers that no other file shows, with 90% ranges ({I.RESAMPLES:,} resamples)"]
    for part, rows in table.groupby("part", sort=False):
        lines = {}
        for r in rows.itertuples():
            value, low, high = (STYLE[r.measure].format(x) for x in (r.value, r.low, r.high))
            line = f"{r.name} minus {r.minus}, {r.measure}" if r.minus else f"{r.name}, {r.measure}"
            lines.setdefault(line, {})[r.period] = value if pd.isna(r.low) else f"{value} [{low}, {high}]"
        out += ["", part.capitalize(), pd.DataFrame(lines).T.fillna("").to_string()]
    return "\n".join(out)


def main() -> None:
    rows = from_the_saved_files()
    our_prices = E._data_fingerprint() == RP.FINGERPRINT
    if our_prices:
        rows += training(training_scores())
    table = pd.DataFrame(rows)
    print("\n" + report(table))
    file = E.RESULTS / "paper_numbers.csv"
    if our_prices:
        table.to_csv(file, index=False, float_format="%.8g")
        print(f"\nSaved {len(table)} numbers in results/{file.name}")
    else:
        print("\nNot saved: ridge's score on its own training months needs the price files behind the saved runs, "
              f"which are not in this repo. The saved numbers are in results/{file.name}")


if __name__ == "__main__":
    main()
