"""Picking winners among industries, 1950 to 1999: do the same two models work on 49 groups of US companies?

Kenneth French sorts all US stocks into 49 industry groups, such as banks, food and oil, and publishes
what each group earned every day since July 1926, with large companies counting for more. Every month
ridge and LightGBM rank the groups and the best ten are held. The inputs, settings, two-day delay and
costs are those of experiments 4 and 5. Nothing was tuned for these data.

Months: training starts with the decision of 31 January 1928. Each December from 1949 to 1998 the models
are retrained on earlier months only. The tests run from the decision of 31 December 1949 to that of
30 November 1999, so returns cover January 1950 to December 1999.

The lock: load_groups() returns nothing after 31 January 2000 unless final=True. January 2000 is there only
to finish the result of the last decision. The years after it are kept for one final run.

What is different from the stocks:
    prices    are built from the returns; a day without a return has no price
    volume    is not in the file, so the two volume inputs are blank: every group sits in the middle
    market    is the plain average of all groups, each day

The rule is the project's: a model counts as better only if its Sharpe ratio after costs beats both equal
weight and momentum, with both 90% ranges fully above zero. Ridge decides the headline, and LightGBM is
shown beside it. A good result means that the method works, not that anyone could have got rich: trading
cost far more than 20 bps in those years, and nobody could easily buy a whole industry.

Run: python industries.py       a few minutes; needs no keys and none of the S&P 500 prices. Every run is
                                saved as the next numbered experiment
"""
from __future__ import annotations

import argparse
import hashlib
import re

import numpy as np
import pandas as pd

import baseline as B
import config as C
import data as D
import experiment as E
import features as F
import inference as I
import model as M
import report as R
import walkforward as WF

GROUPS_URL = D.FRENCH_FOLDER + "49_Industry_Portfolios_daily_CSV.zip"
TABLE = "Average Value Weighted Returns -- Daily"            # the first table of the file
OPEN_UNTIL = "2000-01-31"                                    # the lock
TRAIN_START = "1928-01-31"
TEST = ("1949-12-31", "1999-11-30", "1999-12-31")            # first and last decision, last day held
TOP_N = 10
MAIN = "Ridge"                                               # the only model that decides the headline
MARKET = "Buy & hold the average of all groups"


def load_groups(*, final: bool = False) -> pd.DataFrame:
    """What each group earned every day, in decimals: one column per group, NaN where the file has no
    return. Nothing after 31 January 2000 unless final=True, which is for the one-off final run."""
    text = D.french_text(GROUPS_URL)
    if TABLE not in re.split(r"(?m)^\d{8},", text, maxsplit=1)[0]:
        raise ValueError(f"the first table in {GROUPS_URL} is not '{TABLE}'")
    returns = D.parse_french_daily(text)
    return returns if final else returns.loc[:OPEN_UNTIL]


def study(returns: pd.DataFrame, cash: pd.Series, first: str, last: str, end: str,
          models=tuple(WF.MODELS)) -> dict:
    """The models and the simple strategies on the groups' daily returns, for the decisions from first to
    last. The portfolios are held until end. The returns must go on a little longer, because the last
    decision's result is only known on the close after the next decision day."""
    prices = 100 * (1 + returns).cumprod()
    market = 100 * (1 + returns.mean(axis=1)).cumprod()
    no_volume = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    decisions = WF.decision_days(prices.index, TRAIN_START)
    allowed = WF.eligible(prices, None, decisions)
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), allowed)
    features = F.Features(prices, no_volume, market, allowed)

    held = prices.loc[:end]
    simple, table = B.run(held, None, market, first_decision=first, cash=cash, top_n=TOP_N)
    real_name = {f"Buy & hold {C.BENCHMARK}": MARKET}
    simple, table = simple.rename(columns=real_name), table.rename(index=real_name)
    others = simple[[B.EQUAL_WEIGHT, B.MOMENTUM]]
    out = {"models": {}, "retrained": WF.retrain_days(decisions, first, last)}
    stats, ranges, daily = [], [], {}
    for label, fit_name, predict_name in (WF.MODELS[name] for name in models):
        fitted = []

        def fit_and_keep(X, y, fit=getattr(M, fit_name), fitted=fitted):
            fitted.append(fit(X, y))
            return fitted[-1]

        predictions = WF.walk_forward(fit_and_keep, getattr(M, predict_name), features, labels, decisions,
                                      prices.index, first, last)
        result = R.model_report(predictions, labels, held, allowed, others, top_n=TOP_N,
                                resamples=I.RESAMPLES, cash=cash)
        main_row, best = f"{label} ({C.COST_BPS_PER_SIDE} bps)", result["best_stock"]
        stats.append(result["costs"].rename(index=lambda cost, label=label: f"{label} ({cost})"))
        stats[-1].loc[f"{label} without {best} ({C.COST_BPS_PER_SIDE} bps)"] = result["without_best"]
        ranges.append(result["ranges"].assign(strategy=main_row))
        daily[main_row] = result["daily"]
        out["models"][label] = {
            "predictions": predictions, "fitted": fitted, "scores": WF.monthly_scores(predictions, labels),
            "ic": result["ic"], "fifths": result["fifths"].to_numpy(), "best": best,
            "best_contribution": result["best_contribution"], "verdict": R.verdict(ranges[-1])}

    there = allowed.loc[first:last].sum(axis=1)
    scores, fifths = ({label: m[part] for label, m in out["models"].items()} for part in ("scores", "fifths"))
    return out | {
        "scores": pd.DataFrame(scores).rename_axis("decision"),
        "fifths": pd.DataFrame(fifths, index=pd.RangeIndex(1, R.GROUPS + 1, name="fifth")),
        "stats": pd.concat([*stats, table.drop(index="Momentum (no costs)")]),
        "ranges": pd.concat(ranges, ignore_index=True),
        "daily": pd.DataFrame(daily).join(simple.drop(columns="Momentum (no costs)")).rename_axis("date"),
        "groups": (int(there.min()), int(there.max()))}


def report(out: dict) -> str:
    """The text to print and save."""
    percent, days = "{:.1%}".format, out["daily"].index
    table = out["stats"].to_string(formatters={"CAGR": percent, "Vol": percent, "Sharpe": "{:.2f}".format,
                                               "MaxDD": percent, "Turnover/yr": "{:.1f}x".format})
    lines = [
        "Picking winners among industries: 49 groups of US companies, ranked by the models used on the stocks",
        f"Period: {days[0].date()} to {days[-1].date()}, {len(out['scores'])} decisions; models retrained each "
        f"December from {out['retrained'][0].date()} to {out['retrained'][-1].date()} on earlier months only",
        f"Held: the top {TOP_N} of the {out['groups'][0]} to {out['groups'][1]} groups there were | cost "
        f"{C.COST_BPS_PER_SIDE} bps per side (also 10 and 40)",
        f"Sharpe: {D.CASH_NOTE}",
        "",
        "Score (rank correlation between a model's order and what happened next, each month, averaged):",
        *(f"  {label:<10}{m['ic']['average']:+.3f}, above zero in {m['ic']['months_positive']:.0%} of "
          f"{int(m['ic']['months'])} months, t-statistic {m['ic']['t_stat']:.2f}"
          for label, m in out["models"].items()),
        "",
        "Yearly return before costs of each fifth of the ranking, from the lowest scores (1) to the highest (5):",
        out["fifths"].to_string(float_format=percent),
        "",
        table,
        "",
        *(f"The group that added the most to {label}: {m['best']} ({m['best_contribution']:+.1%} summed)"
          for label, m in out["models"].items()),
        "",
        f"Differences after costs, with 90% ranges ({I.RESAMPLES:,} resamples of {I.BLOCK_DAYS}-day blocks, "
        f"seed {I.SEED}):",
        *(f"  {r.strategy} vs {r.versus}: Sharpe {r.sharpe_diff:+.2f} [{r.sharpe_low:+.2f}, {r.sharpe_high:+.2f}], "
          f"yearly return {r.cagr_diff:+.1%} [{r.cagr_low:+.1%}, {r.cagr_high:+.1%}]"
          for r in out["ranges"].itertuples()),
        *(f"{label}, {'which decides the headline' if label == MAIN else 'shown beside it'}: {m['verdict']}"
          for label, m in out["models"].items()),
    ]
    if MAIN in out["models"]:
        weights = pd.DataFrame({d.year: w for d, w in zip(out["retrained"], out["models"][MAIN]["fitted"])})
        lines += ["", "Ridge weights learnt in December, every seventh year:",
                  weights.iloc[:, ::7].to_string(float_format="{:+.3f}".format)]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Picking winners among 49 industry groups, 1950 to 1999")
    parser.add_argument("--note", default="49 industry groups instead of stocks: ridge and LightGBM unchanged, "
                                          "top 10, 1950-1999", help="one line: what this numbered experiment is")
    args = parser.parse_args(argv)
    returns, source = load_groups(), D.french_text(GROUPS_URL)
    out = study(returns, D.daily_cash(returns.index), *TEST)
    text, models = report(out), out["models"]
    retrained = [d.date().isoformat() for d in out["retrained"]]
    settings = {
        "universe": "49 industry groups of US stocks from Kenneth French's website, value-weighted, each from its "
                    "first return on",
        "membership_commit": None,
        "benchmark": "the plain average of all groups, each day",
        "data_file": GROUPS_URL.rsplit("/", 1)[-1], "data_file_version": source.splitlines()[0],
        "top_n": TOP_N, "sharpe": D.CASH_NOTE,
        "headline_model": MAIN, "headline": models[MAIN]["verdict"],
        "verdicts": {label: m["verdict"] for label, m in models.items()},
        "inputs": F.INPUTS, "blank_inputs": ["trading_value", "volume_trend"],
        "train_start": TRAIN_START, "first_decision": TEST[0], "last_decision": TEST[1], "retrain_days": retrained,
        "rank_correlation": {label: {k: round(float(v), 4) for k, v in m["ic"].items()} for label, m in models.items()},
        "best_group": {label: m["best"] for label, m in models.items()},
        "ridge_penalty": M.RIDGE_PENALTY,
        "ridge_weights": {d: {k: round(float(v), 4) for k, v in w.items()}
                          for d, w in zip(retrained, models["Ridge"]["fitted"])},
        "lightgbm_choices": {d: list(m.choice) for d, m in zip(retrained, models["LightGBM"]["fitted"])},
        "known_limitations": [
            "trading cost far more than 20 bps in these years, and nobody could easily buy a whole industry",
            "only price inputs: the file has no volume",
            "quick checks outside this repo had already looked at both models on these years (log.md)"]}
    E.save_run("industries", out["stats"], console_text=text, note=args.note,
               period=(out["daily"].index[0], out["daily"].index[-1]), data_dates=(returns.index[0], returns.index[-1]),
               comparison=out["ranges"], extra=settings,
               tables={"monthly_scores": out["scores"], "fifths": out["fifths"], "daily_returns": out["daily"]},
               fingerprint=hashlib.sha256(source.encode()).hexdigest()[:12])
    print("\n" + text)


if __name__ == "__main__":
    main()
