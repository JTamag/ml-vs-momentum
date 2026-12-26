"""Picking winners among industries, 1950 to today: do the same two models work on 49 groups of US companies?

Kenneth French sorts all US stocks into 49 industry groups, such as banks, food and oil, and publishes
what each group earned every day since July 1926, with large companies counting for more. Every month
ridge and LightGBM rank the groups and the best ten are held. The inputs, settings, two-day delay and
costs are those of experiments 4 and 5. Nothing was tuned for these data.

Months: training starts with the decision of 31 January 1928, and each December the models are retrained on
earlier months only. Experiment 9 runs from the decision of 31 December 1949 to that of 30 November 1999, so
its returns cover January 1950 to December 1999. The final run goes on from there, with nothing changed, to
the last day of the saved file, 30 October 2026. Its last decision, 30 September 2026, is held but not
scored, because its result came one trading day after the file ends.

The lock: load_groups() returns nothing after 31 January 2000 unless final=True. Only the final run asks for
that and, since 26 December 2026, paper_numbers.py. It works out the simple rules on those years for the paper,
with no model, and was written after every other result was known. January 2000 is open only to finish the
result of experiment 9's last decision.

What is different from the stocks:
    prices    are built from the returns; a day without a return has no price
    volume    is not in the file, so the two volume inputs are blank: every group sits in the middle
    market    is the plain average of all groups, each day

The rule is the project's: a model counts as better only if its Sharpe ratio after costs beats both equal
weight and momentum, with both 90% ranges fully above zero. Ridge decides the headline, and LightGBM is
shown beside it. A good result before 2000 means that the method works, not that anyone could have got rich:
trading cost far more than 20 bps in those years, and nobody could easily buy a whole industry.

The final run also saves what its two pictures need: each model's score in every decade since the 1950s, and
how much more the large US companies that had risen most earned than those that had risen least, every month
since 1927 (momentum, from Kenneth French). It is saved before it is printed, so a crash after seeing it
cannot allow a second run.

Experiment 11 asks if ridge's lead over momentum in 1950 to 1999 was only a longer memory: ridge leaned most on
the last 12 months, and the momentum it beat looks back 6. So momentum over 12 months goes through the same
months, delay and costs, and is held against the daily returns that experiment 9 saved.

Run: python -m mvm.experiments.industries                 1950 to 1999; every run is saved as the next numbered
                                                          experiment
     python -m mvm.experiments.industries --momentum-12   1950 to 1999: momentum over 12 months against
                                                          experiment 9 (a new number)
     python -m mvm.experiments.industries --rehearsal     the final run's code on 1998 and 1999, to catch a crash
                                                          before the real one; saved to
                                                          results/industries_final_rehearsal/ (ignored by git)
     python -m mvm.experiments.industries --final         January 2000 to October 2026, run once; refuses if git
                                                          has uncommitted changes or results/industries_final/ exists
Each takes a few minutes and needs no keys and none of the S&P 500 prices.
"""
from __future__ import annotations

import argparse
import hashlib
import re

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import experiment as E
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import report as R
from mvm.engine import walkforward as WF
from mvm.experiments import final_check as FC
from mvm.sources import data as D

GROUPS_URL = D.FRENCH_FOLDER + "49_Industry_Portfolios_daily_CSV.zip"
TABLE = "Average Value Weighted Returns -- Daily"            # the first table of the file
OPEN_UNTIL = "2000-01-31"                                    # the lock
TRAIN_START = "1928-01-31"
TEST = ("1949-12-31", "1999-11-30", "1999-12-31")            # first and last decision, last day held
FINAL = ("1999-12-31", "2026-09-30", "2026-10-30")           # the last day held is the last one in the file
REHEARSAL = ("1997-12-31", "1999-11-30", "1999-12-31")       # the same shape, on years that are open
EXPERIMENT = "exp_009_industries"                            # the scores of the decades before 2000
BLOCK_MONTHS = 6                                             # the 90% ranges of monthly numbers, as in danger.py
TOP_N = 10
MAIN = "Ridge"                                               # the only model that decides the headline
MARKET = "Buy & hold the average of all groups"
LOOKBACK_12 = 252 - C.SKIP                                   # 12 months without the last one, like the input ret_12m
LONGER = "Momentum, 12 months (with costs)"


def load_groups(*, final: bool = False) -> pd.DataFrame:
    """What each group earned every day, in decimals: one column per group, NaN where the file has no
    return. Nothing after 31 January 2000 unless final=True, which only the one-off final run asks for, and
    paper_numbers.py for the simple rules."""
    text = D.french_text(GROUPS_URL)
    if TABLE not in re.split(r"(?m)^\d{8},", text, maxsplit=1)[0]:
        raise ValueError(f"the first table in {GROUPS_URL} is not '{TABLE}'")
    returns = D.parse_french_daily(text)
    return returns if final else returns.loc[:OPEN_UNTIL]


def as_prices(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The groups' prices, where a missing day counts as 0%, and the market: the plain average of all groups."""
    return 100 * (1 + returns).cumprod().ffill(), 100 * (1 + returns.mean(axis=1)).cumprod()


def study(returns: pd.DataFrame, cash: pd.Series, first: str, last: str, end: str,
          models=tuple(WF.MODELS)) -> dict:
    """The models and the simple strategies on the groups' daily returns, for the decisions from first to
    last. The portfolios are held until end. The last decision is scored only if the returns go on a little
    longer, because its result is known on the close after the next decision day."""
    prices, market = as_prices(returns)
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


def headline(ranges: pd.DataFrame, t_stat: float) -> str:
    """The sentence for 2000 to today, fixed before any result: from the main model's 90% ranges against equal
    weight and momentum, and the t-statistic of its monthly scores."""
    if (ranges["sharpe_low"] > 0).sum() == 2:                                       # both of them beaten
        return "The edge is still there."
    return "The edge is weaker, but not gone." if t_stat >= 2 else "The edge is gone."


def by_decade(scores: pd.DataFrame) -> pd.DataFrame:
    """Each model's average monthly score in every decade, with its 90% range. A month belongs to the decade in
    which its result was earned, so the decision of 31 December 1999 opens the 2000s."""
    decade = (scores.index + pd.offsets.MonthBegin()).year // 10 * 10
    rows = {(model, f"{start}s"): (len(s), *I.mean_range(s, BLOCK_MONTHS, I.RESAMPLES, I.SEED))
            for model in scores for start, s in scores[model].groupby(decade)}
    return pd.DataFrame(rows.values(), columns=["months", "score", "low", "high"],
                        index=pd.MultiIndex.from_tuples(list(rows), names=["model", "decade"]))


def momentum_by_period(gap: pd.Series) -> pd.DataFrame:
    """Large US winners minus large US losers, in points a year, before and since 2000, with 90% ranges."""
    parts = {"1927 to 1999": gap[gap.index.year < 2000], "since 2000": gap[gap.index.year >= 2000]}
    rows = {name: (len(s), *(1200 * x for x in I.mean_range(s, BLOCK_MONTHS, I.RESAMPLES, I.SEED)))
            for name, s in parts.items() if len(s)}
    return pd.DataFrame(rows.values(), columns=["months", "points", "low", "high"],
                        index=pd.Index(list(rows), name="period"))


def final_part(out: dict, first: str, gap: pd.Series) -> dict:
    """What only the final run and its rehearsal add to the study: the headline, the scores by decade, which start
    with those saved by experiment 9, and momentum's monthly gap."""
    earlier = pd.read_csv(E.RESULTS / EXPERIMENT / "monthly_scores.csv", index_col="decision", parse_dates=True)
    ranges = out["ranges"][out["ranges"]["strategy"] == f"{MAIN} ({C.COST_BPS_PER_SIDE} bps)"]
    return {"headline": headline(ranges, out["models"][MAIN]["ic"]["t_stat"]),
            "by_decade": by_decade(pd.concat([earlier[earlier.index < first], out["scores"]])),
            "winners_minus_losers": gap.rename("gap").rename_axis("month").to_frame(),
            "momentum_by_period": momentum_by_period(gap)}


def headline_12(ranges: pd.DataFrame) -> str:
    """The sentence for experiment 11, fixed before any result: from the 90% range of ridge's Sharpe ratio minus
    that of momentum over 12 months."""
    ridge = ranges[(ranges["strategy"] == f"{MAIN} ({C.COST_BPS_PER_SIDE} bps)") & (ranges["versus"] == LONGER)]
    low, high = ridge[["sharpe_low", "sharpe_high"]].iloc[0]
    if low > 0:
        return "Ridge beat 12-month momentum too."
    return "12-month momentum beat ridge." if high < 0 else "12-month momentum kept up with ridge."


def momentum_12(returns: pd.DataFrame, cash: pd.Series, first: str, last: str, end: str,
                saved: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Momentum over 12 months on the same groups, months, delay and costs as experiment 9, against the daily
    returns and the monthly scores it saved. Its two simple strategies are worked out again: if they are not the
    saved ones, the file or the code has changed, and the two runs cannot be compared."""
    prices, market = as_prices(returns)
    options = dict(first_decision=first, cash=cash, top_n=TOP_N)
    again, table = B.run(prices.loc[:end], None, market, **options)
    longer, longer_table = B.run(prices.loc[:end], None, market, **options, lookback=LOOKBACK_12)
    again = again[[B.MOMENTUM, B.EQUAL_WEIGHT]]
    if not np.allclose(again, saved[again.columns].reindex(again.index), rtol=0, atol=1e-7):     # saved with 8 digits
        raise ValueError(f"momentum and equal weight are not those of {EXPERIMENT}: the file or the code has changed")
    models = [f"{label} ({C.COST_BPS_PER_SIDE} bps)" for label in scores]
    daily = saved[models].join(longer[B.MOMENTUM].rename(LONGER)).join(again)
    stats = pd.concat([pd.DataFrame({name: B.perf_stats(daily[name], cash=cash) for name in models}).T,
                       longer_table.loc[["Momentum (no costs)", B.MOMENTUM]].set_axis(
                           ["Momentum, 12 months (no costs)", LONGER]),
                       table.loc[again.columns]])
    pairs = [*((name, LONGER) for name in models), (LONGER, B.MOMENTUM), (LONGER, B.EQUAL_WEIGHT)]
    ranges = pd.concat([I.comparison_table(daily, one, [other], resamples=I.RESAMPLES, cash=cash)
                        for one, other in pairs], ignore_index=True)

    # The score: the order of the input ret_12m alone, for the same groups and months as the models
    decisions = WF.decision_days(prices.index, TRAIN_START)
    allowed = WF.eligible(prices, None, decisions)
    labels = WF.rank_scale(WF.forward_returns(prices, decisions), allowed)
    signal = B.momentum_signal(prices, LOOKBACK_12, C.SKIP)
    tests = decisions[(decisions >= first) & (decisions <= last)]
    order = pd.DataFrame({d: F.scaled_ranks(signal.loc[d, allowed.loc[d]]) for d in tests}).T
    alone = WF.monthly_scores(order, labels)
    ahead = pd.DataFrame({label: I.mean_range(scores[label] - alone, BLOCK_MONTHS, I.RESAMPLES, I.SEED)
                          for label in scores}, index=["ahead", "low", "high"]).T
    return {"daily": daily.rename_axis("date"), "stats": stats, "ranges": ranges,
            "scores": scores.assign(**{"12-month momentum": alone}),
            "ahead": ahead.rename_axis("model"), "headline": headline_12(ranges)}


def report_12(out: dict) -> str:
    """The text of experiment 11 to print and save."""
    percent, days = "{:.1%}".format, out["daily"].index
    return "\n".join([
        "Was ridge's lead over momentum only a longer memory? Momentum over 12 months, skipping the last one, on the "
        "49 industry groups",
        f"Period: {days[0].date()} to {days[-1].date()}, {len(out['scores'])} decisions | top {TOP_N} | cost "
        f"{C.COST_BPS_PER_SIDE} bps per side",
        f"Ridge and LightGBM are the daily returns saved by {EXPERIMENT}; the 6-month momentum and equal weight came "
        "out the same again",
        f"Sharpe: {D.CASH_NOTE}",
        "",
        out["stats"].to_string(na_rep="", formatters={"CAGR": percent, "Vol": percent, "Sharpe": "{:.2f}".format,
                                                      "MaxDD": percent, "Turnover/yr": "{:.1f}x".format}),
        "",
        f"Differences after costs, with 90% ranges ({I.RESAMPLES:,} resamples of {I.BLOCK_DAYS}-day blocks, "
        f"seed {I.SEED}):",
        *(f"  {r.strategy} vs {r.versus}: Sharpe {r.sharpe_diff:+.2f} [{r.sharpe_low:+.2f}, {r.sharpe_high:+.2f}], "
          f"yearly return {r.cagr_diff:+.1%} [{r.cagr_low:+.1%}, {r.cagr_high:+.1%}]"
          for r in out["ranges"].itertuples()),
        "",
        "Score (rank correlation with what happened next, each month, averaged): "
        + ", ".join(f"{name} {score:+.3f}" for name, score in out["scores"].mean().items()),
        *(f"  {r.Index} minus 12-month momentum: {r.ahead:+.3f} [{r.low:+.3f}, {r.high:+.3f}] (blocks of "
          f"{BLOCK_MONTHS} months)" for r in out["ahead"].itertuples()),
        "",
        f"Headline, worded before the run: {out['headline']}"])


def report(out: dict, opening: str = "") -> str:
    """The text to print and save. The final run and its rehearsal add an opening line and their own part."""
    percent, days = "{:.1%}".format, out["daily"].index
    decisions = max(len(m["predictions"]) for m in out["models"].values())
    last_one = "" if decisions == len(out["scores"]) else " (the last one not scored)"
    table = out["stats"].to_string(formatters={"CAGR": percent, "Vol": percent, "Sharpe": "{:.2f}".format,
                                               "MaxDD": percent, "Turnover/yr": "{:.1f}x".format})
    lines = [
        "Picking winners among industries: 49 groups of US companies, ranked by the models used on the stocks",
        f"Period: {days[0].date()} to {days[-1].date()}, {decisions} decisions{last_one}; models retrained each "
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
    if "headline" in out:
        lines = [opening, *lines, "", f"Headline, worded before the run: {out['headline']}", "",
                 f"Average monthly score in each decade, with 90% ranges (blocks of {BLOCK_MONTHS} months):",
                 out["by_decade"].to_string(float_format="{:+.3f}".format), "",
                 "Momentum among large US companies: last year's winners minus its losers, in points a year:",
                 out["momentum_by_period"].to_string(float_format="{:+.1f}".format)]
    if MAIN in out["models"]:
        weights = pd.DataFrame({d.year: w for d, w in zip(out["retrained"], out["models"][MAIN]["fitted"])})
        lines += ["", "Ridge weights learnt in December, every seventh year:",
                  weights.iloc[:, ::7].to_string(float_format="{:+.3f}".format)]
    return "\n".join(lines)


def about_the_data(source: str) -> dict:
    """The settings that every run on the groups saves: the data and what is held."""
    return {
        "universe": "49 industry groups of US stocks from Kenneth French's website, value-weighted, each from its "
                    "first return on",
        "membership_commit": None,
        "benchmark": "the plain average of all groups, each day",
        "data_file": GROUPS_URL.rsplit("/", 1)[-1], "data_file_version": source.splitlines()[0],
        "top_n": TOP_N, "sharpe": D.CASH_NOTE}


def run_momentum_12() -> None:
    """Experiment 11 on the real returns, 1950 to 1999: saved as the next numbered experiment, then printed."""
    returns, source, folder = load_groups(), D.french_text(GROUPS_URL), E.RESULTS / EXPERIMENT
    saved, scores = (pd.read_csv(folder / f"{file}.csv", index_col=0, parse_dates=True)
                     for file in ("daily_returns", "monthly_scores"))
    first, last, end = TEST
    out = momentum_12(returns, D.daily_cash(returns.index), first, last, end, saved, scores)
    text = report_12(out)
    settings = about_the_data(source) | {
        "headline_model": MAIN, "headline": out["headline"], "compared_with": EXPERIMENT,
        "lookback_days": LOOKBACK_12, "first_decision": first, "last_decision": last,
        "average_scores": out["scores"].mean().round(4).to_dict(),
        "known_limitations": [
            "trading cost far more than 20 bps in these years, and nobody could easily buy a whole industry",
            "these years had been looked at before (experiment 9), and the question came from its result",
            "the years from 2000 on were for one run only, so 12-month momentum is not tried on them"]}
    E.save_run("industries_momentum_12", out["stats"], console_text=text,
               note="industry groups, 1950-1999: momentum over 12 months instead of 6, against experiment 9",
               period=(out["daily"].index[0], out["daily"].index[-1]), data_dates=(returns.index[0], returns.index[-1]),
               comparison=out["ranges"], extra=settings,
               tables={"daily_returns": out["daily"], "monthly_scores": out["scores"],
                       "score_differences": out["ahead"]},
               fingerprint=hashlib.sha256(source.encode()).hexdigest()[:12])
    print("\n" + text)                                  # saved before it is shown


def run_and_save(first: str, last: str, end: str, note: str, folder=None, opening: str = "",
                 final: bool = False) -> None:
    """The study on the real returns, for the decisions from first to last: saved, then printed.

    Without a folder it is the next numbered experiment. With one (the final run and its rehearsal), the returns
    stop on the last day held. Of these, only the final run opens the years after the lock.
    """
    returns, source = load_groups(final=final), D.french_text(GROUPS_URL)
    if folder:
        returns = returns.loc[:end]
        if returns.index[-1] != pd.Timestamp(end):
            raise ValueError(f"the industry file stops on {returns.index[-1].date()}, before {end}")
        gap = D.french_momentum(final=final, minus_losers=True).loc[:pd.Period(end, "M")]
    out = study(returns, D.daily_cash(returns.index), first, last, end)
    if folder:
        out |= final_part(out, first, gap)
    text, models = report(out, opening), out["models"]
    retrained = [d.date().isoformat() for d in out["retrained"]]
    settings = about_the_data(source) | {
        "headline_model": MAIN, "headline": out.get("headline", models[MAIN]["verdict"]),
        "verdicts": {label: m["verdict"] for label, m in models.items()},
        "inputs": F.INPUTS, "blank_inputs": ["trading_value", "volume_trend"],
        "train_start": TRAIN_START, "first_decision": first, "last_decision": last, "retrain_days": retrained,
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
    tables = {"monthly_scores": out["scores"], "fifths": out["fifths"], "daily_returns": out["daily"]}
    if folder:
        settings |= {
            "final": final, "months_scored": len(out["scores"]), "block_months": BLOCK_MONTHS,
            "known_limitations": [
                "one flat cost of 20 bps per side, and no easy way to buy a whole industry",
                "only price inputs: the file has no volume",
                f"the decision of {last} is held until {end} but not scored: its result came after the last return"]}
        tables |= {name: out[name] for name in ("by_decade", "winners_minus_losers", "momentum_by_period")}
    E.save_run("industries", out["stats"], console_text=text, note=note,
               period=(out["daily"].index[0], out["daily"].index[-1]), data_dates=(returns.index[0], returns.index[-1]),
               comparison=out["ranges"], extra=settings, tables=tables, folder=folder, log=final or folder is None,
               fingerprint=hashlib.sha256(source.encode()).hexdigest()[:12])
    print("\n" + text)                                  # saved before it is shown


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Picking winners among 49 industry groups, 1950 to today")
    parser.add_argument("--note", default="49 industry groups instead of stocks: ridge and LightGBM unchanged, "
                                          "top 10, 1950-1999", help="one line: what this numbered experiment is")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--momentum-12", action="store_true", help="momentum over 12 months against experiment 9")
    which.add_argument("--rehearsal", action="store_true", help="the final run's code on 1998 and 1999")
    which.add_argument("--final", action="store_true", help="January 2000 to October 2026, run once")
    args = parser.parse_args(argv)

    if args.final:
        folder = E.RESULTS / "industries_final"
        if reason := FC.refusal(folder):
            raise SystemExit(f"Refused: {reason}")
        run_and_save(*FINAL, "industry groups, final run: the two models of experiment 9 with nothing changed, "
                             "January 2000 to October 2026, run once", folder,
                     "FINAL RUN, done once. No industry return after January 2000 had been looked at before",
                     final=True)
    elif args.rehearsal:
        run_and_save(*REHEARSAL, "industry groups, rehearsal of the final run on 1998 and 1999",
                     E.RESULTS / "industries_final_rehearsal", "REHEARSAL of the final run, on 1998 and 1999")
    elif args.momentum_12:
        run_momentum_12()
    else:
        run_and_save(*TEST, args.note)


if __name__ == "__main__":
    main()
