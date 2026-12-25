"""Do company financials help the models pick winners among S&P 500 stocks?

Each model runs twice, on the same months and stocks, with the same settings and costs. Without financials it sees
the ten inputs from price and volume (features.py). With them it also sees five from the reports that companies file
with the SEC (financials.py): profit, its change, the growth in revenue and in assets, and debt. So any difference
between the two comes from those five.

Months: from 2009 to 2011, step by step, the SEC made companies file their figures in a form that a program can read.
So both versions learn from the decision of 30 December 2011 on. The first models are trained on 31 December 2015 and
the last decision is that of 30 November 2023, so the returns cover January 2016 to December 2023 (experiment 12). The
final run goes on from there: its decisions run from 29 December 2023 to 30 October 2026 and its returns stop on
30 November 2026. The rest is as in experiments 4 and 5: models retrained each December on earlier months only, the
top 50 stocks, a two-day delay and 20 bps per side.

Ridge decides the headline, and LightGBM is shown beside it. The four sentences were worded before the run. Which one
it is depends on the 90% range of ridge's Sharpe ratio after costs with the financials minus the one without them:
    includes zero       No sign that company financials help.
    fully below zero    Company financials made ridge worse.
    fully above zero    Company financials helped ridge, but not enough.
                        Or, if its ranges against equal weight and momentum are fully above zero too:
                        Ridge picks winners once it sees company financials.

Run: python -m mvm.experiments.with_financials               2016 to 2023; every run is saved as the next numbered
                                                             experiment
     python -m mvm.experiments.with_financials --rehearsal   the final run's code on 2022 and 2023, to catch a crash
                                                             before the real one; saved to
                                                             results/with_financials_final_rehearsal/ (ignored by git)
     python -m mvm.experiments.with_financials --final       January 2024 to November 2026, run once; refuses if git
                                                             has uncommitted changes or
                                                             results/with_financials_final/ exists
Each needs the prices (data.py) and the company figures (financials.py), and takes a minute or two.

The final run changes nothing: the same four versions, settings and headline rule. It is saved before it is printed, so
a crash after seeing it cannot allow a second run. Its years were used once before, for both models without financials
(final_check.py), but never with them.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib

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
from mvm.sources import financials as FIN
from mvm.sources import sec
from mvm.sources import universe as U

TRAIN_START = str(sec.FIRST_DAY.date())             # 30 December 2011
TEST = ("2015-12-31", "2023-11-30", "2023-12-29")   # first and last decision, and the last day held
REHEARSAL = ("2021-12-31", "2023-11-30", "2023-12-29")
FINAL = ("2023-12-29", "2026-10-30", "2026-11-30")
MAIN, PLAIN = "Ridge + financials", "Ridge"         # their difference decides the headline
ALL = [*F.INPUTS, *FIN.INPUTS]
VERSIONS = {                    # name: (its inputs, its model in model.py, the version without financials)
    PLAIN: (F.INPUTS, "ridge", None),
    MAIN: (ALL, "ridge", PLAIN),
    "LightGBM": (F.INPUTS, "lgb", None),
    "LightGBM + financials": (ALL, "lgb", "LightGBM"),
}
BLOCK_MONTHS = 6                # the 90% ranges of monthly numbers, as in danger.py and industries.py


def after_costs(version: str) -> str:
    """The name of a version's row after costs, in the tables."""
    return f"{version} ({C.COST_BPS_PER_SIDE} bps)"


def study(prices: pd.DataFrame, dollar_volume: pd.DataFrame, members: pd.DataFrame | None, spy: pd.Series,
          rsp: pd.Series, cash: pd.Series, last_day: dict | None = None, bankrupt=(),
          first: str = TEST[0], last: str = TEST[1], final: bool = False) -> dict:
    """The four versions through the walk-forward test, for the decisions from first to last, and the simple
    strategies over the same days. Reports filed from 2024 on are left out unless final=True."""
    decisions = WF.decision_days(prices.index, TRAIN_START)
    allowed = WF.eligible(prices, members, decisions)
    labels = WF.rank_scale(WF.forward_returns(prices, decisions, last_day=last_day, bankrupt=bankrupt), allowed)
    figures = FIN.inputs(decisions, prices.columns, final=final)
    features = F.Features(prices, dollar_volume, spy, allowed, extra=figures)
    daily, table = B.run(prices, members, spy, rsp, last_day, bankrupt, first_decision=first, cash=cash)

    versions, stats, ranges = {}, [], []
    for name, (inputs, kind, without) in VERSIONS.items():
        fitted = []

        def fit_and_keep(X, y, fit=getattr(M, f"fit_{kind}"), fitted=fitted):
            fitted.append(fit(X, y))
            return fitted[-1]

        predictions = WF.walk_forward(fit_and_keep, getattr(M, f"predict_{kind}"),
                                      lambda d, inputs=inputs: features(d)[inputs], labels, decisions, prices.index,
                                      first, last)
        others = [after_costs(without)] if without else []
        result = R.model_report(predictions, labels, prices, allowed, daily[[*others, B.EQUAL_WEIGHT, B.MOMENTUM]],
                                last_day, bankrupt, top_n=C.TOP_N, resamples=I.RESAMPLES, cash=cash)
        daily[after_costs(name)] = result["daily"]
        stats.append(result["costs"].rename(index=lambda cost, name=name: f"{name} ({cost})"))
        stats[-1].loc[after_costs(f"{name} without {result['best_stock']}")] = result["without_best"]
        ranges.append(result["ranges"].assign(strategy=after_costs(name)))
        versions[name] = result | {"predictions": predictions, "fitted": fitted}

    scores = pd.DataFrame({name: WF.monthly_scores(v["predictions"], labels) for name, v in versions.items()})
    ahead = {name: I.mean_range(scores[name] - scores[without], BLOCK_MONTHS, I.RESAMPLES, I.SEED)
             for name, (_, _, without) in VERSIONS.items() if without}
    ranked = allowed.loc[first:last]
    return {
        "versions": versions, "stats": pd.concat([*stats, table.drop(index="Momentum (no costs)")]),
        "ranges": pd.concat(ranges, ignore_index=True),
        "daily": daily[[*map(after_costs, VERSIONS), *table.index.drop("Momentum (no costs)")]].rename_axis("date"),
        "scores": scores.rename_axis("decision"),
        "ahead": pd.DataFrame(ahead, index=["ahead", "low", "high"]).T.rename_axis("version"),
        "fifths": pd.DataFrame({name: v["fifths"].to_numpy() for name, v in versions.items()},
                               index=pd.RangeIndex(1, R.GROUPS + 1, name="fifth")),
        "known": {name: float((figures[name].loc[ranked.index].notna() & ranked).sum(axis=None) / ranked.sum(axis=None))
                  for name in FIN.INPUTS},
        "retrained": WF.retrain_days(decisions, first, last)}


def headline(ranges: pd.DataFrame) -> str:
    """The sentence worded before the run, from the 90% ranges of ridge with financials minus each of the others."""
    main = ranges[ranges["strategy"] == after_costs(MAIN)].set_index("versus")
    low, high = main.loc[after_costs(PLAIN), ["sharpe_low", "sharpe_high"]]
    if low > 0:
        winners = (main.loc[[B.EQUAL_WEIGHT, B.MOMENTUM], "sharpe_low"] > 0).all()
        return ("Ridge picks winners once it sees company financials." if winners else
                "Company financials helped ridge, but not enough.")
    return "Company financials made ridge worse." if high < 0 else "No sign that company financials help."


def report(out: dict, opening: str = "") -> str:
    """The text to print and save. opening comes before everything else."""
    percent, days = "{:.1%}".format, out["daily"].index
    weights = pd.DataFrame({day.year: w for day, w in zip(out["retrained"], out["versions"][MAIN]["fitted"])})
    return "\n".join([
        *([opening, ""] if opening else []),
        "Do company financials help pick winners? Ridge and LightGBM on S&P 500 stocks, with and without five inputs "
        "from company reports",
        f"Period: {days[0].date()} to {days[-1].date()}, {len(out['versions'][MAIN]['predictions'])} decisions; models "
        f"retrained each December from {out['retrained'][0].date()} to {out['retrained'][-1].date()}, on earlier "
        f"months only and none before {TRAIN_START}",
        f"Universe: S&P 500 members of each day, including companies that left | Top {C.TOP_N} | "
        f"cost {C.COST_BPS_PER_SIDE} bps per side (also 10 and 40)",
        f"Sharpe: {D.CASH_NOTE}",
        "",
        "How often each new input was known: " + ", ".join(f"{k} {percent(v)}" for k, v in out["known"].items()),
        "",
        "Score (rank correlation between a model's order and what happened next, each month, averaged):",
        *(f"  {name:<22}{v['ic']['average']:+.3f}, above zero in {v['ic']['months_positive']:.0%} of "
          f"{int(v['ic']['months'])} months, t-statistic {v['ic']['t_stat']:.2f}"
          for name, v in out["versions"].items()),
        *(f"  {r.Index} minus {VERSIONS[r.Index][2]}: {r.ahead:+.3f} [{r.low:+.3f}, {r.high:+.3f}] (blocks of "
          f"{BLOCK_MONTHS} months)" for r in out["ahead"].itertuples()),
        "",
        "Yearly return before costs of each fifth of the ranking, from the lowest scores (1) to the highest (5):",
        out["fifths"].to_string(float_format=percent),
        "",
        out["stats"].to_string(formatters={"CAGR": percent, "Vol": percent, "Sharpe": "{:.2f}".format, "MaxDD": percent,
                                           "Turnover/yr": "{:.1f}x".format}),
        "",
        *(f"The stock that added the most to {name}: {v['best_stock']} ({v['best_contribution']:+.1%} summed)"
          for name, v in out["versions"].items()),
        "",
        f"Differences after costs, with 90% ranges ({I.RESAMPLES:,} resamples of {I.BLOCK_DAYS}-day blocks, "
        f"seed {I.SEED}):",
        *(f"  {r.strategy} vs {r.versus}: Sharpe {r.sharpe_diff:+.2f} [{r.sharpe_low:+.2f}, {r.sharpe_high:+.2f}], "
          f"yearly return {r.cagr_diff:+.1%} [{r.cagr_low:+.1%}, {r.cagr_high:+.1%}]"
          for r in out["ranges"].itertuples()),
        "",
        f"Headline, worded before the run: {headline(out['ranges'])}",
        "",
        f"Weights that {MAIN} learnt each December:",
        weights.to_string(float_format="{:+.3f}".format)])


def fingerprint() -> str:
    """Short hash of the company figures, to see whether they changed after a run. The file is unpacked first,
    because a packed one also holds the time it was made."""
    return hashlib.sha256(gzip.decompress(FIN.FILE.read_bytes())).hexdigest()[:12]


def run_and_save(first: str, last: str, end: str, note: str, folder=None, opening: str = "",
                 final: bool = False) -> None:
    """The study on the real prices and reports, for the decisions from first to last, held until end: saved, then
    printed.

    Without a folder it is the next numbered experiment. With one, it is the final run or its rehearsal. Only the final
    run opens the prices and the reports from 2024 on.
    """
    adj, dollar_volume, members = (table.loc[:end] for table in D.load_panel(final=final))
    if adj.index[-1] != pd.Timestamp(end):
        raise ValueError(f"the prices stop on {adj.index[-1].date()}, before {end}")
    spy, rsp = (D.benchmark_prices(name, final=final).loc[:end] for name in (C.BENCHMARK, "RSP"))
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    out = study(adj, dollar_volume, members, spy, rsp, D.daily_cash(adj.index), last_day, bankrupt, first, last, final)
    text, versions = report(out, opening), out["versions"]

    retrained = [d.date().isoformat() for d in out["retrained"]]
    by_december = lambda version, read: dict(zip(retrained, map(read, versions[version]["fitted"])))
    settings = {
        "sharpe": D.CASH_NOTE, "headline_model": MAIN, "headline": headline(out["ranges"]),
        "inputs": {name: inputs for name, (inputs, _, _) in VERSIONS.items()},
        "financials_fingerprint": fingerprint(),
        "share_known": {name: round(share, 4) for name, share in out["known"].items()},
        "train_start": TRAIN_START, "first_decision": first, "last_decision": last, "retrain_days": retrained,
        "rank_correlation": {name: {k: round(float(x), 4) for k, x in v["ic"].items()} for name, v in versions.items()},
        "best_stock": {name: v["best_stock"] for name, v in versions.items()},
        "ridge_penalty": M.RIDGE_PENALTY,
        "ridge_weights": {name: by_december(name, lambda w: {k: round(float(x), 4) for k, x in w.items()})
                          for name, (_, kind, _) in VERSIONS.items() if kind == "ridge"},
        "lightgbm_choices": {name: by_december(name, lambda model: list(model.choice))
                             for name, (_, kind, _) in VERSIONS.items() if kind == "lgb"},
        "known_limitations": [
            "49 of 890 index companies have no free price data, mostly ones that left in 2008-2010",
            "one flat cost per side for every stock and day; no taxes",
            "January 2024 to November 2026 was used once before, for both models without financials "
            "(results/final_check/)" if final else
            "2016 to 2023 was used before, for both models without financials (experiments 4 and 5)",
            "the company figures are read by fixed rules: 37 of 40 reports checked by hand had all four right",
            "no input says how cheap a stock is, because that needs share counts"]}
    if folder:
        settings["final"] = final
    E.save_run("with_financials", out["stats"], console_text=text, note=note,
               period=(out["daily"].index[0], out["daily"].index[-1]), data_dates=(adj.index[0], adj.index[-1]),
               comparison=out["ranges"], extra=settings,
               tables={"daily_returns": out["daily"], "monthly_scores": out["scores"],
                       "score_differences": out["ahead"], "fifths": out["fifths"]},
               folder=folder, log=final or folder is None)
    print("\n" + text)                                  # saved before it is shown


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="The models with company financials against the same without them")
    parser.add_argument("--note", default="ridge and LightGBM with five inputs from company reports, against the same "
                                          "models without them, top 50, 2016-2023",
                        help="one line: what this numbered experiment is")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--rehearsal", action="store_true", help="the final run's code on 2022 and 2023")
    which.add_argument("--final", action="store_true", help="January 2024 to November 2026, run once")
    args = parser.parse_args(argv)

    if args.final:
        folder = E.RESULTS / "with_financials_final"
        if reason := FC.refusal(folder):
            raise SystemExit(f"Refused: {reason}")
        run_and_save(*FINAL, "company financials, final run: the four versions of experiment 12 with nothing changed, "
                             "January 2024 to November 2026, run once", folder,
                     "FINAL RUN, done once. These years were used once before, for both models without financials",
                     final=True)
    elif args.rehearsal:
        run_and_save(*REHEARSAL, "company financials, rehearsal of the final run on 2022 and 2023",
                     E.RESULTS / "with_financials_final_rehearsal", "REHEARSAL of the final run, on 2022 and 2023")
    else:
        run_and_save(*TEST, args.note)


if __name__ == "__main__":
    main()
