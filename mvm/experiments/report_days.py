"""Exploratory, on years already used: does the three-month pattern in danger come from the companies' own quarterly
reports, and does the standard formula (HAR) catch up with ridge once it knows about them?

danger.py found two things. A stock's swings 3, 6, 9 and 12 months before say more about next month than the months
around them. And ridge, which sees each of the last 12 monthly swings, ranks next month's danger a little better than
HAR, which sees four averages. Companies report their results every three months, so the reports could explain both.

The rules and the sentences below were fixed before any result of this test. Until its one run on the real prices, the
code was only tried on made-up prices.

The test uses the same months, stocks, ridge penalty and December retraining as danger.py, with prices up to
30 November 2026, and only the 165 months with saved scores: 131 in results/exp_007_danger (2013 to 2023) and 34 in
results/danger_final (2024 to 2026). All 165 together decide; the two periods are shown beside them. Ranges are 90%
ranges of the average month (10,000 resamples of 6-month blocks, seed 0). The 95% ranges are saved too, but they decide
nothing.

Two checks come first, and the script stops if one fails:
    - HAR and Ridge (22 inputs), trained again on 2013 to 2023, give the same monthly scores as experiment 7 saved, to
      six decimals
    - the pattern on all days equals both saved three_month_pattern.csv files

Part A, the pattern. Its size is the average link of months 3, 6, 9 and 12 minus the average link of months 2, 4, 5, 7,
8, 10 and 11 (the links of danger.three_month_pattern). It is worked out three times:
    - on all days
    - without the report days: each announcement day (or the next trading day, if the market was closed) and the trading
      day after it are left out of the past swings and of next month's
    - without the control days: the same, but ten trading days earlier
The minimum numbers of days stay as they are in danger.py. report_dates.py says how an announcement day is found.

Part B, the standard formula. Two new rankings are trained in the same way as HAR, and compared month by month with the
saved scores of HAR and Ridge (22 inputs):
    HAR + report_due                  5 inputs: HAR's four, and whether a report is due next month (report_dates.py)
    HAR + report_due + usual_swing    6 inputs. usual_swing: if a report is due, the average of those of the last 12
                                      monthly swings whose month had a known announcement; if not, the average of those
                                      whose month had none. Missing if report_due is missing or there are no such months

Part C is only shown and decides nothing: ridge's lead over HAR when both are trained and scored on the swings without
the report days, and on those without the control days. The ten old inputs stay as they are. Which days to leave out is
known only afterwards, so this lead is not that of a forecast.

Sentence 1, from part A:
    - Leaving out the control days takes away a quarter of the pattern or more:
      "This test cannot tell whether the three-month pattern comes from the quarterly reports."
    - Otherwise it depends on how much leaving out the report days takes away.
      Three quarters or more: "The three-month pattern comes from the companies' own quarterly reports."
      A quarter or more: "The three-month pattern comes partly from the companies' own quarterly reports."
      Less than a quarter: "The three-month pattern does not come from the companies' own quarterly reports."

Sentence 2, from part B. "Clearly" means that the whole 90% range is on that side of zero:
    - HAR + report_due is not clearly better than HAR:
      "Telling the standard formula when a report is due does not help it."
    - Otherwise it depends on HAR with both new inputs against ridge.
      Ridge is clearly better: "Told about the reports, the standard formula makes up X% of ridge's lead." X is what HAR
      with both gains over HAR, divided by ridge's lead over HAR.
      Neither is clearly better: "Told about the reports, the standard formula catches up with ridge."
      HAR with both is clearly better: "Told about the reports, the standard formula does better than ridge."

Run: python -m mvm.experiments.report_days   experiment 14, run once; refuses if git has uncommitted changes or
                                             results/exp_014_report_days/ exists. It needs the prices (data.py) and the
                                             calendar (report_dates.py), and takes a few minutes. Everything is saved
                                             before it is printed
"""
from __future__ import annotations

import argparse
import hashlib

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
from mvm.experiments import danger as DG
from mvm.experiments import final_check as FC
from mvm.experiments import paper_numbers as PN
from mvm.sources import data as D
from mvm.sources import report_dates as RD
from mvm.sources import universe as U

LABEL = "Exploratory, on years already used"
FOLDER = "exp_014_report_days"
LAST_PRICES = DG.FINAL[1]                                   # 30 November 2026
SAVED = {"2013 to 2023": "exp_007_danger", "2024 to 2026": "danger_final"}      # the two periods and their runs
ALL = "all months"                                          # both periods together: this one decides

ALL_DAYS, NO_REPORTS, NO_CONTROLS = "all days", "without the report days", "without the control days"
CONTROL = 10                                                # the control days are this many trading days earlier
QUARTERS, BETWEEN = [3, 6, 9, 12], [2, 4, 5, 7, 8, 10, 11]  # the months before, for the size of the pattern

HAR, RIDGE = DG.FORMULA, DG.MAIN
DUE, BOTH = "HAR + report_due", "HAR + report_due + usual_swing"
INPUTS = {HAR: list(DG.WINDOWS), RIDGE: [*F.INPUTS, *DG.MONTHS], DUE: [*DG.WINDOWS, "report_due"],
          BOTH: [*DG.WINDOWS, "report_due", "usual_swing"]}
PAIRS = [(DUE, HAR), (BOTH, HAR), (RIDGE, HAR), (RIDGE, DUE), (RIDGE, BOTH)]    # the first minus the second
SAME_SCORE, SAME_LINK = 5e-7, 1e-7                          # six decimals; the pattern was saved with eight digits


# The days to leave out, and the new input that needs swings

def days_left_out(announced: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index,
                  earlier: int = 0) -> pd.DataFrame:
    """True on each company's announcement days (or the next trading day, if the market was closed) and on the trading
    day after each. With earlier, all of them move back by that many trading days."""
    inside = announced[announced["day"].between(index[0], index[-1]) & announced["company_id"].isin(columns)]
    row, column = index.searchsorted(inside["day"]) - earlier, columns.get_indexer(inside["company_id"])
    out = np.zeros((len(index), len(columns)), dtype=bool)
    for at in (row, row + 1):
        ok = (at >= 0) & (at < len(index))
        out[at[ok], column[ok]] = True
    return pd.DataFrame(out, index=index, columns=columns)


def usual_swing(announced: pd.DataFrame, due: pd.DataFrame, past: dict[str, pd.DataFrame],
                index: pd.DatetimeIndex) -> pd.DataFrame:
    """The input usual_swing, decisions x companies, from report_due and danger.past_swings. A month runs from the day
    after one month-end to the next month-end, like its swing."""
    ends, out = B.month_end_dates(index), {}
    month = pd.Series(ends.searchsorted(announced["day"]), index=announced.index)
    for d, is_due in due.iterrows():
        before = (ends.get_loc(d) - month + 1)[announced["known"] <= d]                     # 1: the month ending on d
        before = before[before.between(1, 12)]
        had = pd.crosstab(announced.loc[before.index, "company_id"], before) > 0
        had = had.reindex(index=due.columns, columns=range(1, 13), fill_value=False)
        swings = pd.DataFrame({k: past[name].loc[d] for k, name in enumerate(DG.MONTHS, start=1)})
        out[d] = swings.where(had.eq(is_due == 1, axis=0)).mean(axis=1).where(is_due.notna())
    return pd.DataFrame(out).T


# The test

def size(links: pd.Series) -> float:
    """The size of the pattern: how much more months 3, 6, 9 and 12 say than the months between them."""
    return float(links[QUARTERS].mean() - links[BETWEEN].mean())


def saved_runs() -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """What danger.py saved for each period: the monthly scores of HAR and ridge, and the pattern."""
    out = {}
    for period, folder in SAVED.items():
        scores = pd.read_csv(E.RESULTS / folder / "monthly_scores.csv", index_col="decision", parse_dates=True)
        pattern = pd.read_csv(E.RESULTS / folder / "three_month_pattern.csv", index_col="months_before")["link"]
        out[period] = scores[[HAR, RIDGE]], pattern
    return out


def check(again: pd.DataFrame, links: dict, saved: dict) -> dict[str, dict[str, float]]:
    """The two checks that come first: the largest difference from what danger.py saved, in each period. Stops if the
    scores of 2013 to 2023 or one of the patterns are not the same. The scores of 2024 to 2026 are only shown."""
    scores = {period: float((again.loc[table.index] - table).abs().max(axis=None, skipna=False))
              for period, (table, _) in saved.items()}
    patterns = {period: float((links[ALL_DAYS, period] - pattern).abs().max(skipna=False))
                for period, (_, pattern) in saved.items()}
    first = next(iter(saved))
    if not scores[first] < SAME_SCORE:
        raise SystemExit(f"STOP: HAR and ridge do not repeat the monthly scores that {SAVED[first]} saved (largest "
                         f"difference {scores[first]:.1e}). No result was shown or saved")
    for period, gap in patterns.items():
        if not gap < SAME_LINK:
            raise SystemExit(f"STOP: the pattern on all days is not the one that {SAVED[period]} saved (largest "
                             f"difference {gap:.1e}). No result was shown or saved")
    return {"scores": scores, "pattern": patterns}


def study(prices: pd.DataFrame, dollar_volume: pd.DataFrame, members: pd.DataFrame | None, market: pd.Series,
          announced: pd.DataFrame, saved: dict, last_day: dict | None = None, bankrupt=()) -> dict:
    """The two checks, then parts A, B and C, on the months with saved scores."""
    decisions = WF.decision_days(prices.index)
    allowed = WF.eligible(prices, members, decisions)
    moves = DG.daily_moves(prices, last_day, bankrupt)
    scores = pd.concat([table for table, _ in saved.values()])
    months = {ALL: scores.index, **{period: table.index for period, (table, _) in saved.items()}}

    def swings_of(kept: pd.DataFrame) -> tuple:
        """From daily moves: the past swings, next month's, its ranks, and the pattern in each period."""
        past, real = DG.past_swings(kept, decisions), DG.next_swings(kept, decisions).where(allowed)
        links = {period: DG.three_month_pattern(past, real.loc[these]) for period, these in months.items()}
        return past, WF.rank_scale(real, allowed), links

    def ranked(name: str, features, labels) -> tuple[pd.Series, list]:
        """One ranking through the walk-forward test: its monthly scores and its weights each December."""
        weights = []

        def fit_and_keep(X, y):
            weights.append(M.fit_ridge(X, y))
            return weights[-1]

        predictions = WF.walk_forward(fit_and_keep, M.predict_ridge, lambda d: features(d)[INPUTS[name]], labels,
                                      decisions, prices.index, months[ALL][0], months[ALL][-1])
        return WF.monthly_scores(predictions, labels).loc[months[ALL]], weights

    def features_with(extra: dict) -> F.Features:
        return F.Features(prices, dollar_volume, market, allowed, extra=extra)

    # All days: the two checks, and then the two new rankings
    past, labels, on_all_days = swings_of(moves)
    links = {(ALL_DAYS, period): found for period, found in on_all_days.items()}
    due = RD.report_due(announced, RD.result_days(decisions, prices.index), prices.columns)
    usual = usual_swing(announced, due, past, prices.index)
    features = features_with({**past, "report_due": due, "usual_swing": usual})
    again = pd.DataFrame({name: ranked(name, features, labels)[0] for name in (HAR, RIDGE)})
    checked = check(again, links, saved)

    weights = {}
    for name in (DUE, BOTH):
        scores[name], weights[name] = ranked(name, features, labels)

    # The same without the report days, and without the control days
    other = {}
    for way, earlier in {NO_REPORTS: 0, NO_CONTROLS: CONTROL}.items():
        past, labels, found = swings_of(moves.mask(days_left_out(announced, prices.index, prices.columns, earlier)))
        links |= {(way, period): pattern for period, pattern in found.items()}
        features_now = features_with(past)
        other[way] = pd.DataFrame({name: ranked(name, features_now, labels)[0] for name in (HAR, RIDGE)})

    links = pd.DataFrame(links).T.rename_axis(["days", "period"])
    sizes = pd.DataFrame({way: {period: size(links.loc[(way, period)]) for period in months}
                          for way in (ALL_DAYS, NO_REPORTS, NO_CONTROLS)}).rename_axis("period")
    ranges = [differences(scores.loc[these], PAIRS).assign(period=period, days=ALL_DAYS)
              for period, these in months.items()]
    ranges += [differences(table.loc[these], [(RIDGE, HAR)]).assign(period=period, days=way)
               for way, table in other.items() for period, these in months.items()]
    asked = allowed.loc[months[ALL]]
    return {
        "months": months, "links": links, "sizes": sizes, "scores": scores.rename_axis("decision"), "other": other,
        "ranges": pd.concat(ranges, ignore_index=True), "weights": weights, "checked": checked,
        "known": {name: float((features.raw[name].reindex(asked.index).notna() & asked).sum(axis=None)
                              / asked.sum(axis=None)) for name in ("report_due", "usual_swing")},
        "retrained": WF.retrain_days(decisions, months[ALL][0], months[ALL][-1]),
        "period": (RD.result_days(decisions, prices.index).loc[months[ALL][0], "first"],
                   RD.result_days(decisions, prices.index).loc[months[ALL][-1], "last"])}


def differences(scores: pd.DataFrame, pairs) -> pd.DataFrame:
    """The first ranking's score minus the second's, for each pair: the average month, and the ends of its 90% and its
    95% range, both cut from the same resamples (inference.mean_range draws them in the same way)."""
    rows = []
    for name, versus in pairs:
        gap = scores[name] - scores[versus]
        ends = np.percentile(PN.averages(gap), [I.LOW, I.HIGH, 2.5, 97.5])
        rows.append({"ranking": name, "versus": versus, "score_diff": gap.mean(),
                     **dict(zip(["score_low", "score_high", "score_low_95", "score_high_95"], ends)),
                     "block_months": DG.BLOCK_MONTHS, "resamples": I.RESAMPLES, "seed": I.SEED})
    return pd.DataFrame(rows)


# The two sentences

def taken_away(sizes: pd.DataFrame) -> pd.DataFrame:
    """The share of the pattern that leaving out the report days, or the control days, takes away."""
    return 1 - sizes[[NO_REPORTS, NO_CONTROLS]].div(sizes[ALL_DAYS], axis=0)


def sentence_1(sizes: pd.DataFrame) -> str:
    """What part A says about where the pattern comes from, from all months together."""
    reports, controls = taken_away(sizes).loc[ALL, [NO_REPORTS, NO_CONTROLS]]
    if controls >= 0.25:
        return "This test cannot tell whether the three-month pattern comes from the quarterly reports."
    if reports >= 0.75:
        return "The three-month pattern comes from the companies' own quarterly reports."
    if reports >= 0.25:
        return "The three-month pattern comes partly from the companies' own quarterly reports."
    return "The three-month pattern does not come from the companies' own quarterly reports."


def sentence_2(ranges: pd.DataFrame) -> str:
    """What part B says about HAR and the reports, from all months together."""
    found = ranges[(ranges["period"] == ALL) & (ranges["days"] == ALL_DAYS)].set_index(["ranking", "versus"])
    if not found.loc[(DUE, HAR), "score_low"] > 0:
        return "Telling the standard formula when a report is due does not help it."
    if found.loc[(RIDGE, BOTH), "score_low"] > 0:
        share = found.loc[(BOTH, HAR), "score_diff"] / found.loc[(RIDGE, HAR), "score_diff"]
        return f"Told about the reports, the standard formula makes up {share:.0%} of ridge's lead."
    if found.loc[(RIDGE, BOTH), "score_high"] < 0:
        return "Told about the reports, the standard formula does better than ridge."
    return "Told about the reports, the standard formula catches up with ridge."


# The experiment

def report(out: dict) -> tuple[pd.DataFrame, str]:
    """The table of scores, and the text to print and save."""
    months, sizes, ranges = out["months"], out["sizes"], out["ranges"]
    stats = pd.DataFrame({name: R.ic_summary(out["scores"][name]) for name in (HAR, DUE, BOTH, RIDGE)}).T
    stats = stats.rename(columns={"average": "score"}).rename_axis("ranking")
    for period in SAVED:
        stats[f"score_{period.replace(' ', '_')}"] = out["scores"].loc[months[period]].mean()

    def lines(days: str, name: str, versus: str) -> list[str]:
        found = ranges[(ranges["days"] == days) & (ranges["ranking"] == name) & (ranges["versus"] == versus)]
        return [f"    {r.period:<14}{r.score_diff:+.4f}   90% [{r.score_low:+.4f}, {r.score_high:+.4f}]   "
                f"95% [{r.score_low_95:+.4f}, {r.score_high_95:+.4f}]" for r in found.itertuples()]

    three = "{:.3f}".format
    shown = pd.DataFrame({period: out["scores"].loc[these, list(stats.index)].mean()
                          for period, these in months.items()})
    text = "\n".join([
        f"{LABEL}. Run once",
        "Do the companies' own quarterly reports explain the three-month pattern in danger, and does the standard "
        "formula (HAR) catch up with ridge once it knows about them?",
        f"{len(months[ALL])} months with saved scores: " + " and ".join(
            f"{len(months[period])} of {SAVED[period]} (decided {months[period][0].date()} to "
            f"{months[period][-1].date()})" for period in SAVED) + ". All together decide",
        "Checks: HAR and ridge, trained again, repeat the saved monthly scores (largest difference: " + ", ".join(
            f"{gap:.0e} in {period}" for period, gap in out["checked"]["scores"].items()) + "), and the pattern on all "
        "days repeats both saved files",
        "",
        "PART A. How well the swing of each past month (1 to 12 months before) goes with next month's, all months:",
        out["links"].xs(ALL, level="period").to_string(float_format="{:+.3f}".format),
        "",
        "The size of the pattern (months 3, 6, 9 and 12 minus the months between them):",
        sizes.to_string(float_format=three),
        "",
        "The share of it that is taken away by leaving out these days:",
        taken_away(sizes).to_string(float_format="{:.0%}".format),
        "",
        f"SENTENCE 1: {sentence_1(sizes)}",
        "",
        "PART B. Score of each ranking (rank correlation with the real swings, each month, averaged):",
        shown.to_string(float_format=three),
        "",
        f"Differences, with ranges ({I.RESAMPLES:,} resamples of {DG.BLOCK_MONTHS}-month blocks, seed {I.SEED}); the "
        "90% range over all months decides:",
        *(line for name, versus in PAIRS for line in (f"  {name} minus {versus}", *lines(ALL_DAYS, name, versus))),
        "",
        "How often each new input was known: " + ", ".join(f"{k} {v:.1%}" for k, v in out["known"].items()),
        "",
        f"SENTENCE 2: {sentence_2(ranges)}",
        "",
        "PART C. Only shown, decides nothing. Ridge minus HAR when both are trained and scored on the swings without "
        "some days:",
        *(line for way, table in out["other"].items() for line in (
            f"  {way} (all months: ridge {table[RIDGE].mean():.3f}, HAR {table[HAR].mean():.3f})",
            *lines(way, RIDGE, HAR)))])
    return stats, text


def fingerprint() -> str:
    """Short hash of the calendar, to see whether it changed after the run."""
    return hashlib.sha256(RD.load().to_csv(index=False, lineterminator="\n").encode()).hexdigest()[:12]


def run_and_save(folder) -> None:
    """The one run on the real prices: saved, then printed."""
    saved = saved_runs()
    adj, dollar_volume, members = (table.loc[:LAST_PRICES] for table in D.load_panel(final=True))
    market = D.benchmark_prices(C.BENCHMARK, final=True).loc[:LAST_PRICES]
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    out = study(adj, dollar_volume, members, market, RD.load(), saved, last_day, bankrupt)
    stats, text = report(out)

    retrained = [d.date().isoformat() for d in out["retrained"]]
    settings = {
        "label": LABEL,
        "predicts": "each stock's swing from the close after a decision to the close after the next one",
        "sentence_1": sentence_1(out["sizes"]), "sentence_2": sentence_2(out["ranges"]),
        "inputs": {name: INPUTS[name] for name in (HAR, DUE, BOTH, RIDGE)},
        "saved_scores_used": {name: list(SAVED.values()) for name in (HAR, RIDGE)},
        "months": {period: len(these) for period, these in out["months"].items()},
        "control_days_earlier": CONTROL, "ridge_penalty": M.RIDGE_PENALTY, "delay_days": C.DELAY,
        "retrain_days": retrained,
        "min_days": {"next_month": DG.MIN_NEXT, "past_month": DG.MIN_PAST, "window_share": DG.WINDOW_SHARE},
        "largest_difference_in_the_checks": out["checked"],
        "share_known": {name: round(share, 4) for name, share in out["known"].items()},
        "calendar_fingerprint": fingerprint(),
        "ridge_weights": {name: {d: {k: round(float(v), 4) for k, v in m.items()} for d, m in zip(retrained, weights)}
                          for name, weights in out["weights"].items()},
        "known_limitations": [
            "every one of these months had been used before, for the danger rankings and for the return models",
            "49 of 890 index companies have no free price data, mostly ones that left in 2008-2010",
            "companies that left the index before the end of 2011 and two banks have no announcement days",
            "parts A and C leave days out with hindsight: an announcement can take away days from before a decision",
            f"a stock with fewer than {DG.MIN_NEXT} days that count in the month has no score that month"]}
    without = {f"{name}, {way}": table[name] for way, table in out["other"].items() for name in (HAR, RIDGE)}
    first = ["period", "days", "ranking", "versus"]
    E.save_run("report_days", stats, console_text=text, period=out["period"], data_dates=(adj.index[0], adj.index[-1]),
               note="exploratory, on years already used: danger's three-month pattern without the days of the "
                    "quarterly reports, and HAR told when a report is due, 2013 to November 2026, run once",
               comparison=out["ranges"][[*first, *out["ranges"].columns.drop(first)]], extra=settings,
               tables={"monthly_scores": out["scores"].assign(**without),
                       "three_month_pattern": out["links"],
                       "pattern_size": out["sizes"].join(taken_away(out["sizes"]).add_prefix("taken away "))},
               folder=folder)
    print("\n" + text)                                      # saved before it is shown


def main(argv=None) -> None:
    argparse.ArgumentParser(description=f"{LABEL}: do the quarterly reports explain the three-month pattern in danger? "
                                        "Experiment 14, run once").parse_args(argv)
    folder = E.RESULTS / FOLDER
    if reason := FC.refusal(folder):
        raise SystemExit(f"Refused: {reason}")
    run_and_save(folder)


if __name__ == "__main__":
    main()
