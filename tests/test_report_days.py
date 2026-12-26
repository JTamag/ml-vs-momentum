"""Tests for the report days: which days are left out, what is known when, what the test says when a pattern is planted
on the report days or on other days, and the one saved run. Every price, company and report here is made up."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import walkforward as WF
from mvm.experiments import danger as DG
from mvm.experiments import report_days as RP
from mvm.sources import report_dates as RD

DAYS = pd.bdate_range("2008-12-01", "2012-11-30")
STOCKS = [f"S{i:02d}" for i in range(60)]
PERIODS = {"2013 to 2023": ("2010-12-31", "2011-11-30", "2011-12-30"),          # first and last decision, last price
           "2024 to 2026": ("2011-12-30", "2012-11-30", "2012-11-30")}
day = pd.Timestamp


def calendar(**days):
    """A calendar from {company: [announcement day, or (day, known from)]}."""
    rows = [(cid, *map(day, d if isinstance(d, tuple) else (d, d))) for cid, own in days.items() for d in own]
    return pd.DataFrame(rows, columns=["company_id", "day", "known"])


def every_quarter(stocks=STOCKS, end="2012-12-31"):
    """Each stock announces its results every 13 weeks, and no two stocks on the same days."""
    first = pd.bdate_range("2008-06-02", periods=len(stocks))
    return calendar(**{stock: pd.date_range(start, end, freq="91D") for stock, start in zip(stocks, first)})


def made_up(on_reports: dict[int, float] = {}, every_third_month: float = 1.0) -> pd.DataFrame:
    """Prices of 60 stocks, each with its own usual swing. on_reports {k: times}: on the k-th trading day after each
    of its reports and on the next one, a stock moves that many times as much. every_third_month: the same for a whole
    month, not the same one for all stocks and not tied to the reports."""
    rng = np.random.default_rng(0)
    usual = rng.uniform(0.008, 0.02, len(STOCKS))
    third = ((DAYS.year * 12 + DAYS.month).to_numpy()[:, None] + rng.integers(0, 3, len(STOCKS))) % 3 == 0
    times = np.where(third, every_third_month, 1.0)
    for stock, announced in every_quarter()[["company_id", "day"]].itertuples(index=False):
        for after, much in on_reports.items():
            if DAYS[20] <= announced <= DAYS[-20]:
                at = DAYS.get_loc(announced) + after
                times[at:at + 2, STOCKS.index(stock)] = much
    returns = rng.normal(0, 1, times.shape) * usual * times
    return pd.DataFrame(100 * np.cumprod(1 + returns.clip(-0.5, 0.5), axis=0), index=DAYS, columns=STOCKS)


def what_danger_saved(prices):
    """The scores and the pattern of danger.py for two periods, each with prices that stop at its end. As in the real
    files, the month between them has no score."""
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(DG, "RANKINGS", {name: DG.RANKINGS[name] for name in (DG.MAIN, DG.LAST_YEAR, DG.FORMULA)})
        for period, (first, last, end) in PERIODS.items():
            seen = prices.loc[:end]
            found = DG.study(seen, seen * 0 + 1e6, None, seen.mean(axis=1), first=first, last=last)
            out[period] = found["scores"][[RP.HAR, RP.RIDGE]], found["pattern"]
    return out


def study(prices, saved, announced=None):
    announced = every_quarter() if announced is None else announced
    return RP.study(prices, prices * 0 + 1e6, None, prices.mean(axis=1), announced, saved)


@pytest.fixture(scope="module")
def planted():
    """Prices that are wild on the report days, what danger.py saves for them, and the test."""
    prices = made_up({0: 6.0})
    saved = what_danger_saved(prices)
    return prices, saved, study(prices, saved)


# The days to leave out

def test_the_announcement_day_and_the_trading_day_after_it_are_left_out():
    index = pd.DatetimeIndex(["2014-04-15", "2014-04-16", "2014-04-17", "2014-04-21", "2014-04-22"])
    announced = calendar(A=["2014-04-17"], B=["2014-04-18"], C=["2014-04-22"], D=["2014-04-23", "2014-04-12"],
                         OUT=["2014-04-16"])                        # 18 April 2014 was Good Friday, a closed day
    out = RP.days_left_out(announced, index, pd.Index(list("ABCDE")))
    left = {name: [str(d.date()) for d in index[out[name]]] for name in out}
    assert left == {"A": ["2014-04-17", "2014-04-21"], "B": ["2014-04-21", "2014-04-22"], "C": ["2014-04-22"],
                    "D": [], "E": []}                               # D: after the last price, and before the first


def test_the_control_days_are_ten_trading_days_earlier():
    announced = calendar(A=["2014-05-01"], B=["2014-04-05"], C=["2014-04-15"])
    index = pd.bdate_range("2014-04-01", "2014-05-30").drop("2014-04-18")
    out = RP.days_left_out(announced, index, pd.Index(list("ABC")), earlier=10)
    assert index[out["A"]].tolist() == [day("2014-04-16"), day("2014-04-17")]
    assert index[out["C"]].tolist() == [day("2014-04-01"), day("2014-04-02")]
    assert not out["B"].any()                                       # ten days earlier, there are no prices yet
    assert RP.CONTROL == 10


def test_days_left_out_count_nowhere_in_the_swings():
    prices = made_up()[["S00", "S01"]]
    announced = calendar(S00=["2012-03-14"])
    moves = DG.daily_moves(prices)
    left = moves.mask(RP.days_left_out(announced, DAYS, prices.columns))
    decisions = WF.decision_days(DAYS)
    march = moves["S00"].loc["2012-03-01":"2012-03-30"].drop([day("2012-03-14"), day("2012-03-15")])
    assert DG.past_swings(left, decisions)["swing_m1"].loc["2012-03-30", "S00"] == pytest.approx(
        np.sqrt((march ** 2).mean() * 252))
    result = moves["S00"].loc["2012-03-02":"2012-04-02"].drop([day("2012-03-14"), day("2012-03-15")])
    assert DG.next_swings(left, decisions).loc["2012-02-29", "S00"] == pytest.approx(
        np.sqrt((result ** 2).mean() * 252))
    pd.testing.assert_series_equal(left["S01"], moves["S01"])


# The input usual_swing

DECISION = day("2012-10-31")
LAST_12 = {"swing_m1": "2012-10-10", "swing_m4": "2012-07-10", "swing_m7": "2012-04-10", "swing_m10": "2012-01-10"}


def usual(announced, due, swings=None):
    """usual_swing on 31 October 2012 for stock A, whose swings 1 to 12 months before are 1 to 12."""
    swings = {k: float(k) for k in range(1, 13)} | (swings or {})
    past = {name: pd.DataFrame({"A": [swings[k]]}, index=[DECISION]) for k, name in enumerate(DG.MONTHS, start=1)}
    return RP.usual_swing(announced, pd.DataFrame({"A": [due]}, index=[DECISION]), past, DAYS).loc[DECISION, "A"]


def test_the_usual_swing_of_months_with_a_report_or_of_those_without_one():
    announced = calendar(A=LAST_12.values(), B=["2012-09-10"])
    assert usual(announced, due=1.0) == pytest.approx((1 + 4 + 7 + 10) / 4)
    assert usual(announced, due=0.0) == pytest.approx((78 - 22) / 8)
    assert np.isnan(usual(announced, due=np.nan))
    assert usual(announced, due=1.0, swings={4: np.nan}) == pytest.approx((1 + 7 + 10) / 3)
    assert np.isnan(usual(calendar(B=["2012-09-10"]), due=1.0))     # no month with a report
    older = calendar(A=[*LAST_12.values(), "2011-10-31", "2011-11-01"])     # 13 and 12 months before
    assert usual(older, due=1.0) == pytest.approx((1 + 4 + 7 + 10 + 12) / 5)


def test_a_month_runs_from_the_day_after_one_month_end_to_the_next():
    assert usual(calendar(A=["2012-08-31"]), due=1.0) == 3          # August's last trading day
    assert usual(calendar(A=["2012-09-01"]), due=1.0) == 2          # a Saturday: the market reacts in September
    assert usual(calendar(A=["2012-10-31"]), due=1.0) == 1          # the decision day itself
    twice = calendar(A=["2012-08-08", "2012-08-09", "2012-05-08"])  # two reports in a month: still one month
    assert usual(twice, due=1.0) == pytest.approx((3 + 6) / 2)


def test_an_announcement_filed_later_changes_no_earlier_input():
    prices, table = made_up(), every_quarter()
    moves, decisions = DG.daily_moves(prices), WF.decision_days(DAYS)
    past, days = DG.past_swings(moves, decisions), RD.result_days(decisions, DAYS)
    filed = day("2011-06-10")
    late = calendar(**{stock: [("2011-06-06", filed), ("2011-04-20", filed)] for stock in STOCKS})
    inputs = []
    for announced in (table, pd.concat([table, late], ignore_index=True)):
        due = RD.report_due(announced, days, prices.columns)
        inputs.append((due, RP.usual_swing(announced, due, past, DAYS)))
    early = days.index < filed
    assert early.sum() > 12 and inputs[0][1][early].notna().any(axis=None)
    for before, after in zip(*inputs):
        pd.testing.assert_frame_equal(before[early], after[early])
        assert not before[~early].equals(after[~early])


# The test, on made-up prices with a planted pattern

@pytest.mark.parametrize("prices, sentence", [
    ({"on_reports": {5: 6.0}}, "does not come from the companies' own quarterly reports."),     # a week after each one
    ({"every_third_month": 3.0}, "does not come from the companies' own quarterly reports."),
    ({"on_reports": {0: 3.0, 5: 3.0}}, "comes partly from the companies' own quarterly reports."),
    ({"on_reports": {-10: 6.0}}, "This test cannot tell whether")])                             # on the control days
def test_a_pattern_on_other_days_is_not_blamed_on_the_reports(prices, sentence, planted, monkeypatch):
    monkeypatch.setattr(RP, "check", lambda *args: {})              # of what danger saved, only the months count here
    out = study(made_up(**prices), planted[1])
    assert (out["sizes"][RP.ALL_DAYS] > 0.15).all()
    assert sentence in RP.sentence_1(out["sizes"])


def test_a_pattern_on_the_report_days_comes_from_the_reports_and_the_formula_learns_it(planted):
    out = planted[2]
    sizes = out["sizes"].loc[RP.ALL]
    assert sizes[RP.ALL_DAYS] > 0.3 and abs(sizes[RP.NO_REPORTS]) < 0.05 and sizes[RP.NO_CONTROLS] > 0.3
    assert RP.sentence_1(out["sizes"]) == "The three-month pattern comes from the companies' own quarterly reports."
    scores = out["scores"].mean()
    assert scores[RP.DUE] > scores[RP.HAR] + 0.05 and scores[RP.BOTH] > scores[RP.HAR] + 0.05
    assert RP.sentence_2(out["ranges"]).startswith("Told about the reports, the standard formula")
    lead = {way: (table[RP.RIDGE] - table[RP.HAR]).mean() for way, table in out["other"].items()}
    assert scores[RP.RIDGE] - scores[RP.HAR] > 0.05 and lead[RP.NO_CONTROLS] > 0.05
    assert abs(lead[RP.NO_REPORTS]) < 0.03                          # nothing left for ridge to see


def test_what_happens_on_the_report_days_changes_nothing_once_they_are_left_out(planted, monkeypatch):
    _, saved, wild = planted
    monkeypatch.setattr(RP, "check", lambda *args: {})              # of what danger saved, only the months count here
    calm = study(made_up(), saved)                                  # the same prices, but with quiet report days
    pd.testing.assert_frame_equal(calm["links"].loc[[RP.NO_REPORTS]], wild["links"].loc[[RP.NO_REPORTS]])
    pd.testing.assert_series_equal(calm["other"][RP.NO_REPORTS][RP.HAR], wild["other"][RP.NO_REPORTS][RP.HAR])
    for way in (RP.ALL_DAYS, RP.NO_CONTROLS):
        assert ((calm["links"] - wild["links"]).loc[(way, RP.ALL), RP.QUARTERS] < -0.1).all()


def test_companies_outside_the_index_change_nothing(planted):
    prices, saved, alone = planted
    outside = prices.iloc[::-1, :10].set_axis(prices.index).add_prefix("OUT")
    both = pd.concat([outside, prices], axis=1)
    members = pd.DataFrame(True, index=both.index, columns=both.columns)
    members[outside.columns] = False
    announced = pd.concat([every_quarter(list(outside)), every_quarter()], ignore_index=True)
    out = RP.study(both, both * 0 + 1e6, members, prices.mean(axis=1), announced, saved)
    for table in ("scores", "links", "sizes", "ranges"):
        pd.testing.assert_frame_equal(out[table], alone[table])
    pd.testing.assert_frame_equal(out["other"][RP.NO_REPORTS], alone["other"][RP.NO_REPORTS])
    assert out["known"] == alone["known"]


def test_the_months_the_inputs_and_the_saved_scores_are_those_of_danger(planted):
    _, saved, out = planted
    assert {period: len(these) for period, these in out["months"].items()} == {
        RP.ALL: 21, "2013 to 2023": 11, "2024 to 2026": 10}
    assert day("2011-11-30") not in out["scores"].index             # it has a result now, but no saved score
    both = pd.concat([table for table, _ in saved.values()])
    pd.testing.assert_frame_equal(out["scores"][[RP.HAR, RP.RIDGE]], both, check_names=False)
    for period, (_, pattern) in saved.items():
        pd.testing.assert_series_equal(out["links"].loc[(RP.ALL_DAYS, period)], pattern, check_names=False)
    assert [list(w.index) for w in out["weights"][RP.DUE]] == [[*DG.WINDOWS, "report_due"]] * 2
    assert [list(w.index) for w in out["weights"][RP.BOTH]] == [[*DG.WINDOWS, "report_due", "usual_swing"]] * 2
    assert RP.INPUTS[RP.HAR] == DG.RANKINGS[DG.FORMULA][0] and RP.INPUTS[RP.RIDGE] == DG.RANKINGS[DG.MAIN][0]
    assert [str(d.date()) for d in out["retrained"]] == ["2010-12-31", "2011-12-30"]
    links = pd.Series(range(1, 13), index=range(1, 13))
    assert RP.size(links) == pytest.approx((3 + 6 + 9 + 12) / 4 - (2 + 4 + 5 + 7 + 8 + 10 + 11) / 7)


def test_later_prices_and_later_filings_change_no_earlier_score(planted, monkeypatch):
    prices, saved, before = planted
    cut = day("2011-10-14")
    changed = prices.copy()
    later = changed.index > cut
    changed.loc[later] *= 1 + np.random.default_rng(9).uniform(-0.3, 0.3, (later.sum(), len(STOCKS)))
    moved = every_quarter()
    moved.loc[moved["day"] > cut, ["day", "known"]] += pd.Timedelta(days=21)
    monkeypatch.setattr(RP, "check", lambda *args: {})              # the saved scores are those of the old prices
    after = study(changed, saved, moved)
    early = before["scores"].index < "2011-09-15"                   # their results ended before the cut
    assert early.sum() == 9
    for name in (RP.DUE, RP.BOTH):
        pd.testing.assert_series_equal(before["scores"][name][early], after["scores"][name][early])
        assert not before["scores"][name][~early].equals(after["scores"][name][~early])


def test_the_ranges_are_those_of_danger_and_the_wider_ones_come_from_the_same_resamples(planted):
    out = planted[2]
    ranges = out["ranges"].set_index(["days", "period", "ranking", "versus"])
    assert len(ranges) == 5 * 3 + 2 * 3 and (ranges["block_months"] == 6).all()
    first = out["months"]["2013 to 2023"]
    gap = (out["scores"][RP.RIDGE] - out["scores"][RP.HAR])[first]
    row = ranges.loc[(RP.ALL_DAYS, "2013 to 2023", RP.RIDGE, RP.HAR)]
    assert (row["score_diff"], row["score_low"], row["score_high"]) == pytest.approx(I.mean_range(gap, 6))
    monthly = gap.to_numpy()
    averages = monthly[I.resampled_days(I.block_starts(len(monthly), 6), len(monthly), 6)].mean(axis=1)
    assert (row["score_low_95"], row["score_high_95"]) == pytest.approx(tuple(np.percentile(averages, [2.5, 97.5])))
    without = out["other"][RP.NO_REPORTS]
    part_c = ranges.loc[(RP.NO_REPORTS, RP.ALL, RP.RIDGE, RP.HAR), "score_diff"]
    assert part_c == pytest.approx((without[RP.RIDGE] - without[RP.HAR]).mean())


# The checks that come first

def test_it_stops_if_danger_is_not_repeated(planted):
    _, saved, out = planted
    links = {key: row for key, row in out["links"].iterrows()}
    again, (first, second) = pd.concat([table for table, _ in saved.values()]), saved

    def check(period, score=0.0, link=0.0):
        """The two checks, with one saved score and one link of a period moved by this much."""
        scores, pattern = (table.copy() for table in saved[period])
        scores.iloc[3, 1] += score
        pattern[5] += link
        return RP.check(again, links, saved | {period: (scores, pattern)})

    assert check(first, 4e-7, 9e-8)["scores"][first] == pytest.approx(4e-7)             # the same to six decimals
    for wrong in (1e-5, -1e-5, np.nan):
        with pytest.raises(SystemExit, match="STOP: HAR and ridge do not repeat the monthly scores that exp_007"):
            check(first, score=wrong)
        for period, folder in ((first, "exp_007_danger"), (second, "danger_final")):
            with pytest.raises(SystemExit, match=f"STOP: the pattern on all days is not the one that {folder} saved"):
                check(period, link=wrong)
    shown = check(second, score=1e-5)["scores"]                     # these are only shown, as the rule says
    assert shown[second] == pytest.approx(1e-5) and shown[first] == 0


# The sentences

def sizes(without_reports, without_controls):
    table = pd.DataFrame({RP.ALL_DAYS: 1.0, RP.NO_REPORTS: 5.0, RP.NO_CONTROLS: -5.0}, index=[RP.ALL, *RP.SAVED])
    table.loc[RP.ALL, [RP.NO_REPORTS, RP.NO_CONTROLS]] = without_reports, without_controls
    return table                                                    # the two periods alone decide nothing


def test_the_first_sentence_follows_the_pattern_over_all_months():
    said = {what: RP.sentence_1(sizes(*what)) for what in [
        (0.0, 0.75), (0.0, 0.76), (0.25, 1.3), (0.26, 1.0), (0.75, 1.0), (0.76, 1.0), (1.4, 1.0)]}
    cannot = "This test cannot tell whether the three-month pattern comes from the quarterly reports."
    own = "the companies' own quarterly reports."
    assert list(said.values()) == [
        cannot, f"The three-month pattern comes from {own}", f"The three-month pattern comes from {own}",
        f"The three-month pattern comes partly from {own}", f"The three-month pattern comes partly from {own}",
        f"The three-month pattern does not come from {own}", f"The three-month pattern does not come from {own}"]


def ranges(due_over_har, ridge_over_both, both_over_har=0.02, ridge_over_har=0.04):
    """The table of ranges with these 90% ranges; every other row says the opposite and must not be used."""
    rows = [(RP.DUE, RP.HAR, 0.01, *due_over_har), (RP.BOTH, RP.HAR, both_over_har, -1, 1),
            (RP.RIDGE, RP.HAR, ridge_over_har, -1, 1), (RP.RIDGE, RP.DUE, 0.0, -1, 1),
            (RP.RIDGE, RP.BOTH, 0.0, *ridge_over_both)]
    table = pd.DataFrame(rows, columns=["ranking", "versus", "score_diff", "score_low", "score_high"])
    table = table.assign(score_low_95=-9.0, score_high_95=9.0)
    opposite = dict(score_diff=-7.0, score_low=-table["score_high"], score_high=-table["score_low"])
    others = [table.assign(period=p, days=d, **opposite)
              for p, d in [("2013 to 2023", RP.ALL_DAYS), ("2024 to 2026", RP.ALL_DAYS), (RP.ALL, RP.NO_REPORTS)]]
    return pd.concat([*others, table.assign(period=RP.ALL, days=RP.ALL_DAYS)], ignore_index=True)


def test_the_second_sentence_follows_the_90_percent_ranges_over_all_months():
    helps = (0.001, 0.02)
    does_not = "Telling the standard formula when a report is due does not help it."
    assert RP.sentence_2(ranges((-0.001, 0.02), (0.01, 0.02))) == does_not
    assert RP.sentence_2(ranges((0.0, 0.02), (-0.02, -0.01))) == does_not       # zero is not above zero
    told = "Told about the reports, the standard formula"
    assert RP.sentence_2(ranges(helps, (0.001, 0.02))) == f"{told} makes up 50% of ridge's lead."
    assert RP.sentence_2(ranges(helps, (0.001, 0.02), 0.0131, 0.0368)) == f"{told} makes up 36% of ridge's lead."
    assert RP.sentence_2(ranges(helps, (0.0, 0.02))) == f"{told} catches up with ridge."
    assert RP.sentence_2(ranges(helps, (-0.02, 0.0))) == f"{told} catches up with ridge."
    assert RP.sentence_2(ranges(helps, (-0.02, -0.001))) == f"{told} does better than ridge."


def test_the_script_holds_its_label_and_every_sentence_it_can_say():
    text = " ".join(RP.__doc__.split())
    assert text.startswith(f"{RP.LABEL}: ") and RP.LABEL == "Exploratory, on years already used"
    said = {RP.sentence_1(sizes(*what)) for what in [(0, 0), (0, 1), (0.5, 1), (1, 1)]}
    said |= {re.sub(r"\d+%", "X%", RP.sentence_2(ranges(*what))) for what in [
        ((-1, 1), (1, 1)), ((1, 1), (1, 1)), ((1, 1), (-1, 1)), ((1, 1), (-1, -1))]}
    assert len(said) == 8 and set(re.findall(r'"([A-Z][^"]{20,}[.])"', text)) == said


# The one run

@pytest.fixture
def ready(final_setup, monkeypatch):
    """The made-up history from 2019 to June 2024, with what danger.py saved for two periods and a calendar of made-up
    reports."""
    from mvm.engine import experiment as E
    from mvm.sources import data as D
    for path in D.PRICES_DIR.glob("*.csv"):
        table = pd.read_csv(path)
        table[table["date"] >= "2019-01-01"].to_csv(path, index=False)
    monkeypatch.setattr(RP, "LAST_PRICES", "2024-05-31")
    monkeypatch.setattr(DG, "RANKINGS", {name: DG.RANKINGS[name] for name in (DG.MAIN, DG.LAST_YEAR, DG.FORMULA)})
    for folder, window, end in [("exp_007_danger", ("2021-12-31", "2023-11-30"), "2023-12-29"),
                                ("danger_final", ("2023-12-29", "2024-05-31"), "2024-05-31")]:
        prices, volume, members = (table.loc[:end] for table in D.load_panel(final=True))
        found = DG.study(prices, volume, members, D.benchmark_prices(final=True).loc[:end], None, (), *window)
        (E.RESULTS / folder).mkdir(parents=True)
        found["scores"].to_csv(E.RESULTS / folder / "monthly_scores.csv", float_format="%.8g")
        found["pattern"].to_frame().to_csv(E.RESULTS / folder / "three_month_pattern.csv", float_format="%.8g")
    monkeypatch.setattr(RD, "FILE", final_setup / "report_dates.csv.gz")
    every_quarter([f"C{i:02d}" for i in range(25)], "2024-05-31").to_csv(RD.FILE, index=False)
    return final_setup / "results"


def test_the_run_is_saved_before_it_is_shown_and_then_refused(ready, monkeypatch, capsys):
    save_run, shown = RP.E.save_run, []
    kept = {path: path.read_bytes() for path in ready.rglob("*.csv")}

    def save_and_note_what_was_shown(*args, **kwargs):
        save_run(*args, **kwargs)
        shown.append(capsys.readouterr().out)

    monkeypatch.setattr(RP.E, "save_run", save_and_note_what_was_shown)
    RP.main([])
    assert len(shown) == 1 and "SENTENCE" not in shown[0] and "0." not in shown[0]      # nothing until it is saved
    folder = ready / "exp_014_report_days"
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "output.txt", "stats.csv", "comparison.csv",
                                                   "monthly_scores.csv", "three_month_pattern.csv", "pattern_size.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and saved.startswith("Exploratory, on years already used. Run once")
    assert "27 months with saved scores: 23 of exp_007_danger (decided 2021-12-31 to 2023-10-31) and 4 of " \
           "danger_final (decided 2023-12-29 to 2024-03-29)" in saved

    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["label"] == RP.LABEL and snapshot["data_end"] == "2024-05-31"
    assert snapshot["evaluation_period"] == "2022-01-04 to 2024-05-01"
    assert snapshot["months"] == {RP.ALL: 27, "2013 to 2023": 23, "2024 to 2026": 4}
    assert snapshot["sentence_1"] in saved and snapshot["sentence_2"] in saved
    assert snapshot["retrain_days"] == ["2021-12-31", "2022-12-30", "2023-12-29"]
    assert snapshot["ridge_penalty"] == M.RIDGE_PENALTY
    assert [len(weights) for weights in snapshot["ridge_weights"].values()] == [3, 3]       # one for each December
    assert snapshot["calendar_fingerprint"] == RP.fingerprint() and "cost_bps_per_side" not in snapshot
    assert max(snapshot["largest_difference_in_the_checks"]["scores"].values()) < 1e-7

    scores = pd.read_csv(folder / "monthly_scores.csv", index_col="decision")
    assert len(scores) == 27 and list(scores) == [RP.HAR, RP.RIDGE, RP.DUE, RP.BOTH, *(
        f"{name}, {way}" for way in (RP.NO_REPORTS, RP.NO_CONTROLS) for name in (RP.HAR, RP.RIDGE))]
    stats = pd.read_csv(folder / "stats.csv", index_col="ranking")
    assert np.allclose(stats["score"], scores[stats.index].mean()) and (stats["months"] == 27).all()
    assert np.allclose(stats["score_2024_to_2026"], scores[stats.index].iloc[23:].mean())
    pattern = pd.read_csv(folder / "three_month_pattern.csv", index_col=["days", "period"])
    assert pattern.shape == (9, 12)
    size = pd.read_csv(folder / "pattern_size.csv", index_col="period")
    assert size.loc[RP.ALL, RP.ALL_DAYS] == pytest.approx(RP.size(pattern.loc[(RP.ALL_DAYS, RP.ALL)].rename(int)))
    away = size["taken away without the report days"]
    assert np.allclose(away, 1 - size[RP.NO_REPORTS] / size[RP.ALL_DAYS])
    comparison = pd.read_csv(folder / "comparison.csv")
    assert len(comparison) == 21
    assert {"score_low", "score_high", "score_low_95", "score_high_95"} <= set(comparison.columns)

    runs = (ready / "runs.csv").read_text(encoding="utf-8")
    assert len(runs.splitlines()) == 2 and "exp_014_report_days,abc1234,False,made-up,\"exploratory, on years" in runs
    with pytest.raises(SystemExit, match="exp_014_report_days/ already exists"):
        RP.main([])
    assert (ready / "runs.csv").read_text(encoding="utf-8") == runs
    assert all(path.read_bytes() == before for path, before in kept.items())            # the old results are the same


@pytest.mark.parametrize("problem, says", [("uncommitted", "uncommitted changes"), ("asked", None)])
def test_uncommitted_changes_or_a_question_for_help_start_no_run(final_setup, monkeypatch, problem, says):
    if problem == "uncommitted":
        monkeypatch.setattr(RP.E, "_git", lambda *args: " M x.py" if args[0] == "status" else "abc1234")
    monkeypatch.setattr(RP, "run_and_save", lambda folder: pytest.fail("the run was started"))
    with pytest.raises(SystemExit, match=says):
        RP.main([] if says else ["--help"])


def test_nothing_is_saved_when_a_check_fails(ready):
    path = ready / "danger_final" / "three_month_pattern.csv"
    pattern = pd.read_csv(path, index_col="months_before")
    (pattern + 0.001).to_csv(path)
    with pytest.raises(SystemExit, match="STOP: the pattern on all days is not the one that danger_final saved"):
        RP.main([])
    assert not (ready / "exp_014_report_days").exists() and not (ready / "runs.csv").exists()
