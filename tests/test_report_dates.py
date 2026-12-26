"""Tests for the report days: the calendar from the SEC's lists of filings, and what it says about next month. Every
filing, company and price date here is made up, and nothing is downloaded."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from mvm.engine import walkforward as WF
from mvm.experiments import danger as DG
from mvm.sources import report_dates as RD
from mvm.sources import sec
from mvm.sources import universe as U

DAYS = pd.bdate_range("2013-01-01", "2015-12-31")
day = pd.Timestamp


def page(*filings):
    """A page of the SEC's list, newest first. A filing is (form, filing day, the event's day, items, hour, number);
    the last four can be left out."""
    rows = [(*f, *("", "", "16", "")[len(f) - 2:]) for f in filings]
    form, filed, event, items, hour, number = zip(*rows) if rows else [()] * 6
    return {"accessionNumber": [n or f"n{k}" for k, n in enumerate(number)], "filingDate": filed, "reportDate": event,
            "acceptanceDateTime": [f"{d}T{h}:00:00.000Z" for d, h in zip(filed, hour)], "form": form, "items": items}


@pytest.fixture
def on_file(tmp_path, monkeypatch):
    """Puts a registrant's made-up list where sec.fetch() looks first: on_file(number, page, {name: (end, page)})."""
    monkeypatch.setattr(sec, "FOLDER", tmp_path / "sec")
    monkeypatch.setattr(sec, "contact", lambda: pytest.fail("a page was asked that is not on file"))
    (tmp_path / "sec").mkdir()

    def put(url, reply):
        sec.kept(url).write_bytes(gzip.compress(json.dumps(reply).encode()))

    def write(cik, newest, older=None):
        older = older or {}
        files = [{"name": name, "filingTo": end} for name, (end, _) in older.items()]
        put(RD.LISTS.format(f"CIK{cik:010d}.json"), {"cik": cik, "filings": {"recent": newest, "files": files}})
        for name, (_, table) in older.items():
            if table is not None:
                put(RD.LISTS.format(name), table)
    return write


def found(*filings, start="1990-01-01", end="2200-01-01"):
    """The announcements of a company with these filings: [(day, known from, form)]."""
    rows = [(f["filingDate"][k], f["acceptanceDateTime"][k], f["form"][k], f["reportDate"][k], f["accessionNumber"][k])
            for f in [page(*filings)] for k in range(len(filings))]
    return [tuple(row) for row in RD.announcements(rows)[["day", "known", "form"]].to_numpy()]


def release(filed, event=None, hour="16"):
    return "8-K", filed, filed if event is None else event, "2.02,9.01", hour


# From the lists of filings to the calendar

@pytest.mark.parametrize("releases, announced, known", [
    ([("2014-04-22",)], "2014-04-22", "2014-04-22"),
    ([("2014-04-22", "2014-04-16")], "2014-04-16", "2014-04-22"),           # the event, six days before its filing
    ([("2014-04-22", "2014-04-15")], "2014-04-22", "2014-04-22"),           # seven days: the filing day counts
    ([("2014-04-22", "2014-04-23")], "2014-04-22", "2014-04-22"),           # an event after its own filing
    ([("2014-04-22", "")], "2014-04-22", "2014-04-22"),
    ([("2014-05-01", "2014-04-30")], "2014-04-30", "2014-05-01"),           # filed together with the report
    ([("2014-03-17",)], "2014-03-17", "2014-03-17"),                        # 45 days before the report
    ([("2014-03-16",)], "2014-05-01", "2014-05-01"),                        # 46 days: the report itself counts
    ([("2014-05-02",)], "2014-05-01", "2014-05-01"),                        # after the report
    ([("2014-04-10",), ("2014-04-22", "2014-04-21")], "2014-04-21", "2014-04-22"),          # the last one
    ([("2014-04-22", "2014-04-21", "07"), ("2014-04-22", "2014-04-22", "21")], "2014-04-22", "2014-04-22"),
    ([], "2014-05-01", "2014-05-01")])
def test_a_report_is_announced_by_the_last_release_of_the_45_days_before_it(releases, announced, known):
    form = "8-K" if known != "2014-05-01" or announced != known else "10-Q"
    for order in (1, -1):                                                   # whichever way the list is sorted
        filings = [("10-Q", "2014-05-01"), *(release(*r) for r in releases)][::order]
        assert found(*filings) == [(announced, known, form)]


def test_two_reports_with_the_same_release_or_on_the_same_day_count_once():
    shared = found(("10-Q", "2014-08-05"), ("10-Q", "2014-08-20"), release("2014-08-01"))
    assert shared == [("2014-08-01", "2014-08-01", "8-K")]
    late = found(("10-K", "2014-08-05"), ("10-Q", "2014-08-05"), ("10-Q", "2014-11-05"))
    assert late == [("2014-08-05", "2014-08-05", "10-K"), ("2014-11-05", "2014-11-05", "10-Q")]     # one a day
    known = found(("10-Q", "2014-08-05"), ("10-Q", "2014-09-20"), release("2014-08-08", "2014-08-05"))
    assert known == [("2014-08-05", "2014-08-05", "10-Q")]                  # known from the first form that says it


def test_only_reports_and_releases_with_results_are_read_from_every_page_that_is_needed(on_file):
    on_file(7, page(("10-Q", "2014-05-01"), ("10-Q/A", "2014-05-09"), ("8-K/A", "2014-04-24", "2014-04-24", "2.02"),
                    ("8-K", "2014-04-23", "2014-04-23", "5.02,9.01"), ("8-K", "2014-04-22", "2014-04-22", "7.01,2.02"),
                    ("4", "2014-04-21")),
            {"new.json": ("2006-12-01", page(("10-KT", "2006-11-20"), ("10-QT", "2006-08-01"), ("10-K", "2006-05-31"),
                                             ("10-K405", "2006-07-01"))),
             "old.json": ("2006-11-30", None)})                             # it would fail the test if it were asked
    rows = RD.filings(7, "1990-01-01", "2200-01-01")
    assert [(form, filed) for filed, _, form, _, _ in rows] == [
        ("10-Q", "2014-05-01"), ("8-K", "2014-04-22"), ("10-KT", "2006-11-20"), ("10-QT", "2006-08-01")]


def test_filings_count_between_the_registrants_dates_and_until_november_2026(on_file):
    on_file(7, page(("10-Q", "2026-12-01"), ("10-Q", "2026-11-30"), ("10-Q", "2015-10-02"), ("10-Q", "2015-10-01"),
                    ("10-Q", "2006-06-01")))
    filed = lambda *dates: [row[0] for row in RD.filings(7, *dates)]
    assert filed("1990-01-01", "2200-01-01") == ["2026-11-30", "2015-10-02", "2015-10-01", "2006-06-01"]
    assert filed("2015-10-02", "2200-01-01") == ["2026-11-30", "2015-10-02"]
    assert filed("1990-01-01", "2015-10-02") == ["2015-10-01", "2006-06-01"]


@pytest.fixture
def registrants(monkeypatch):
    """Puts made-up rows (company, registrant's number, start, end) in place of reference/sec_registrants.csv."""
    def write(*rows):
        table = pd.DataFrame(rows, columns=["company_id", "cik", "start", "end"])
        table = table.assign(start=pd.to_datetime(table["start"]).fillna(day("1990-01-01")),
                             end=pd.to_datetime(table["end"]).fillna(sec.LAST_DAY))
        monkeypatch.setattr(sec, "load_table", lambda: table)
    return write


def test_the_calendar_covers_every_company_over_all_its_registrants(on_file, registrants, tmp_path, monkeypatch):
    """GOOG and GOOGL share two registrants, one after the other; AAA has one of its own."""
    on_file(1, page(("10-Q", "2015-11-05"), ("10-Q", "2015-08-05"), release("2015-10-01")))
    on_file(2, page(("10-Q", "2015-11-05"), ("10-Q", "2015-05-05")))
    on_file(3, page(("10-K", "2015-02-10"), release("2015-02-03", "2015-02-02")))
    registrants(("AAA", 3, "", ""), *((cid, *row) for cid in ("GOOG", "GOOGL")
                                      for row in [(1, "", "2015-10-02"), (2, "2015-10-02", "")]))
    table, reports = RD.build()
    # 1 October's release is the first registrant's, and it belongs to the report that the second one files
    google = [("2015-08-05", "2015-08-05", "10-Q"), ("2015-10-01", "2015-10-01", "8-K")]
    assert [tuple(r) for r in table[["company_id", "day", "known", "form"]].to_numpy()] == [
        ("AAA", "2015-02-02", "2015-02-03", "8-K"), *(("GOOG", *row) for row in google),
        *(("GOOGL", *row) for row in google)]
    assert reports == 5
    monkeypatch.setattr(RD, "FILE", tmp_path / "report_dates.csv.gz")
    table.to_csv(RD.FILE, index=False)
    assert RD.load()["day"].tolist() == [day(d) for d in table["day"]] and RD.load()["known"].notna().all()


# What is known at a decision's close

def calendar(**days):
    """A calendar from {company: [announcement day, or (day, known from)]}."""
    rows = [(cid, *(d if isinstance(d, tuple) else (d, d))) for cid, own in days.items() for d in own]
    return pd.DataFrame(rows, columns=["company_id", "day", "known"]).astype({"day": "datetime64[ns]",
                                                                              "known": "datetime64[ns]"})


QUARTERS = ["2014-01-28", "2014-04-29", "2014-07-29", "2014-10-28"]         # 91 days apart, always a Tuesday


def due_on(table, decision, columns=("A",)):
    decisions = WF.decision_days(DAYS, "2013-01-31")
    return RD.report_due(table, RD.result_days(decisions, DAYS), pd.Index(columns)).loc[decision]


def test_the_days_of_the_result_are_those_of_next_months_swing():
    decisions = WF.decision_days(DAYS, "2013-01-31")
    days = RD.result_days(decisions, DAYS)
    assert days.index.equals(decisions[:-2])                                # the last result ends after the last price
    assert days.loc["2014-12-31"].tolist() == [day("2015-01-02"), day("2015-02-02")]
    for jump in DAYS[400:460]:                                              # one jump, tried on 60 days in a row
        moves = pd.DataFrame({"A": (DAYS == jump).astype(float)}, index=DAYS)
        swings = DG.next_swings(moves, decisions)["A"]
        assert ((swings.reindex(days.index) > 0) == ((days["first"] <= jump) & (jump <= days["last"]))).all()


def test_a_report_is_due_if_last_years_announcement_plus_364_days_falls_on_those_days():
    january = due_on(calendar(A=QUARTERS), "2014-12-31")                    # 28 January 2014 plus 364: 27 January 2015
    assert january["A"] == 1
    march = due_on(calendar(A=QUARTERS), "2015-02-27")                      # 3 March to 1 April 2015: nothing
    assert march["A"] == 0
    # The result of 31 December 2014 runs from 2 January to 2 February 2015, both included
    for announced, due in {"2014-01-02": 0, "2014-01-03": 1, "2014-02-03": 1, "2014-02-04": 0}.items():
        assert due_on(calendar(A=[announced, *QUARTERS[1:]]), "2014-12-31")["A"] == due, announced


def test_it_is_missing_with_fewer_than_three_known_announcements_in_365_days():
    assert due_on(calendar(A=QUARTERS[1:]), "2014-12-31")["A"] == 0
    assert np.isnan(due_on(calendar(A=QUARTERS[2:]), "2014-12-31")["A"])
    old = ["2013-12-31", *QUARTERS[2:]]                                     # exactly 365 days before the decision
    assert np.isnan(due_on(calendar(A=old), "2014-12-31")["A"])
    assert due_on(calendar(A=["2014-01-01", *old[1:]]), "2014-12-31")["A"] == 0
    nobody = due_on(calendar(A=QUARTERS), "2014-12-31", ["A", "NO CALENDAR"])
    assert nobody["A"] == 1 and np.isnan(nobody["NO CALENDAR"])


def test_an_announcement_counts_from_the_day_its_form_was_filed():
    on_the_day = calendar(A=[QUARTERS[1], QUARTERS[2], ("2014-12-30", "2014-12-31")])
    after_it = calendar(A=[QUARTERS[1], QUARTERS[2], ("2014-12-30", "2015-01-02")])
    assert due_on(on_the_day, "2014-12-31")["A"] == 0                       # the trade comes at the next day's close
    assert np.isnan(due_on(after_it, "2014-12-31")["A"])


def test_an_announcement_filed_later_changes_no_earlier_report_due():
    table = calendar(A=["2013-01-29", "2013-04-30", "2013-07-30", "2013-10-29", *QUARTERS], B=QUARTERS)
    late = pd.concat([table, calendar(A=[("2014-06-26", "2014-07-02")], B=[("2014-07-01", "2014-07-02")])])
    days = RD.result_days(WF.decision_days(DAYS, "2013-01-31"), DAYS)
    before, after = (RD.report_due(t, days, pd.Index(["A", "B"])) for t in (table, late))
    early = days.index < "2014-07-02"
    pd.testing.assert_frame_equal(before[early], after[early])
    assert early.sum() == 18 and not before[~early].equals(after[~early])


# The counts

@pytest.fixture
def index_members(tmp_path, monkeypatch):
    """Made-up index members, and SPY's price file with no usable price in it: only its dates may be read."""
    monkeypatch.setattr(RD.D, "PRICES_DIR", tmp_path)
    days = pd.bdate_range("2011-01-03", "2024-06-28")
    pd.DataFrame({"date": days, "adj_close": "never read"}).to_csv(tmp_path / "SPY.csv", index=False)
    symbols = [("A", "2005-01-03", ""), ("B", "2005-01-03", "2013-06-03"), ("NEW", "2013-06-03", ""),
               ("BANK", "2005-01-03", "")]
    pd.DataFrame([{**dict.fromkeys(U.COLUMNS, ""), "company_id": c, "start_date": s, "end_date": e}
                  for c, s, e in symbols]).to_csv(tmp_path / "symbols.csv", index=False)
    monkeypatch.setattr(U, "SYMBOLS_FILE", tmp_path / "symbols.csv")


def test_how_often_it_is_right_follows_index_membership_alone(index_members):
    every = [str(d.date()) for d in pd.date_range("2011-01-25", "2024-06-28", freq="91D")]
    moved = [d if d != "2013-10-22" else "2013-11-19" for d in every]       # one report four weeks later than usual
    counts = RD.how_often_right(calendar(A=every, B=every, NEW=moved))
    assert counts.index[[0, -1]].tolist() == [day("2012-12-31"), day("2024-04-30")]
    assert (counts["members"] == 3).all() and (counts["known"] == 2).all()  # the bank has no calendar
    wrong = counts["known"] - counts["right"]
    assert wrong[wrong > 0].to_dict() == {
        day("2013-09-30"): 1, day("2013-10-31"): 1,                         # it said October, and it was November
        day("2014-09-30"): 1, day("2014-10-31"): 1}                         # and a year later the other way round


def test_years_without_any_announcement_are_not_counted():
    table = calendar(A=["2011-10-25", *QUARTERS, "2016-01-26"], B=["2014-01-02", "2014-12-31", "2026-02-03"])
    assert RD.by_year(table).to_dict() == {("A", 2014): 4, ("A", 2016): 1, ("B", 2014): 2}


def test_running_the_script_saves_the_calendar_and_counts(on_file, registrants, index_members, tmp_path, monkeypatch,
                                                          capsys):
    every = [str(d.date()) for d in pd.date_range("2011-01-25", "2024-06-28", freq="91D")]
    on_file(4, page(*(("10-Q", d) for d in reversed(every))))
    registrants(("A", 4, "", ""))
    monkeypatch.setattr(RD, "FILE", tmp_path / "report_dates.csv.gz")
    monkeypatch.setattr(RD.C, "ROOT", tmp_path)
    RD.main()
    printed = capsys.readouterr().out
    assert "report_dates.csv.gz: 54 announcements from 54 reports, for 1 company_ids" in printed
    assert "Exactly four in 92.3% of the company-years from 2012 to 2025" in printed        # not in 2024, the 13th year
    assert ("report_due, 2013 to 2023: known in 33.3% of the 393 stock-months, and right in 100.0% of those\n"
            "report_due, 2024 to 2026: known in 33.3% of the 15 stock-months, and right in 100.0% of those") in printed
    assert RD.load()["day"].tolist() == [day(d) for d in every] and list(RD.load()) == list(RD.build()[0])
