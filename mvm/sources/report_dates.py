"""Report days: when did each S&P 500 company announce its quarterly results?

Every quarter a company files a report with the SEC (a 10-Q, or a 10-K for the whole year). Most announce their results
earlier, in a press release that they file as an 8-K with item 2.02 ("results of operations"). The price reacts to
the announcement, so that day counts.

From reports to announcement days, for every registrant in reference/sec_registrants.csv, with its filings from
1 June 2006 to 30 November 2026 and only those between its dates in that table:
    reports       each 10-Q, 10-K, 10-QT and 10-KT gives one announcement (no amendments)
    which 8-K     the last one with item 2.02 (not an 8-K/A) that was filed on the same day as the report or up to 45
                  days before it. Two reports can share one 8-K; it counts once
    the day       the day of the event that the 8-K names, if that is 0 to 6 days before its filing day, otherwise its
                  filing day. Without such an 8-K, the day the report itself was filed
    known from    the day that form was filed, like the figures in financials.py
A company has one announcement a day: a few late filers sent several reports at once, and those count once too.

One input for the models, known at each decision's close:
    report_due    1 if a known announcement plus 364 days (the same weekday a year later) falls between the first and
                  the last day of next month's result, otherwise 0. Missing if fewer than three known announcements
                  are from the last 365 days

Only dates are read here, never a price. So the calendar goes up to November 2026, like the dates in coverage.py.

Run: python -m mvm.sources.report_dates   download the SEC's lists of filings (1,846 small files, 55 MB, about 15
                                          minutes; it resumes), write data/report_dates.csv.gz, and count the
                                          announcements and how often report_due is known and right. It needs the
                                          e-mail address in .env that sec.py asks for, and the prices' dates
"""
from __future__ import annotations

import json

import pandas as pd

from mvm import config as C
from mvm.engine import walkforward as WF
from mvm.sources import data as D
from mvm.sources import sec
from mvm.sources import universe as U

FILE = C.DATA_DIR / "report_dates.csv.gz"
LISTS = "https://data.sec.gov/submissions/{}"       # a registrant's newest filings, and the names of its older pages
PAGES_TO = "2006-12-01"                             # an older page that ends before this day is not needed
FILED = ("2006-06-01", "2026-11-30")                # the first and last filing day used

REPORTS = {"10-Q", "10-K", "10-QT", "10-KT"}
RELEASE, RESULTS = "8-K", "2.02"
DAYS_BEFORE = 45                                    # how long before the report its 8-K may be filed
EVENT_DAYS = 6                                      # how long before its filing day an 8-K's event may be

SAME_DAY_NEXT_YEAR = pd.Timedelta(days=364)         # 52 weeks
LAST_YEAR = pd.Timedelta(days=365)
ENOUGH = 3                                          # known announcements in the last 365 days
MONTHS = {"2013 to 2023": ("2012-12-31", "2023-10-31"), "2024 to 2026": ("2023-12-29", "2026-09-30")}
#        the first and the last decision that danger.py scored in each of its two periods


# From the SEC's lists of filings to the calendar

def pages(cik: int) -> list[str]:
    """The addresses of a registrant's list of filings: the newest page, then the older ones that are needed."""
    newest = LISTS.format(f"CIK{cik:010d}.json")
    older = json.loads(sec.fetch(newest) or b"{}").get("filings", {}).get("files", [])
    return [newest, *(LISTS.format(page["name"]) for page in older if page["filingTo"] >= PAGES_TO)]


def filings(cik: int, start: str, end: str) -> list[tuple]:
    """A registrant's reports and its 8-Ks with results, filed from start to the day before end and within FILED:
    (filing day, time of arrival, form, the event's day or "", the filing's number)."""
    rows = []
    for url in pages(cik):
        page = json.loads(sec.fetch(url) or b"{}")
        page = page.get("filings", {}).get("recent", page)
        columns = ("filingDate", "acceptanceDateTime", "form", "reportDate", "accessionNumber", "items")
        for *row, items in zip(*(page.get(name, []) for name in columns)):
            filed, form = row[0], row[2]
            if form in REPORTS or (form == RELEASE and RESULTS in items.split(",")):
                if start <= filed < end and FILED[0] <= filed <= FILED[1]:
                    rows.append(tuple(row))
    return rows


def announcements(rows: list[tuple]) -> pd.DataFrame:
    """One company's announcements, from its filings: the day, the day it was known from, and the form behind it."""
    days = lambda earlier, later: (pd.Timestamp(later) - pd.Timestamp(earlier)).days
    releases = sorted(row for row in rows if row[2] == RELEASE)
    found = {}                                      # by the number of the form, so a shared 8-K counts once
    for filed, _, form, _, number in sorted(row for row in rows if row[2] in REPORTS):
        day = filed
        near = [row for row in releases if 0 <= days(row[0], filed) <= DAYS_BEFORE]
        if near:
            filed, _, form, event, number = near[-1]
            day = event if event and 0 <= days(event, filed) <= EVENT_DAYS else filed
        found[number] = (day, filed, form, number)
    table = pd.DataFrame(found.values(), columns=["day", "known", "form", "number"])
    return table.sort_values(["day", "known"], kind="stable").drop_duplicates("day")


def build() -> tuple[pd.DataFrame, int]:
    """The calendar of every company in reference/sec_registrants.csv, over all its registrants, and from how many
    reports it comes."""
    out, reports = [], 0
    for cid, registrants in sec.load_table().groupby("company_id"):
        rows = list({row for r in registrants.itertuples()
                     for row in filings(r.cik, r.start.date().isoformat(), r.end.date().isoformat())})
        reports += sum(row[2] in REPORTS for row in rows)
        out.append(announcements(rows).assign(company_id=cid))
    return pd.concat(out, ignore_index=True)[["company_id", "day", "known", "form", "number"]], reports


def load() -> pd.DataFrame:
    """The saved calendar: one row for each announcement."""
    return pd.read_csv(FILE, parse_dates=["day", "known"], keep_default_na=False)


# What is known at a decision's close

def result_days(decisions, index: pd.DatetimeIndex, delay: int = C.DELAY) -> pd.DataFrame:
    """The first and the last day of each decision's result, the days of danger.next_swings: from the second day after
    it to the day after the next decision. The exchange publishes its open days in advance."""
    last = WF.known_on(decisions, index, delay)
    first = [index[index.get_loc(d) + delay] for d in last.index]
    return pd.DataFrame({"first": first, "last": last})


def report_due(table: pd.DataFrame, days: pd.DataFrame, columns) -> pd.DataFrame:
    """The input report_due, decisions x companies. days is the output of result_days."""
    out = {}
    for d, first, last in days.itertuples():
        known = table[table["known"] <= d]
        recent = known.loc[known["day"] > d - LAST_YEAR, "company_id"].value_counts()
        again = known["day"] + SAME_DAY_NEXT_YEAR
        due = known.loc[(first <= again) & (again <= last), "company_id"]
        out[d] = pd.Series(pd.Index(columns).isin(due), index=columns, dtype=float).where(
            recent.reindex(columns, fill_value=0) >= ENOUGH)
    return pd.DataFrame(out).T


# The counts

def by_year(table: pd.DataFrame, first: int = 2012, last: int = 2025) -> pd.Series:
    """How many announcements each company has in each year from first to last, if it has any."""
    year = pd.to_datetime(table["day"]).dt.year.rename("year")
    return table[year.between(first, last)].groupby(["company_id", year]).size()


def how_often_right(table: pd.DataFrame) -> pd.DataFrame:
    """For each decision, from index membership and dates alone: how many stocks are in the index, for how many of them
    report_due is known, and for how many of those it is right (an announcement did or did not fall on those days, as
    it said)."""
    index = pd.DatetimeIndex(pd.read_csv(D.PRICES_DIR / "SPY.csv", usecols=["date"], parse_dates=["date"])["date"])
    index = index[index <= FILED[1]]
    days = result_days(WF.decision_days(index), index).loc[WF.FIRST_TEST:]
    members = U.membership(days.index)
    due = report_due(table, days, members.columns)
    fell = pd.DataFrame({d: members.columns.isin(table.loc[table["day"].between(first, last), "company_id"])
                         for d, first, last in days.itertuples()}, index=members.columns).T
    return pd.DataFrame({"members": members.sum(axis=1), "known": (due.notna() & members).sum(axis=1),
                         "right": ((due == fell) & due.notna() & members).sum(axis=1)})


def main() -> None:
    numbers = sec.load_table()["cik"].unique()
    print(f"{len(numbers)} registrants")
    for k, cik in enumerate(numbers, 1):
        for url in pages(cik):
            sec.fetch(url)
        if k % 100 == 0 or k == len(numbers):
            print(f"  {k} of {len(numbers)}", flush=True)
    table, reports = build()
    table.to_csv(FILE, index=False, lineterminator="\n")
    print(f"\n{FILE.relative_to(C.ROOT)}: {len(table):,} announcements from {reports:,} reports, for "
          f"{table['company_id'].nunique()} company_ids")
    print(f"Exactly four in {(by_year(table) == 4).mean():.1%} of the company-years from 2012 to 2025")
    counts = how_often_right(load())
    for period, (first, last) in MONTHS.items():
        members, known, right = counts.loc[first:last].sum()
        print(f"report_due, {period}: known in {known / members:.1%} of the {members:,} stock-months, and right in "
              f"{right / known:.1%} of those")


if __name__ == "__main__":
    main()
