"""Tests for S&P 500 membership by company, on the pinned membership files in reference/."""
import pandas as pd
import pytest

from mvm.sources import universe as U


@pytest.fixture(scope="module")
def symbols():
    return U.load_symbols()


def periods(symbols, cid):
    rows = symbols[symbols["company_id"] == cid].sort_values("start")
    return [(r.index_ticker, r.start_date, r.end_date) for r in rows.itertuples()]


def test_symbols_file_matches_the_builder():
    iv, ch = U.read_reference(U.INTERVALS_FILE), U.read_reference(U.CHANGES_FILE)
    built = U.build_symbols(iv, ch)
    saved = U.read_reference(U.SYMBOLS_FILE)
    cols = ["company_id", "name", "index_ticker", "start_date", "end_date"]
    pd.testing.assert_frame_equal(built[cols].reset_index(drop=True), saved[cols].reset_index(drop=True))


def test_facebook_and_meta_are_one_company(symbols):
    assert periods(symbols, "META") == [("FB", "2013-12-23", "2022-06-09"), ("META", "2022-06-09", "")]
    assert "META" in U.members_on("2020-06-30", symbols)
    assert "META" in U.members_on("2023-06-30", symbols)
    assert "FB" not in set(symbols["company_id"])


def test_sprint_keeps_its_own_id_and_sentinelone_is_not_a_member(symbols):
    assert periods(symbols, "S-201307") == [("S", "2005-08-15", "2013-07-09")]
    assert "S-201307" in U.members_on("2013-07-08", symbols)
    assert "S-201307" not in U.members_on("2013-07-09", symbols)
    assert "S" not in set(symbols["company_id"])  # SentinelOne, today's S, was never in the index
    assert U.exit_reasons(symbols)["S-201307"] == "acquired"


def test_a_company_that_left_and_came_back_keeps_one_id(symbols):
    assert periods(symbols, "AMD") == [("AMD", "1996-01-02", "2013-09-23"), ("AMD", "2017-03-20", "")]
    assert "AMD" in U.members_on("2012-06-29", symbols)
    assert "AMD" not in U.members_on("2015-06-30", symbols)
    assert "AMD" in U.members_on("2018-06-29", symbols)


@pytest.mark.parametrize("current, former", [("WM", "WM-200809"), ("SNDK", "SNDK-201605"), ("GM", "GM-200906"),
                                              ("DD", "DD-201709"), ("CB", "CB-201601"), ("JCI", "JCI-201609")])
def test_a_reused_ticker_belongs_to_two_companies(symbols, current, former):
    ticker = current
    assert ticker in set(symbols.loc[symbols["company_id"] == former, "index_ticker"])
    assert ticker in set(symbols.loc[symbols["company_id"] == current, "index_ticker"])
    assert not set(periods(symbols, current)) & set(periods(symbols, former))


def test_a_ticker_that_changed_company_mid_period_is_split(symbols):
    # ACE bought Chubb and took its name and ticker; Ingersoll-Rand became Trane in 2020
    assert periods(symbols, "CB")[-1] == ("CB", "2016-01-15", "")
    assert periods(symbols, "CB")[0][0] == "ACE"
    assert periods(symbols, "TT")[-2] == ("IR", "2010-11-17", "2020-03-03")
    assert periods(symbols, "IR") == [("IR", "2020-03-03", "")]


def test_a_merger_recorded_as_a_rename_stays_two_companies(symbols):
    assert periods(symbols, "AMCR") == [("AMCR", "2019-06-11", "")]
    assert U.exit_reasons(symbols)["BMS-201906"] == "acquired"


def test_about_500_members_on_each_day(symbols):
    days = pd.to_datetime(["2008-01-02", "2013-01-02", "2018-06-29", "2023-12-29"])
    counts = U.membership(days, symbols).sum(axis=1)
    assert counts.tolist() == [500, 500, 505, 503]


def test_every_company_has_a_reason_for_leaving(symbols):
    reasons = U.exit_reasons(symbols)
    assert "unknown" not in reasons.values()
    assert reasons["META"] == ""
    assert reasons["SIVB-202303"] == "bankruptcy"


def test_build_symbols_on_tiny_files():
    iv = pd.DataFrame({
        "ticker": ["OLD", "NEW", "X", "X", "Y"],
        "company": ["Old name", "New name", "First X", "Second X", "Y Corp"],
        "start_date": ["2005-01-03", "2012-05-01", "2006-01-03", "2015-01-02", "2009-01-02"],
        "end_date": ["2012-05-01", "", "2010-03-01", "", ""],
    })
    ch = pd.DataFrame({
        "date": ["2012-05-01", "2012-05-01"], "action": ["remove", "add"], "ticker": ["OLD", "NEW"],
        "company": ["Old name", "New name"], "reason": ["rename", "rename"], "related": ["NEW", "OLD"],
        "note": ["", ""], "source": ["", ""],
    })
    out = U.build_symbols(iv, ch)
    ids = out.groupby("company_id")["index_ticker"].apply(list).to_dict()
    assert ids == {"NEW": ["OLD", "NEW"], "X": ["X"], "X-201003": ["X"], "Y": ["Y"]}
