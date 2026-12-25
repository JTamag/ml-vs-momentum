"""Tests for the SEC downloads and the table of registrants. No network: every reply is made up."""
import gzip
import json

import pandas as pd
import pytest
import requests

from mvm.sources import sec
from mvm.sources import universe as U


class Reply:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(sec, "FOLDER", tmp_path / "sec")
    monkeypatch.setattr(sec.C, "ROOT", tmp_path)                    # no real .env
    monkeypatch.setattr(sec.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("SEC_CONTACT", "Test Person test@example.com")
    sec.about.cache_clear()
    yield tmp_path / "sec"
    sec.about.cache_clear()


def answer(monkeypatch, *replies):
    """requests.get gives these replies in turn; returns the calls it got."""
    calls, left = [], list(replies)

    def get(url, **options):
        calls.append((url, options))
        reply = left.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(requests, "get", get)
    return calls


URL = sec.FIGURES.format(7)


def test_a_reply_is_fetched_once_and_then_read_from_the_folder(folder, monkeypatch):
    calls = answer(monkeypatch, Reply(200, b'{"entityName": "A"}'))
    assert sec.figures(7) == {"entityName": "A"} == sec.figures(7)
    assert len(calls) == 1
    assert calls[0][1]["headers"]["User-Agent"] == "Test Person test@example.com"
    assert calls[0][1]["allow_redirects"] is False
    assert not list(folder.glob("*.part"))


def test_a_page_the_sec_does_not_have_is_remembered_as_none(folder, monkeypatch):
    calls = answer(monkeypatch, Reply(404))
    assert sec.fetch(URL) is None and sec.fetch(URL) is None
    assert len(calls) == 1


def test_a_busy_server_or_lost_connection_is_tried_again(folder, monkeypatch):
    calls = answer(monkeypatch, Reply(503), requests.ConnectionError("secret header"), Reply(200, b"ok"))
    assert sec.fetch(URL) == b"ok" and len(calls) == 3


@pytest.mark.parametrize("status", [301, 403, 429])
def test_any_other_answer_stops_at_once_and_saves_nothing(folder, monkeypatch, status):
    calls = answer(monkeypatch, Reply(status), Reply(200, b"no"))
    with pytest.raises(SystemExit, match=str(status)):
        sec.fetch(URL)
    assert len(calls) == 1 and not sec.kept(URL).exists()


def test_only_the_secs_own_addresses_are_allowed(folder, monkeypatch):
    calls = answer(monkeypatch)
    for url in ("https://example.com/a", "http://www.sec.gov/a", "https://www.sec.gov.example.com/a"):
        with pytest.raises(SystemExit, match="own addresses"):
            sec.fetch(url)
    assert not calls


@pytest.mark.parametrize("who", ["", "Jo\u00e3o a@example.com", "No Address"])
def test_without_a_usable_contact_nothing_is_downloaded_or_shown(folder, monkeypatch, who):
    calls = answer(monkeypatch)
    monkeypatch.setenv("SEC_CONTACT", who)
    with pytest.raises(SystemExit) as stop:
        sec.fetch(URL)
    assert not calls and (not who or who not in str(stop.value))


def test_names_are_compared_without_their_endings():
    assert sec.plain("Sherwin-Williams Co. /DE/") == sec.plain("The SHERWIN WILLIAMS Company") == "sherwinwilliams"
    assert sec.plain("X Group Holdings Inc", sec.GROUP) == "x" != sec.plain("X Group Holdings Inc")


def symbols(*rows):
    table = pd.DataFrame(rows, columns=["company_id", "name", "index_ticker", "start", "end"])
    return table.assign(start=pd.to_datetime(table["start"]), end=pd.to_datetime(table["end"]))


def test_match_by_ticker_name_hand_and_bank():
    ours = symbols(("NEW", "New Name", "NE.W", "2005-01-03", None), ("OLD-201505", "Old Firm Inc", "OLD",
                                                                     "2005-01-03", "2015-05-01"),
                   ("AVGO", "Broadcom", "AVGO", "2014-05-08", None), ("SYY", "Sysco", "SYY", "2005-01-03", None),
                   ("FRC-202305", "First Republic Bank", "FRC", "2019-01-02", "2023-05-01"),
                   ("GONE-201001", "Gone Corp", "GONE", "2005-01-03", "2010-01-04"))
    names = [("OLD FIRM CORP", 21), ("Old Firm Group", 22), ("OLD FIRM LTD", 23)]
    table = sec.match(ours, {"NE-W": {11}}, names, reported=lambda cik, start, end: cik != 23)
    got = [tuple(r) for r in table[["company_id", "cik", "from_date", "to_date", "how"]].to_numpy()]
    assert got == [("AVGO", 1441634, "", "2016-02-02", "by hand"), ("AVGO", 1649338, "2016-02-02", "2018-04-04",
                                                                    "by hand"),
                   ("AVGO", 1730168, "2018-04-04", "", "by hand"),
                   ("FRC-202305", "", "", "", "reports to a bank regulator"), ("NEW", 11, "", "", "ticker"),
                   ("OLD-201505", 21, "", "", "name"), ("SYY", 96021, "", "", "by hand")]


def test_match_stops_when_nobody_or_several_fit():
    ours = symbols(("OLD-201505", "Old Firm", "OLD", "2005-01-03", "2015-05-01"), ("NEW", "New", "NEW", "2005-01-03",
                                                                                   None))
    with pytest.raises(SystemExit) as stop:
        sec.match(ours, {}, [("Old Firm", 21), ("Old Firm Inc", 22)], reported=lambda *a: True)
    assert "OLD-201505 (Old Firm): [21, 22]" in str(stop.value) and "NEW (New): nobody" in str(stop.value)


def test_only_a_yearly_report_in_time_counts(folder):
    folder.mkdir()
    row = lambda filed, form: {"filed": filed, "form": form, "end": "2013-12-31", "val": 1}
    reply = {"entityName": "A\u00a0B", "facts": {"us-gaap": {"Assets": {"units": {"USD": [
        row("2014-02-20", "10-K"), row("2016-05-02", "10-Q")]}}}}}
    sec.kept(URL).write_bytes(gzip.compress(json.dumps(reply).encode()))
    day = pd.Timestamp
    assert sec.about(7)[0] == "A B"
    assert sec.reported_for(7, day("2015-05-01"), day("2018-01-01"))            # within 15 months
    assert not sec.reported_for(7, day("2015-06-01"), day("2018-01-01"))        # too old
    assert not sec.reported_for(7, day("2010-01-01"), day("2014-02-19"))        # after the company left


def test_the_saved_table_covers_every_company_without_gaps_or_overlaps():
    table, ours = U.read_reference(sec.TABLE), U.load_symbols()
    assert set(table["company_id"]) == set(ours.loc[ours["end"].isna() | (ours["end"] > sec.FIRST_DAY), "company_id"])
    assert set(table.loc[table["cik"] == "", "company_id"]) == sec.NOT_AT_SEC
    for cid, own in table.groupby("company_id"):
        assert list(own["from_date"])[1:] == list(own["to_date"])[:-1] == sorted(own["from_date"])[1:], cid
        assert own["from_date"].iloc[0] == "" == own["to_date"].iloc[-1], cid
    by_hand = {cid: [(int(r.cik), r.from_date) for r in own.itertuples()] for cid, own in table.groupby("company_id")
               if cid not in sec.NOT_AT_SEC}
    assert all(by_hand[cid] == chain for cid, chain in sec.SUCCESSORS.items())
    assert all(by_hand[cid] == [(cik, "")] for cid, cik in sec.CHOSEN.items())
