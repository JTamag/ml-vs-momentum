"""Tests for the member-price download: rules, choosing a source, resuming, and loading (no network)."""
import numpy as np
import pandas as pd
import pytest

from mvm.sources import data as D
from mvm.sources import universe as U

DAYS = pd.bdate_range("2006-12-01", "2020-12-31")
TODAY = pd.Timestamp("2020-12-31")


def rows(periods, cid="TEST", name="Test Co"):
    """Symbols rows for one company: periods are (ticker, start, end or '')."""
    df = pd.DataFrame([{"company_id": cid, "name": name, "index_ticker": t, "start_date": s, "end_date": e,
                        "source": "", "source_symbol": "", "note": ""} for t, s, e in periods])
    df["start"] = pd.to_datetime(df["start_date"])
    df["end"] = pd.to_datetime(df["end_date"].replace("", None))
    return df


def prices(start, end, seed=0, scale=1.0):
    idx = DAYS[(DAYS >= start) & (DAYS <= end)]
    r = np.random.default_rng(seed).normal(0.0003, 0.02, len(idx))
    adj = 50 * np.cumprod(1 + r) * scale
    return pd.DataFrame({"adj_close": adj, "close": adj * 1.1, "volume": 1e6}, index=idx)


# Rules

def test_window_runs_from_13_months_before_joining_to_2_months_after_leaving():
    r = rows([("A", "2010-03-01", "2015-07-01")])
    assert D.company_window(r, TODAY) == (pd.Timestamp("2009-02-01"), pd.Timestamp("2015-09-01"))
    current = rows([("A", "2005-01-03", "")])
    assert D.company_window(current, TODAY) == (D.DOWNLOAD_START, TODAY)


def test_a_series_that_starts_after_the_company_left_is_rejected():
    # SentinelOne's prices under S start in 2021, long after Sprint left in 2013
    r = rows([("S", "2005-08-15", "2013-07-09")])
    later = pd.bdate_range("2021-06-30", "2026-12-22")
    assert "after it left" in D.check_series(later, r, DAYS, "acquired")


def test_a_series_with_too_few_member_days_is_rejected():
    r = rows([("A", "2008-01-02", "2016-02-01")])
    short = DAYS[(DAYS >= "2016-01-04") & (DAYS <= "2016-01-29")]
    assert "shares only" in D.check_series(short, r, DAYS, "acquired")


def test_a_bought_company_whose_prices_stop_too_early_is_rejected():
    r = rows([("A", "2008-01-02", "2019-11-21")])
    early = DAYS[(DAYS >= "2008-01-02") & (DAYS <= "2018-03-27")]
    assert "member days before the end" in D.check_series(early, r, DAYS, "acquired")
    # a company removed for its size may stop trading later; prices ending at removal are fine
    assert D.check_series(DAYS[DAYS <= "2019-11-20"], r, DAYS, "market cap") == ""


def test_agreement_counts_returns_within_a_tenth_of_a_point():
    a = prices("2010-01-01", "2010-12-31")["adj_close"]
    assert D.agreement(a, a * 3) == (1.0, len(a) - 1)
    b = a.copy()
    b.iloc[100] *= 1.05  # one bad price moves two returns
    share, n = D.agreement(a, b)
    assert n == len(a) - 1 and share == pytest.approx(1 - 2 / n)


def test_the_overlap_rule_allows_one_bad_price_but_no_more():
    assert not D.disagrees(190 / 192, 192)      # one bad price in a short overlap
    assert D.disagrees(188 / 192, 192)          # two bad prices
    assert not D.disagrees(2680 / 2700, 2700)   # 99.3%: the plan's 99% rule
    assert D.disagrees(2660 / 2700, 2700)       # 98.5%


def test_splice_scales_the_fill_to_meet_the_primary():
    full = prices("2008-01-01", "2018-03-27", seed=1)
    primary = full.loc["2016-01-01":] * 2.0          # same returns, different adjustment base
    out = D.splice(primary, full)
    assert out.index.equals(full.index)
    assert np.allclose(out["adj_close"].pct_change().dropna(), full["adj_close"].pct_change().dropna())
    assert out.loc["2016-01-04", "adj_close"] == pytest.approx(primary.loc["2016-01-04", "adj_close"])


def test_candidates_follow_the_plans_order():
    r = rows([("OLD", "2005-01-03", "2012-05-01"), ("NEW", "2012-05-01", "2019-03-01")], cid="NEW-201903")
    assert D.candidates("NEW-201903", r, None) == [
        ("yahoo", "NEW"), ("tiingo", "NEW"), ("tiingo", "OLD"), ("tiingo-directory", ""),
        ("wiki", "NEW"), ("wiki", "OLD")]
    assert D.candidates("NEW-201903", r, ("tiingo+wiki", "NEW+OLD")) == [("tiingo", "NEW"), ("wiki", "OLD")]


def test_wiki_comes_before_tiingo_for_a_company_that_left_before_wiki_ended():
    r = rows([("A", "2005-01-03", "2015-07-01")], cid="A-201507")
    assert D.candidates("A-201507", r, None) == [
        ("yahoo", "A"), ("wiki", "A"), ("tiingo", "A"), ("tiingo-directory", "")]
    current = rows([("B", "2005-01-03", "")], cid="B")
    assert D.candidates("B", current, None)[1] == ("tiingo", "B")
    # a Tiingo hint (an over-the-counter symbol) comes after WIKI for an early leaver
    big = rows([("BIG", "2004-01-02", "2013-02-14")], cid="BIG-201302")
    assert D.candidates("BIG-201302", big, None)[:3] == [("yahoo", "BIG"), ("wiki", "BIG"), ("tiingo", "BIGGQ")]


def test_test_year_members_are_downloaded_before_early_leavers():
    groups = {"OLD-201001": rows([("OLD", "2005-01-03", "2010-01-04")]),
              "MID-201506": rows([("MID", "2005-01-03", "2015-06-01")]),
              "NOW": rows([("NOW", "2005-01-03", "")])}
    reasons = {"OLD-201001": "acquired", "MID-201506": "market cap", "NOW": ""}
    assert D.download_order(groups, reasons) == ["NOW", "MID-201506", "OLD-201001"]


def test_a_used_up_tiingo_budget_defers_the_company_instead_of_calling_it_missing():
    r = rows([("Z", "2008-01-02", "2019-01-03")], cid="Z-201901")

    class NoBudget(FakeSources):
        def fetch(self, source, symbol, end):
            if source == "tiingo":
                raise D.TiingoBudgetUsed("470 symbols used")
            return super().fetch(source, symbol, end)

    fake = NoBudget({})
    out = D.resolve("Z-201901", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["status"] == "deferred"
    assert any("used up" in t[2] for t in out["tried"])


def test_tiingo_never_asks_for_a_new_symbol_past_the_monthly_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(D, "_keys", lambda: {"TIINGO_API_KEY": "fake", "NASDAQ_DATA_LINK_API_KEY": "fake"})
    calls = []
    monkeypatch.setattr(D.Sources, "_tiingo_get", lambda self, url, params=None: calls.append(url) or (200, []))
    month = pd.Timestamp.today().strftime("%Y-%m")
    full = [f"S{i}" for i in range(D.TIINGO_SYMBOLS_PER_MONTH)]
    src = D.Sources({"companies": {}, "tiingo_symbols": {month: list(full)}})
    with pytest.raises(D.TiingoBudgetUsed):
        src.tiingo("NEWSYM", TODAY)
    assert calls == []
    src.tiingo("S0", TODAY)                      # a symbol already used this month is still allowed
    assert len(calls) == 1


# Choosing a source

class FakeSources:
    def __init__(self, series, limit_on=None):
        self.series, self.calls, self.limit_on = series, [], limit_on

    def fetch(self, source, symbol, end):
        self.calls.append((source, symbol))
        if (source, symbol) == self.limit_on:
            raise D.LimitReached("Tiingo status 429", retry_after=60)
        return self.series.get((source, symbol), prices("2030-01-01", "2030-01-02"))

    def wiki(self, symbol):
        return self.series.get(("wiki", symbol), prices("2030-01-01", "2030-01-02"))

    def directory(self, rows):
        return []

    def yahoo(self, symbol):
        return prices("2006-12-01", "2020-12-31", seed=9)


def test_sprint_like_case_skips_the_reused_ticker_and_uses_wiki():
    r = rows([("S", "2005-08-15", "2013-07-09")], cid="S-201307")
    sprint = prices("2006-12-01", "2018-03-27", seed=2)
    fake = FakeSources({("yahoo", "S"): prices("2021-06-30", "2020-12-31"), ("wiki", "S"): sprint})
    out = D.resolve("S-201307", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["status"] == "done" and out["source"] == "wiki" and out["missing_member_days"] == 0
    assert out["tried"][0][:2] == ["yahoo", "S"] and out["tried"][0][2] != "ok"
    assert out["frame"].index.max() <= pd.Timestamp("2013-09-09")  # two months after leaving


def test_a_series_that_disagrees_with_wiki_on_an_old_ticker_is_rejected():
    r = rows([("A", "2008-01-02", "")], cid="A")
    wrong = prices("2006-12-01", "2020-12-31", seed=3)        # another company's prices
    right = prices("2006-12-01", "2020-12-31", seed=4)
    fake = FakeSources({("yahoo", "A"): wrong, ("tiingo", "A"): right, ("wiki", "A"): right.loc[:"2018-03-27"]})
    out = D.resolve("A", r, DAYS, "", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "tiingo"
    assert "agree with WIKI" in out["tried"][0][2]
    assert out["review"]


def test_a_few_wrong_wiki_prices_do_not_reject_a_right_series():
    # WIKI has wrong closes on 5 Feb 2018 and misses some late dividends
    r = rows([("A", "2017-03-01", "")], cid="A")
    right = prices("2006-12-01", "2020-12-31", seed=12)
    glitchy = right.loc[:"2018-03-27"].copy()
    for day in ["2017-11-30", "2018-02-05", "2018-03-01"]:
        glitchy.loc[day:, "adj_close"] *= 1.003 if day != "2018-02-05" else 1.0
    glitchy.loc["2018-02-05", "adj_close"] *= 1.005
    fake = FakeSources({("yahoo", "A"): right, ("wiki", "A"): glitchy})
    out = D.resolve("A", r, DAYS, "", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "yahoo" and out["tried"] == [["yahoo", "A", "ok"]]
    share, n = out["wiki_agreement"]
    assert 0.97 < share < 0.99 and n > 200
    assert out["review"] == []


def test_a_late_tiingo_series_is_filled_from_wiki():
    r = rows([("A", "2009-01-02", "2020-06-01")], cid="A-202006")
    full = prices("2006-12-01", "2020-08-01", seed=5)
    fake = FakeSources({("tiingo", "A"): full.loc["2016-01-01":] * 1.7, ("wiki", "A"): full.loc[:"2018-03-27"]})
    out = D.resolve("A-202006", r, DAYS, "market cap", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "tiingo+wiki" and out["missing_member_days"] == 0


def test_an_old_ticker_is_used_only_while_the_company_held_it():
    # Dow Chemical became DowDuPont in 2017; Tiingo's DOW now returns Dow Inc. (2019 spin-off)
    r = rows([("OLD", "2005-01-03", "2017-09-01"), ("NEW", "2017-09-01", "")], cid="NEW")
    full = prices("2006-12-01", "2020-12-31", seed=8)
    fake = FakeSources({("tiingo", "NEW"): full.loc["2017-06-01":] * 1.3,
                        ("tiingo", "OLD"): prices("2019-03-20", "2020-12-31", seed=7),
                        ("wiki", "OLD"): full.loc[:"2017-08-31"]})
    out = D.resolve("NEW", r, DAYS, "", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert ["tiingo", "OLD", "nothing came back"] in out["tried"]
    assert out["source"] == "tiingo+wiki" and out["missing_member_days"] == 0
    assert np.allclose(out["frame"]["adj_close"].pct_change().dropna(), full["adj_close"].pct_change().dropna())


def test_short_right_company_pieces_fill_the_main_series():
    r = rows([("OLD", "2005-01-03", "2017-09-01"), ("NEW", "2017-09-01", "")], cid="NEW")
    full = prices("2006-12-01", "2020-12-31", seed=10)
    fake = FakeSources({("yahoo", "NEW"): full.loc["2017-12-01":] * 0.5,
                        ("tiingo", "NEW"): full.loc["2017-06-01":"2018-01-31"],
                        ("wiki", "OLD"): full.loc[:"2017-08-31"]})
    out = D.resolve("NEW", r, DAYS, "", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "yahoo+tiingo+wiki" and out["missing_member_days"] == 0


def test_pieces_that_are_each_too_short_are_joined_and_flagged():
    r = rows([("OLD", "2016-01-04", "2017-09-01"), ("NEW", "2017-09-01", "2018-06-01")], cid="NEW-201806")
    full = prices("2006-12-01", "2018-08-01", seed=11)
    fake = FakeSources({("tiingo", "NEW"): full.loc["2017-08-01":],        # under 250 member days
                        ("wiki", "OLD"): full.loc[:"2017-08-31"]})         # stops 9 months early
    out = D.resolve("NEW-201806", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["status"] == "done" and out["missing_member_days"] == 0
    assert out["review"] == ["joined from series that were each too short alone"]


def test_nothing_usable_is_recorded_as_missing():
    r = rows([("Z", "2008-01-02", "2012-01-03")], cid="Z-201201")
    fake = FakeSources({})
    out = D.resolve("Z-201201", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["status"] == "missing" and len(out["tried"]) >= 3


# The download loop and loading

@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PRICES_DIR", tmp_path / "prices")
    monkeypatch.setattr(D, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(D, "PROGRESS_FILE", tmp_path / "progress.json")
    sym = pd.concat([rows([("AAA", "2008-01-02", "")], cid="AAA"),
                     rows([("BBB", "2008-01-02", "2015-06-01")], cid="BBB-201506")])
    path = tmp_path / "symbols.csv"
    sym[U.COLUMNS].to_csv(path, index=False)
    monkeypatch.setattr(U, "SYMBOLS_FILE", path)
    return tmp_path


def test_a_rate_limit_is_never_recorded_as_no_data(sandbox):
    series = {("yahoo", "AAA"): prices("2006-12-01", "2020-12-31", seed=6),
              ("wiki", "AAA"): prices("2006-12-01", "2018-03-27", seed=6)}
    fake = FakeSources(series, limit_on=("tiingo", "BBB"))
    progress = D.download(wait=False, sources=fake, today=TODAY)
    assert progress["companies"]["AAA"]["status"] == "done"
    assert "BBB-201506" not in progress["companies"]      # stopped, to be resumed, not 'missing'
    assert (sandbox / "prices" / "AAA.csv").exists()


def test_a_company_found_missing_on_a_new_run_loses_its_old_prices(sandbox):
    # the old Johnson Controls had Tyco's prices; once those are ruled out it has none
    series = {("yahoo", "AAA"): prices("2006-12-01", "2020-12-31", seed=6),
              ("tiingo", "BBB"): prices("2006-12-01", "2015-08-01", seed=17)}
    D.download(wait=False, sources=FakeSources(series), today=TODAY)
    assert (sandbox / "prices" / "BBB-201506.csv").exists()
    progress = D.download(wait=False, only=["BBB-201506"], sources=FakeSources({}), today=TODAY)
    assert progress["companies"]["BBB-201506"]["status"] == "missing"
    assert not (sandbox / "prices" / "BBB-201506.csv").exists()
    assert (sandbox / "prices" / "AAA.csv").exists()


def test_the_wiki_sample_is_compared_with_tiingo(sandbox):
    full = prices("2006-12-01", "2015-08-01", seed=13)

    class Fake(FakeSources):
        def wiki(self, symbol):
            return full

        def tiingo(self, symbol, end):
            return full * 1.2 if symbol == "BBB" else prices("2030-01-01", "2030-01-02")

    progress = {"companies": {"BBB-201506": {"status": "done", "source": "wiki", "symbol": "BBB"},
                              "AAA": {"status": "done", "source": "yahoo", "symbol": "AAA"}}}
    D.save_progress(progress)
    results = D.check_wiki_sample(5, sources=Fake({}), today=TODAY)
    assert list(results) == ["BBB-201506"]                  # only WIKI-priced companies are sampled
    assert results["BBB-201506"][:1] == [1.0] and results["BBB-201506"][2] == "BBB"


def test_load_panel_lines_up_prices_and_membership_and_stops_before_the_holdout(sandbox):
    days = pd.bdate_range("2022-06-01", "2024-03-29")
    spy = pd.DataFrame({"adj_close": 1.0, "close": 1.0, "volume": 1.0}, index=days)
    D.write_price_file("SPY", spy, "yahoo")
    D.write_price_file("AAA", spy.iloc[5:] * 2, "yahoo")
    adj, dv, members = D.load_panel()
    assert adj.index.max() < pd.Timestamp("2024-01-01")
    assert list(adj.columns) == ["AAA", "BBB-201506"] == list(members.columns)
    assert adj["AAA"].iloc[:5].isna().all() and adj["BBB-201506"].isna().all()
    assert (adj.dtypes == float).all() and (dv.dtypes == float).all()   # also a company with no file
    assert members["AAA"].all() and not members["BBB-201506"].any()
    assert dv["AAA"].iloc[-1] == pytest.approx(4.0)       # close times volume
    full, _, _ = D.load_panel(final=True)
    assert full.index.max() == days.max()
    assert D.price_dates()["AAA"].equals(days[5:])


# Series known to hold another company's prices

def test_a_wrong_wiki_ticker_is_not_used_to_check_the_company(monkeypatch):
    # Under Armour class A traded as UA until Dec 2016; WIKI files UA under the class C shares
    r = rows([("UA", "2014-05-01", "2016-12-07"), ("UAA", "2016-12-07", "2020-06-01")], cid="UAA-202006")
    class_a = prices("2006-12-01", "2020-08-01", seed=13)
    class_c = prices("2016-04-08", "2018-03-27", seed=14)
    fake = FakeSources({("yahoo", "UAA"): class_a, ("wiki", "UA"): class_c,
                        ("wiki", "UAA"): class_a.loc[:"2018-03-27"]})
    out = D.resolve("UAA-202006", r, DAYS, "market cap", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert "agree with WIKI UA" in out["tried"][0][2]            # without the list: rejected
    monkeypatch.setitem(D.WRONG_SERIES, "UAA-202006", {("wiki", "UA")})
    out = D.resolve("UAA-202006", r, DAYS, "market cap", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "yahoo" and out["missing_member_days"] == 0
    assert out["wiki_agreement"][1] > 200                        # still checked against WIKI UAA


def test_a_series_holding_the_later_owners_prices_is_never_used(monkeypatch):
    # Actavis renamed itself Allergan and took AGN: Tiingo's and WIKI's AGN are Actavis
    r = rows([("AGN", "2008-01-02", "2015-03-23")], cid="AGN-201503")
    actavis = prices("2006-12-01", "2020-12-31", seed=15)
    allergan = prices("2006-12-01", "2015-05-22", seed=16)
    fake = FakeSources({("tiingo", "AGN"): actavis, ("wiki", "AGN"): actavis.loc[:"2018-03-27"],
                        ("tiingo", "P360"): allergan})
    monkeypatch.setitem(D.HINTS, "AGN-201503", [("tiingo", "P360")])
    monkeypatch.setitem(D.WRONG_SERIES, "AGN-201503", {("tiingo", "AGN"), ("wiki", "AGN"), ("yahoo", "AGN")})
    assert D.candidates("AGN-201503", r, None)[0] == ("tiingo", "P360")
    assert not {("tiingo", "AGN"), ("wiki", "AGN"), ("yahoo", "AGN")} & set(D.candidates("AGN-201503", r, None))
    out = D.resolve("AGN-201503", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["source"] == "tiingo" and out["symbol"] == "P360"
    assert ("tiingo", "AGN") not in fake.calls and ("wiki", "AGN") not in fake.calls


def test_big_moves_stop_before_the_holdout():
    idx = pd.bdate_range("2015-01-01", "2024-03-29")
    adj = pd.Series(10.0, index=idx)
    adj.loc["2015-06-01":] *= 1.6
    adj.loc["2024-02-01":] *= 3.0
    assert D.big_moves(pd.DataFrame({"adj_close": adj})) == ["2015-06-01 +60%"]


# Disputed days: a third source decides

SPIN_DAY = pd.Timestamp("2016-07-05")


def missed_spin_off(seed=18, jump=1.6):
    """The right series, and one whose source missed an adjustment: +60% on SPIN_DAY, as Danaher's."""
    right = prices("2006-12-01", "2020-12-31", seed=seed)
    wrong = right.copy()
    wrong.loc[wrong.index < SPIN_DAY, "adj_close"] /= jump
    return right, wrong


def test_a_day_the_other_two_sources_reject_is_replaced():
    r = rows([("A", "2008-01-02", "")], cid="A")
    right, wrong = missed_spin_off()
    fake = FakeSources({("tiingo", "A"): right, ("wiki", "A"): right.loc[:"2018-03-27"]})
    out, changed, left = D.settle_disputes("A", wrong.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert [c[0] for c in changed] == ["2016-07-05"] and changed[0][-1] == "tiingo:A" and left == []
    assert np.allclose(out["adj_close"].pct_change().dropna(), right["adj_close"].pct_change().dropna())
    assert out["adj_close"].iloc[-1] == wrong["adj_close"].iloc[-1]      # later prices as the source gave them


def test_when_wiki_is_the_odd_one_out_nothing_changes():
    # WIKI missed a 2-for-1 split in its last weeks (as for Aflac on 19 March 2018)
    r = rows([("A", "2008-01-02", "")], cid="A")
    right = prices("2006-12-01", "2020-12-31", seed=19)
    glitchy = right.loc[:"2018-03-27"].copy()
    glitchy.loc["2018-03-19":, "adj_close"] /= 2
    fake = FakeSources({("tiingo", "A"): right, ("wiki", "A"): glitchy})
    out, changed, left = D.settle_disputes("A", right.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert changed == [] and left == [] and out["adj_close"].equals(right["adj_close"])


def test_three_different_answers_are_left_for_a_decision_by_hand():
    r = rows([("A", "2008-01-02", "")], cid="A")
    right, wrong = missed_spin_off()
    third = right.copy()
    third.loc[third.index < SPIN_DAY, "adj_close"] /= 0.8                # says -20% that day
    fake = FakeSources({("tiingo", "A"): third, ("wiki", "A"): right.loc[:"2018-03-27"]})
    out, changed, left = D.settle_disputes("A", wrong.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert changed == [] and [d[0] for d in left] == ["2016-07-05"]
    assert out["adj_close"].equals(wrong["adj_close"])


def test_a_source_one_day_late_is_not_a_dispute():
    r = rows([("A", "2008-01-02", "")], cid="A")
    right = prices("2006-12-01", "2020-12-31", seed=20)
    right.loc[right.index >= SPIN_DAY, "adj_close"] *= 1.15              # a real +15% day
    late = right.copy()
    late.loc[SPIN_DAY, "adj_close"] = late["adj_close"].shift(1).loc[SPIN_DAY]   # yesterday's price repeated
    fake = FakeSources({("wiki", "A"): right.loc[:"2018-03-27"]})
    assert D.disputed_days("A", late.assign(source="tiingo"), r, fake.wiki) == []


def test_a_third_source_holding_another_company_is_ignored():
    r = rows([("A", "2008-01-02", "")], cid="A")
    right, wrong = missed_spin_off()
    fake = FakeSources({("tiingo", "A"): prices("2006-12-01", "2020-12-31", seed=21),
                        ("wiki", "A"): right.loc[:"2018-03-27"]})
    _, changed, left = D.settle_disputes("A", wrong.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert changed == [] and left[0][-1] == "no third source"


def test_a_day_decided_by_hand_is_applied(monkeypatch):
    r = rows([("A", "2008-01-02", "")], cid="A")
    right, wrong = missed_spin_off()
    monkeypatch.setitem(D.DAY_DECISIONS, ("A", "2016-07-05"), 0.02)
    fake = FakeSources({("wiki", "A"): right.loc[:"2018-03-27"]})
    out, changed, left = D.settle_disputes("A", wrong.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert changed[0][-2:] == [0.02, "decided by hand"] and left == []
    assert out["adj_close"].pct_change().loc[SPIN_DAY] == pytest.approx(0.02)


def test_prices_can_end_on_the_last_day_in_the_index(monkeypatch):
    # Sara Lee split in two the day it left; the next day's price is another security
    r = rows([("SLE", "2008-01-02", "2012-06-29")], cid="SLE-201206")
    full = prices("2006-12-01", "2012-08-31", seed=22)
    monkeypatch.setitem(D.END_AT_EXIT, "SLE-201206", "split in two")
    fake = FakeSources({("wiki", "SLE"): full})
    out = D.resolve("SLE-201206", r, DAYS, "acquired", fake.fetch, fake.wiki, fake.directory, TODAY)
    assert out["status"] == "done" and out["frame"].index.max() == pd.Timestamp("2012-06-28")


def test_the_download_settles_disputed_days(sandbox):
    right, wrong = missed_spin_off(seed=23)
    fake = FakeSources({("yahoo", "AAA"): wrong, ("wiki", "AAA"): right.loc[:"2018-03-27"], ("tiingo", "AAA"): right})
    progress = D.download(wait=False, only=["AAA"], sources=fake, today=TODAY)
    state = progress["companies"]["AAA"]
    assert state["day_check"] and [c[0] for c in state["changed_days"]] == ["2016-07-05"]
    saved = D.read_price_file("AAA")["adj_close"]
    assert saved.pct_change().loc[SPIN_DAY] == pytest.approx(right["adj_close"].pct_change().loc[SPIN_DAY])


def test_companies_downloaded_earlier_get_the_check_once(sandbox):
    right, wrong = missed_spin_off(seed=24)
    fake = FakeSources({("yahoo", "AAA"): wrong, ("wiki", "AAA"): right.loc[:"2018-03-27"], ("tiingo", "AAA"): right})
    progress = D.download(wait=False, only=["AAA"], sources=fake, today=TODAY)
    D.write_price_file("AAA", wrong.assign(source="yahoo"))              # as saved before the check existed
    progress["companies"]["AAA"] = {"status": "done", "source": "yahoo", "symbol": "AAA", "review": []}
    D.save_progress(progress)
    D.check_existing_days(wait=False, sources=fake, today=TODAY)
    state = D.load_progress()["companies"]["AAA"]
    assert state["day_check"] and len(state["changed_days"]) == 1
    assert D.read_price_file("AAA")["adj_close"].pct_change().loc[SPIN_DAY] == pytest.approx(
        right["adj_close"].pct_change().loc[SPIN_DAY])


def test_late_big_moves_are_checked_against_tiingo(sandbox):
    right = prices("2006-12-01", "2020-12-31", seed=25)
    right.loc[right.index >= "2019-05-01", "adj_close"] *= 1.4          # a real +40% day, Tiingo agrees
    wrong = right.copy()
    wrong.loc[wrong.index < "2019-09-03", "adj_close"] /= 1.5            # a missed adjustment: +50%
    fake = FakeSources({("yahoo", "AAA"): wrong, ("tiingo", "AAA"): right})
    D.download(wait=False, only=["AAA"], sources=fake, today=TODAY)
    progress = D.check_late_moves(0.3, wait=False, sources=fake, today=TODAY)
    verdicts = {row[0]: row[-1] for row in progress["late_moves_0.3"]["AAA"]}
    assert verdicts == {"2019-05-01": "agrees", "2019-09-03": "decide by hand"}


def test_a_late_move_decided_by_hand_is_no_longer_open(sandbox, monkeypatch, capsys):
    right = prices("2006-12-01", "2020-12-31", seed=26)
    right.loc[right.index >= "2019-05-01", "adj_close"] *= 1.4          # a real +40% day, no third source
    fake = FakeSources({("yahoo", "AAA"): right})
    D.download(wait=False, only=["AAA"], sources=fake, today=TODAY)
    D.check_late_moves(0.3, wait=False, sources=fake, today=TODAY)
    assert "1 to decide by hand" in capsys.readouterr().out
    monkeypatch.setitem(D.DAY_DECISIONS, ("AAA", "2019-05-01"), "keep")
    D.check_late_moves(0.3, wait=False, sources=fake, today=TODAY)       # resumes from saved results
    assert "1 decided by hand, 0 to decide by hand" in capsys.readouterr().out


def test_a_hand_decision_can_cover_a_day_the_check_did_not_flag(monkeypatch):
    # TFCFA: Tiingo moved a spin-off adjustment to the wrong day, so two days need fixing
    r = rows([("A", "2008-01-02", "")], cid="A")
    right, wrong = missed_spin_off()
    early = pd.Timestamp("2016-06-15")
    wrong.loc[wrong.index < early, "adj_close"] *= 0.93         # a second, smaller error (7.5 points): not flagged
    fake = FakeSources({("tiingo", "A"): right, ("wiki", "A"): right.loc[:"2018-03-27"]})
    monkeypatch.setitem(D.DAY_DECISIONS, ("A", "2016-06-15"), ("wiki", "A"))   # a named source, not a copied figure
    out, changed, _ = D.settle_disputes("A", wrong.assign(source="yahoo"), r, fake.wiki, fake.fetch, TODAY)
    assert [c[0] for c in changed] == ["2016-06-15", "2016-07-05"] and changed[0][2] is None
    assert np.allclose(out["adj_close"].pct_change().dropna(), right["adj_close"].pct_change().dropna())


# Kenneth French's momentum portfolios (step 4's cross-check)

FRENCH_SAMPLE = """This file was created using the 202611 CRSP database.

  Average Value Weighted Returns -- Monthly
,SMALL LoPRIOR,ME1 PRIOR2,SMALL HiPRIOR,BIG LoPRIOR,ME2 PRIOR2,BIG HiPRIOR
202312,   1.00,   2.00,   3.00,   4.00,   5.00,   6.50
202401,   1.00,   2.00,   3.00,   4.00,   5.00,  -2.25
202402,   1.00,   2.00,   3.00,   4.00,   5.00, -99.99

  Average Equal Weighted Returns -- Monthly
,SMALL LoPRIOR,ME1 PRIOR2,SMALL HiPRIOR,BIG LoPRIOR,ME2 PRIOR2,BIG HiPRIOR
202312,   9.00,   9.00,   9.00,   9.00,   9.00,   9.00
"""


def test_the_french_file_gives_the_big_high_momentum_column_in_decimals():
    s = D.parse_french(FRENCH_SAMPLE)
    assert s.to_dict() == {pd.Period("2023-12", "M"): 0.065, pd.Period("2024-01", "M"): -0.0225}


def test_french_returns_stop_before_the_holdout(tmp_path, monkeypatch):
    import zipfile
    monkeypatch.setattr(D, "RAW_DIR", tmp_path)
    (tmp_path / "french").mkdir()
    with zipfile.ZipFile(tmp_path / "french" / D.FRENCH_URL.rsplit("/", 1)[-1], "w") as z:
        z.writestr("6_Portfolios_ME_Prior_12_2.csv", FRENCH_SAMPLE)
    assert list(D.french_momentum().index) == [pd.Period("2023-12", "M")]
    assert len(D.french_momentum(final=True)) == 2
    assert D.french_momentum(minus_losers=True).tolist() == pytest.approx([0.025])                     # 6.50 - 4.00
    assert D.french_momentum(final=True, minus_losers=True).tolist() == pytest.approx([0.025, -0.0625])
