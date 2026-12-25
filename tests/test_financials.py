"""Tests for the company financials. Every report here is made up."""
import numpy as np
import pandas as pd
import pytest

from mvm import config as C
from mvm.sources import financials as F
from mvm.sources import sec
from mvm.sources import universe as U

M = 1e6


def rows(filed, report, form, year_end=None, **amounts):
    """One report's rows. Assets_2013_12_31=5 is on a balance sheet; Revenues=(5, 4) covers the year to year_end and
    the year before. Amounts are in millions."""
    out = []
    for name, amount in amounts.items():
        if isinstance(amount, tuple):
            end = pd.Timestamp(year_end)
            for back, value in enumerate(amount):
                last = end - pd.DateOffset(years=back)
                first = last - pd.DateOffset(years=1) + pd.Timedelta(days=1)
                out.append((filed, report, form, name, str(first.date()), str(last.date()), value * M))
        else:
            name, day = name.split("_", 1)
            out.append((filed, report, form, name, None, day.replace("_", "-"), amount * M))
    return out


FIRST = rows("2014-02-20", "r1", "10-K", "2013-12-31", NetIncomeLoss=(20, 9), Revenues=(300, 200),
             Assets_2013_12_31=200, Assets_2012_12_31=100, LongTermDebt_2013_12_31=50)


def last(table):
    return table.iloc[-1]


def test_the_five_inputs_of_one_yearly_report():
    row = last(F.history(FIRST))
    assert row["profit"] == pytest.approx(0.10)
    assert row["profit_change"] == pytest.approx(0.10 - 0.09)
    assert row["revenue_growth"] == pytest.approx(0.5)
    assert row["asset_growth"] == pytest.approx(1.0)
    assert row["debt"] == pytest.approx(0.25)


def test_a_quarterly_report_changes_only_the_debt():
    quarter = rows("2014-05-01", "r2", "10-Q", Assets_2014_03_31=400, LongTermDebt_2014_03_31=40)
    quarter += rows("2014-05-01", "r2", "10-Q", "2014-03-31", NetIncomeLoss=(99, 1), Revenues=(999, 1))
    table = F.history(FIRST + quarter)
    assert list(table["filed"]) == ["2014-02-20", "2014-05-01"]
    assert list(table["debt"]) == pytest.approx([0.25, 0.10])
    assert table["profit"].nunique() == 1 == table["revenue_growth"].nunique()
    assert last(table)["profit_filed"] == "2014-02-20" and last(table)["sheet_filed"] == "2014-05-01"


def test_a_correction_counts_only_from_its_own_day_and_does_not_make_the_year_newer():
    table = F.history(FIRST + rows("2014-09-01", "r3", "10-K/A", "2013-12-31", NetIncomeLoss=(10, 9)))
    assert list(table["profit"]) == pytest.approx([0.10, 0.05])
    assert set(table["profit_filed"]) == {"2014-02-20"}


def test_net_income_comes_from_the_newest_year_and_prefers_a_name_with_both_years():
    day = F.number("2013-12-31")
    report = {"NetIncomeLoss": {day - 365: 5.0}, "ProfitLoss": {day: 8.0, day - 365: 6.0}}
    assert F.profit_of(report) == (day, "ProfitLoss", 8.0, 6.0)
    assert F.profit_of({"NetIncomeLoss": {day: 7.0}, "ProfitLoss": {day: 8.0, day - 365: 6.0}})[1] == "ProfitLoss"
    assert F.profit_of({"Revenues": {day: 1.0}}) is None


def revenue(**names):
    day = F.number("2013-12-31")
    return F.revenue_of({name: dict(zip((day, day - 365), pair)) for name, pair in names.items()})[1:]


def test_revenue_passes_over_a_part_of_the_total():
    assert revenue(Revenues=(20, 10), SalesRevenueNet=(199, 180)) == ("SalesRevenueNet", 199, 180)
    assert revenue(Revenues=(150, 140), SalesRevenueNet=(199,
                                                         180))[0] == "Revenues"            # over half: keeps its place


def test_growth_is_missing_and_not_taken_from_a_small_part_with_both_years():
    assert revenue(SalesRevenueNet=(900,), OperatingLeaseLeaseIncome=(20, 10)) == ("SalesRevenueNet", 900, None)


def test_a_banks_revenue_is_net_interest_plus_other_income():
    assert revenue(InterestIncomeExpenseNet=(60, 50), NoninterestIncome=(40, 30))[1:] == (100, 80)


def test_sales_with_tax_are_used_only_without_the_other_name():
    assert revenue(**{F.WITH_TAX: (80, 70), F.WITHOUT_TAX: (30, 28)}) == (F.WITHOUT_TAX, 30, 28)
    assert revenue(**{F.WITH_TAX: (80, 70)}) == (F.WITH_TAX, 80, 70)


def test_negative_revenue_is_no_crash_and_no_growth_from_below_zero():
    assert revenue(Revenues=(-5, -3)) == ("Revenues", -5, -3)
    table = F.history(rows("2014-02-20", "r", "10-K", "2013-12-31", Revenues=(5, -3), Assets_2013_12_31=200))
    assert "revenue_growth" not in table


@pytest.mark.parametrize("sheet, debt", [
    ({"LongTermDebt": 100}, 100),
    ({"LongTermDebtNoncurrent": 90, "LongTermDebtCurrent": 10}, 100),
    ({"LongTermDebt": 100, "LongTermDebtNoncurrent": 90, "LongTermDebtCurrent": 10}, 100),
    ({"LongTermDebt": 90, "LongTermDebtCurrent": 10}, 90),                                      # nothing says more
    ({"LongTermDebt": 90, "LongTermDebtCurrent": 10, "DebtInstrumentCarryingAmount": 100}, 100),
    ({"LongTermDebtNoncurrent": 90, "ShortTermBorrowings": 7}, 97),
    ({"LongTermDebtNoncurrent": 90, "LongTermDebtCurrent": 0, "ShortTermBorrowings": 7}, 90),
    ({"LongTermDebtAndCapitalLeaseObligations": 80, "LongTermDebtAndCapitalLeaseObligationsCurrent": 5}, 85),
    ({"SeniorLongTermNotes": 60, "ConvertibleLongTermNotesPayable": 20, "ConvertibleDebtNoncurrent": 18,
      "SeniorNotesCurrent": 5}, 85),
    ({"SeniorNotes": 40, "LineOfCredit": 10}, 50),
    ({"LongTermDebt": 10, "SeniorNotes": 300}, 300),                                            # only a part
    ({"NotesPayable": 30}, 30), ({"BorrowedFunds": 30}, 30), ({"LongTermDebt": -5}, 0),
    ({"Assets": 900}, None), ({"LongTermDebtCurrent": 10}, None)])
def test_debt_on_one_balance_sheet(sheet, debt):
    assert F.debt_of(sheet)[0] == debt


def sheets(*debts, start="2013-03-31", form="10-Q"):
    out = []
    for k, debt in enumerate(debts):
        day = pd.Timestamp(start) + pd.offsets.QuarterEnd(k) if k else pd.Timestamp(start)
        named = {} if debt is None else {f"LongTermDebt_{day:%Y_%m_%d}": debt}
        out += rows(str((day + pd.Timedelta(days=30)).date()), f"q{k}", form, **{f"Assets_{day:%Y_%m_%d}": 100},
                    **named)
    return out


def test_no_debt_named_keeps_the_last_share_for_four_sheets_and_then_counts_as_zero():
    table = F.history(sheets(30, None, None, None, None, None))
    assert list(table["debt"]) == pytest.approx([0.3, 0.3, 0.3, 0.3, 0.3, 0.0])
    assert last(F.history(sheets(30, 0, None)))["debt"] == 0


def with_interest(paid, debt, **more):
    return last(F.history(rows("2014-02-20", "r", "10-K", "2013-12-31", NetIncomeLoss=(20, 9), InterestExpense=(paid,
                                                                                                                1),
                               Assets_2013_12_31=1000, LongTermDebt_2013_12_31=debt, **more)))


def test_debt_is_unknown_if_the_interest_is_too_high_for_it():
    assert np.isnan(np.float64(with_interest(30, 100)["debt"] or np.nan))
    assert with_interest(30, 100)["debt_found"] == "unknown"
    assert with_interest(19, 100)["debt"] == pytest.approx(0.1)
    assert with_interest(2, 0)["debt"] == 0                                     # hardly any interest
    assert with_interest(30, 100, NoninterestIncome=(5, 4))["debt"] == pytest.approx(0.1)       # a bank


def test_debt_is_unknown_by_hand_or_above_five_times_the_assets():
    assert last(F.history(FIRST, hidden=True))["debt_found"] == "unknown"
    assert with_interest(0, 5001)["debt_found"] == "unknown" and with_interest(0, 3000)["debt"] == 3


def test_shells_and_sheets_dated_after_their_filing_are_ignored(monkeypatch):
    shell = rows("2014-05-01", "r2", "10-Q", Assets_2014_03_31=0.001)
    assert last(F.history(FIRST + shell))["sheet_end"] == "2013-12-31"
    row = lambda end: {"filed": "2014-05-01", "accn": "a", "form": "10-Q", "end": end, "val": 9}
    reply = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [row("2014-03-31"), row("2014-06-30")]}}}}}
    monkeypatch.setattr(sec, "figures", lambda cik: reply)
    assert [r[5] for r in F.filed_rows(1, "2014-01-01", "2015-01-01")] == ["2014-03-31"]
    assert F.filed_rows(1, "2014-05-01", "2014-05-02") and not F.filed_rows(1, "2014-01-01", "2014-05-01")
    assert not F.filed_rows(1, "2014-05-02", "2015-01-01")


def test_assets_at_the_years_end_are_the_nearest_day_not_an_accounting_change_on_new_years_day():
    change = rows("2014-05-01", "r2", "10-Q", Assets_2014_01_01=900, Assets_2014_03_31=210)
    assert last(F.history(FIRST + change))["profit"] == pytest.approx(0.10)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FILE", tmp_path / "financials.csv.gz")
    late = rows("2024-02-20", "r9", "10-K", "2023-12-31", NetIncomeLoss=(50, 20), Assets_2023_12_31=100,
                Assets_2022_12_31=100)
    pd.concat([F.history(FIRST).assign(company_id="A"), F.history(late).assign(company_id="NA")]).reindex(
        columns=F.COLUMNS).to_csv(F.FILE, index=False)


def test_inputs_are_known_from_the_filing_day_for_15_months(saved):
    days = pd.to_datetime(["2014-02-19", "2014-02-20", "2015-05-20", "2015-05-21"])
    table = F.inputs(days, ["A", "B"])
    for name in F.INPUTS:
        assert list(table[name]["A"].notna()) == [False, True, True, False], name
        assert table[name]["B"].isna().all() and list(table[name].columns) == ["A", "B"]


def test_reports_from_2024_on_need_final(saved):
    day = pd.to_datetime(["2024-02-29"])
    assert F.load()["filed"].max() < pd.Timestamp(C.HOLDOUT_START)
    assert F.inputs(day, ["NA"])["profit"].isna().all().all()
    assert F.inputs(day, ["NA"], final=True)["profit"].loc[day[0], "NA"] == pytest.approx(0.5)


def test_build_joins_a_companys_registrants(monkeypatch):
    table = pd.DataFrame({"company_id": ["A", "A"], "cik": [1, 2], "start": pd.to_datetime(["1990-01-01",
                                                                                            "2014-01-01"]),
                          "end": pd.to_datetime(["2014-01-01", "2200-01-01"])})
    row = lambda filed, end, value: {"filed": filed, "accn": filed, "form": "10-Q", "end": end, "val": value * M}
    assets = {1: [row("2013-05-01", "2013-03-31", 100), row("2014-05-01", "2014-03-31", 999)],
              2: [row("2013-05-02", "2013-03-31", 999), row("2014-05-01", "2014-03-31", 300)]}
    monkeypatch.setattr(sec, "load_table", lambda: table)
    monkeypatch.setattr(sec, "figures", lambda cik: {"facts": {"us-gaap": {"Assets": {"units": {"USD": assets[cik]}}}}})
    assert list(F.build()["assets"]) == [100 * M, 300 * M]


def test_the_printed_check_has_40_reports_and_at_least_36_right():
    table = U.read_reference(U.REF_DIR / "sec_check.csv")
    figures = ["revenue", "net_income", "assets", "debt"]
    ours, printed = (table[[f + end for f in figures]].astype(float).to_numpy() for end in ("", "_printed"))
    right = (np.abs(ours - printed) <= 0.1 * np.abs(printed)).all(axis=1)
    assert len(table) == 40 and list(np.where(right, "yes", "no")) == list(table["all_four_right"])
    assert right.sum() >= 36
