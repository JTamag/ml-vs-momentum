"""Company financials: five inputs for each S&P 500 company, from the reports it filed with the SEC.

    input            formula                                                the effect behind it
    profit           net income / assets at the end of that year            profitable companies do better
    profit_change    profit minus the year before's                         improving companies do better
    revenue_growth   revenue / the year before's - 1                        growth
    asset_growth     assets at the end of the year / a year before - 1      fast expansion tends to disappoint
    debt             long-term debt / assets on the newest balance sheet    risk

When a figure counts: from the day it was filed, and a correction only from its own day on. A report filed on the
decision day counts, because the trade comes at the next day's close. Net income and revenue come from yearly reports
(a year of 350 to 380 days), balance sheets also from quarterly ones. An input is missing if its newest period was first
filed more than 15 months before.

Which figure: companies file the same thing under different names, so each figure has a list of names, in a fixed order.
    net income   the first name that has both years
    revenue      the first name with at least half of the largest amount: a smaller one is only a part of the total
    debt         long-term debt with the part due soon, found in up to seven ways; again the first with at least half
                 of the largest amount
A balance sheet that names no debt counts as zero debt only if the four before it name none either; otherwise the last
known share is kept. The SEC's figures leave out amounts that a report splits by line of business, so some debt is
hidden. If a year's interest is more than 20% of the debt found, and more than 0.25% of the assets, debt is unknown (a
missing value, not zero). Banks are left out of this check, because they also pay interest on deposits.

Filing mistakes: a balance sheet is ignored if it is dated after its own filing day or has under 50 million dollars of
assets (the empty shell of a new parent company, or an amount filed without its thousands or millions). Debt above five
times the assets is unknown.

Run: python -m mvm.sources.financials               read the SEC's replies (sec.py downloads them), write
                                                    data/financials.csv.gz and show how many company-months have
                                                    each input, by year; takes about a minute
     python -m mvm.sources.financials --sample 40   draw 40 yearly reports at random, to hold against the printed ones
"""
from __future__ import annotations

import argparse
import functools
from collections import defaultdict
from datetime import date
from itertools import groupby

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import walkforward as WF
from mvm.sources import sec
from mvm.sources import universe as U

FILE = C.DATA_DIR / "financials.csv.gz"
INPUTS = ["profit", "profit_change", "revenue_growth", "asset_growth", "debt"]
FILED = {"profit": "profit_filed", "profit_change": "profit_filed", "asset_growth": "profit_filed",
         "revenue_growth": "revenue_filed", "debt": "sheet_filed"}      # the day each input's period was first filed
ENOUGH = 0.85                       # stop before any model if a year has all five inputs on fewer company-months
YEAR = 365.25
SHELL = 50e6                        # less than 50 million dollars of assets: an empty shell or a filing mistake

PROFIT = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
BANK_REVENUE = ("InterestIncomeExpenseNet", "NoninterestIncome")        # banks: these two together are the revenue
WITH_TAX = "RevenueFromContractWithCustomerIncludingAssessedTax"        # only if the name without sales tax is absent
WITHOUT_TAX = "RevenueFromContractWithCustomerExcludingAssessedTax"
REVENUE = ["Revenues", "RevenuesNetOfInterestExpense", "+".join(BANK_REVENUE), WITHOUT_TAX, "SalesRevenueNet",
           "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RealEstateRevenueNet",
           "RegulatedAndUnregulatedOperatingRevenue", "UtilityRevenue", "ElectricUtilityRevenue",
           "SalesRevenueEnergyServices", "RegulatedOperatingRevenue", "OilAndGasRevenue", "OilAndGasSalesRevenue",
           "RefiningAndMarketingRevenue", "RevenueOilAndGasServices", "RevenueMineralSales",
           "HealthCareOrganizationRevenue", "HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts",
           "HealthCareOrganizationPatientServiceRevenue", "FoodAndBeverageRevenue",
           "RevenuesExcludingInterestAndDividends", "SalesRevenueServicesGross",
           "OperatingLeasesIncomeStatementLeaseRevenue", "OperatingLeaseLeaseIncome", WITH_TAX]

# Debt by kind. Names in one bracket mean the same, so only the largest counts; the brackets are added up.
SOON = ("LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent")
LONG_KINDS = [("UnsecuredLongTermDebt",), ("SecuredLongTermDebt",), ("SeniorLongTermNotes",), ("LongTermNotesPayable",),
              ("ConvertibleLongTermNotesPayable", "ConvertibleDebtNoncurrent"),
              ("ConvertibleSubordinatedDebtNoncurrent",), ("OtherLongTermDebtNoncurrent",), ("LongTermLineOfCredit",),
              ("LongTermLoansPayable", "LongTermLoansFromBank"), ("LongTermNotesAndLoans",),
              ("SubordinatedLongTermDebt",), ("JuniorSubordinatedLongTermNotes",), ("OtherLongTermNotesPayable",),
              ("MediumtermNotesNoncurrent",)]
SOON_KINDS = [("UnsecuredDebtCurrent",), ("SecuredDebtCurrent",), ("SeniorNotesCurrent",), ("NotesPayableCurrent",),
              ("ConvertibleNotesPayableCurrent", "ConvertibleDebtCurrent"), ("ConvertibleSubordinatedDebtCurrent",),
              ("OtherLongTermDebtCurrent",), ("LoansPayableCurrent", "LoansPayableToBankCurrent"),
              ("SubordinatedDebtCurrent",)]
KINDS = [("SeniorNotes",), ("UnsecuredDebt",), ("SecuredDebt",), ("SubordinatedDebt",), ("JuniorSubordinatedNotes",),
         ("ConvertibleNotesPayable", "ConvertibleDebt"), ("OtherNotesPayable",), ("LoansPayable", "LoansPayableToBank"),
         ("LineOfCredit",), ("CommercialPaper",), ("AdvancesFromFederalHomeLoanBanks",), ("MediumTermNotes",),
         ("OtherLongTermDebt",), ("NonRecourseDebt",)]
OTHER_DEBT = ["LongTermDebt", "LongTermDebtNoncurrent", "ShortTermBorrowings", "DebtLongtermAndShorttermCombinedAmount",
              "DebtInstrumentCarryingAmount", "DebtAndCapitalLeaseObligations",
              "LongTermDebtAndCapitalLeaseObligations",
              "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
              "NotesPayable", "NotesAndLoansPayable", "BorrowedFunds"]

INTEREST = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense",
            "InterestExpenseOperating", "InterestPaidNet", "InterestPaid"]
BANK_SIGNS = ("NoninterestIncome", "InterestExpenseDeposits")
HIDDEN_DEBT = {"BRK.B", "LEN"}      # found by eye: they show debt only by line of business, and little interest

NAMES = {"Assets", *PROFIT, *REVENUE, *BANK_REVENUE, *SOON, *OTHER_DEBT, *INTEREST, *BANK_SIGNS,
         *(name for kinds in (LONG_KINDS, SOON_KINDS, KINDS) for group in kinds for name in group)}


# From one report to one figure

def newest_year(report: dict, names) -> list[tuple]:
    """(the year's last day, name, that year, the year before or None) for each of these names that has the report's
    newest year."""
    end = max((day for name in names for day in report.get(name, ())), default=None)

    def before(name):
        return next((amount for day, amount in report[name].items() if abs(end - YEAR - day) <= 20), None)

    return [(end, name, report[name][end], before(name)) for name in names if end in report.get(name, ())]


def with_both(found: list[tuple]) -> tuple | None:
    """The first name with both years, otherwise the first one."""
    return next((f for f in found if f[3] is not None), found[0] if found else None)


def big_ones(found: list[tuple]) -> list[tuple]:
    """Those with at least half of the largest amount (in third place): a smaller one is only a part of the total."""
    largest = max((f[2] for f in found), default=0)
    return [f for f in found if f[2] >= largest - abs(largest) / 2]


def profit_of(report: dict) -> tuple | None:
    """(the year's last day, name, net income, the year before's) in a yearly report {name: {last day: amount}}."""
    return with_both(newest_year(report, PROFIT))


def revenue_of(report: dict) -> tuple | None:
    """(the year's last day, name, revenue, the year before's) in a yearly report {name: {last day: amount}}."""
    interest, other = (report.get(name, {}) for name in BANK_REVENUE)
    if interest.keys() & other.keys():
        report = {**report, "+".join(BANK_REVENUE): {e: interest[e] + other[e] for e in interest.keys() & other.keys()}}
    return with_both(big_ones(newest_year(report, [n for n in REVENUE if n != WITH_TAX or WITHOUT_TAX not in report])))


def debt_of(sheet: dict) -> tuple[float | None, str]:
    """Long-term debt with the part due soon on a balance sheet {name: amount}, and how it was found; None if there is
    no name for it."""
    def one(*names):
        return next((sheet[name] for name in names if name in sheet), None)

    def add(kinds):
        found = [[sheet[name] for name in same if name in sheet] for same in kinds]
        return sum(max(amounts) for amounts in found if amounts) if any(found) else None

    def larger(*amounts):
        return max((a for a in amounts if a is not None), default=None)

    soon, together = one(*SOON), one("DebtLongtermAndShorttermCombinedAmount")
    whole, long = one("LongTermDebt"), one("LongTermDebtNoncurrent")
    if long is not None:
        short = one("ShortTermBorrowings") if soon is None and whole is None else None
        long += soon or short or 0
    if whole is not None and soon:                      # some use this name for the long part only: another total tells
        if any(t and abs(t - whole - soon) <= 0.03 * t for t in (together, one("DebtInstrumentCarryingAmount"))):
            whole += soon
    leased, by_kind, kinds_soon = one("LongTermDebtAndCapitalLeaseObligations"), add(LONG_KINDS), add(SOON_KINDS)
    if leased is not None:
        leased += one("LongTermDebtAndCapitalLeaseObligationsCurrent", "LongTermDebtCurrent", "DebtCurrent") or 0
    if by_kind is not None or kinds_soon is not None:
        by_kind = (by_kind or 0) + (kinds_soon if kinds_soon is not None else soon or 0)
    ways = {"total": larger(whole, long),
            "with leases": larger(one("DebtAndCapitalLeaseObligations"), leased,
                                  one("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities")),
            "long and short": together,
            "notes": one("NotesPayable", "NotesAndLoansPayable"),
            "long by kind": by_kind,
            "by kind": add(KINDS),
            "borrowed": one("BorrowedFunds")}
    found = big_ones([(None, way, max(amount, 0.0)) for way, amount in ways.items() if amount is not None])
    return (found[0][2], found[0][1]) if found else (None, "")


# From all reports of a company to its inputs, day by day

@functools.lru_cache(maxsize=None)
def number(day: str) -> int:
    return date.fromisoformat(day).toordinal()


def filed_rows(cik: int, start: str, end: str) -> list[tuple]:
    """A registrant's figures under our names, in dollars, from the reports it filed from start to the day before end:
    (filed, report number, form, name, first day or None, last day, amount)."""
    facts = (sec.figures(cik) or {}).get("facts", {}).get("us-gaap", {})
    return [(row["filed"], row["accn"], row["form"], name, row.get("start"), row["end"], row["val"])
            for name in NAMES & facts.keys() for row in facts[name]["units"].get("USD", [])
            if row.get("form") in sec.YEARLY | sec.QUARTERLY
            and start <= row["filed"] < end and row["end"] <= row["filed"]]


def history(rows: list[tuple], hidden: bool = False) -> pd.DataFrame:
    """One row for each day a company filed a report: the five inputs as known from then on, and their sources."""
    sheets, first = defaultdict(dict), {}               # {day: {name: amount}}; when each period was first filed
    profits, revenues, interest, banks = {}, {}, {}, set()      # all by the last day of the year
    out = []
    in_order = sorted(rows, key=lambda r: (r[0], r[1], r[3], r[5], r[4] or ""))
    for filed, todays in groupby(in_order, key=lambda r: r[0]):
        reports = defaultdict(lambda: defaultdict(dict))
        for _, report, form, name, start, end, amount in todays:
            if start is None:
                sheets[number(end)][name] = amount
                if name == "Assets":
                    first.setdefault(("sheet", number(end)), filed)
            elif form in sec.YEARLY and 350 <= number(end) - number(start) <= 380:
                reports[report][name][number(end)] = amount
        for code, report in reports.items():
            for what, rule, known in (("profit", profit_of, profits), ("revenue", revenue_of, revenues)):
                found = rule(report)
                if found:
                    end, name, now, before = found
                    first.setdefault((what, end), filed)
                    if before is not None or end not in known or known[end][2] is None:
                        known[end] = (name, now, before, code)
            paid = [report[name] for name in INTEREST if name in report]
            interest |= {end: max(p[end] for p in paid if end in p) for end in {end for p in paid for end in p}}
            banks |= {end for name in BANK_SIGNS for end in report.get(name, {})}
        out.append({"filed": filed} | inputs_now(sheets, first, profits, revenues, interest, banks, hidden))
    return pd.DataFrame(out)


def inputs_now(sheets, first, profits, revenues, interest, banks, hidden) -> dict:
    """The five inputs from everything filed so far."""
    dated = sorted(day for day in sheets if sheets[day].get("Assets", 0) >= SHELL)

    def assets_on(day):
        near = min(dated, key=lambda e: abs(e - day), default=np.inf)
        return sheets[near]["Assets"] if abs(near - day) <= 10 else None

    row = {}
    if profits:
        end = max(profits)
        name, now, before, code = profits[end]
        assets, a_year_before = assets_on(end), assets_on(end - YEAR)
        row |= {"profit_filed": first["profit", end], "report": code, "year_end": date.fromordinal(end).isoformat(),
                "net_income": now, "net_income_name": name, "year_assets": assets}
        if assets:
            row["profit"] = now / assets
            if a_year_before:
                row["asset_growth"] = assets / a_year_before - 1
                if before is not None:
                    row["profit_change"] = now / assets - before / a_year_before
    if revenues:
        end = max(revenues)
        name, now, before, _ = revenues[end]
        row |= {"revenue_filed": first["revenue", end], "revenue": now, "revenue_name": name}
        if before is not None and before > 0:
            row["revenue_growth"] = now / before - 1
    if dated:
        end, assets = dated[-1], sheets[dated[-1]]["Assets"]
        amount, way = debt_of(sheets[end])
        if amount is None:
            old = [(debt_of(sheets[day])[0], sheets[day]["Assets"]) for day in reversed(dated[-5:-1])]
            share = next((a / b for a, b in old if a is not None), 0.0)
        else:
            share = amount / assets
        year = max(profits, default=0)
        burden = interest.get(year, 0) / (assets_on(year) or np.inf)
        if hidden or share > 5 or (year not in banks and burden > max(0.2 * share, 0.0025)):
            share, way = None, "unknown"
        row |= {"sheet_filed": first["sheet", end], "sheet_end": date.fromordinal(end).isoformat(), "assets": assets,
                "long_term_debt": amount, "debt_found": way, "debt": share}
    return row


COLUMNS = ["company_id", "filed", *INPUTS, "year_end", "report", "net_income", "net_income_name", "year_assets",
           "revenue", "revenue_name", "sheet_end", "assets", "long_term_debt", "debt_found",
           "profit_filed", "revenue_filed", "sheet_filed"]


def build() -> pd.DataFrame:
    """The history of every company in reference/sec_registrants.csv, over all its registrants."""
    out = []
    for cid, registrants in sec.load_table().groupby("company_id"):
        rows = [row for r in registrants.itertuples()
                for row in filed_rows(r.cik, r.start.date().isoformat(), r.end.date().isoformat())]
        if rows:
            out.append(history(rows, cid in HIDDEN_DEBT).assign(company_id=cid))
    return pd.concat(out).reindex(columns=COLUMNS)


# What the models use

def load(final: bool = False) -> pd.DataFrame:
    """The saved history, without the reports filed from HOLDOUT_START on unless final=True."""
    days = ["filed", "year_end", "sheet_end", "profit_filed", "revenue_filed", "sheet_filed"]
    table = pd.read_csv(FILE, parse_dates=days, keep_default_na=False, na_values=[""])
    return table if final else table[table["filed"] < C.HOLDOUT_START]


def inputs(decisions, columns, final: bool = False) -> dict[str, pd.DataFrame]:
    """The five inputs as known on each decision day, for features.Features(extra=...): {input: days x companies}."""
    asked = pd.MultiIndex.from_product([pd.DatetimeIndex(decisions), columns], names=["day", "company_id"])
    asked = asked.to_frame(index=False).astype({"day": "datetime64[ns]"})
    table = load(final).astype({"filed": "datetime64[ns]"}).sort_values("filed", kind="stable")
    known = pd.merge_asof(asked, table, left_on="day", right_on="filed", by="company_id")
    oldest = known["day"] - pd.DateOffset(months=sec.MONTHS)
    return {name: known[name].where(known[FILED[name]] >= oldest).set_axis(pd.MultiIndex.from_frame(asked))
            .unstack("company_id").reindex(index=pd.DatetimeIndex(decisions), columns=columns) for name in INPUTS}


# Checks

def coverage() -> pd.DataFrame:
    """By year: the share of company-months (an index member with a price on a decision day) that have each input."""
    prices, members, _, _ = B.load_members()
    decisions = WF.decision_days(prices.index, str(sec.FIRST_DAY.date()))
    allowed = WF.eligible(prices, members, decisions)
    known = {name: table.notna() & allowed for name, table in inputs(decisions, prices.columns).items()}
    known["all five"] = functools.reduce(lambda a, b: a & b, known.values())
    months = allowed.groupby(allowed.index.year).sum().sum(axis=1)
    shares = {name: table.groupby(table.index.year).sum().sum(axis=1) / months for name, table in known.items()}
    return pd.DataFrame({"company_months": months, **shares}).rename_axis("year")


def yearly_reports(first: int = 2012, last: int = 2023) -> pd.DataFrame:
    """The yearly reports filed while their company was in the index, if all four figures were known that same day."""
    table = load(final=True)
    table = table[(table["filed"] == table["profit_filed"]) & (table["filed"] == table["revenue_filed"])
                  & (table["filed"] == table["sheet_filed"]) & table["debt"].notna() & table["year_assets"].notna()
                  & table["filed"].dt.year.between(first, last)]
    periods = U.load_symbols()[["company_id", "start", "end"]].fillna({"end": sec.LAST_DAY})
    table = table.merge(periods, on="company_id")
    table = table[(table["start"] <= table["filed"]) & (table["filed"] < table["end"])]
    return table.sort_values(["company_id", "filed"]).reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Company financials from the reports filed with the SEC")
    parser.add_argument("--sample", type=int, metavar="N", 
                        help="draw N yearly reports to hold against the printed ones")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.sample:
        reports = yearly_reports()
        drawn = np.random.default_rng(args.seed).choice(len(reports), args.sample, replace=False)
        reports["long_term_debt"] = reports["debt"] * reports["assets"]     # zero or the last share, if none is named
        shown = ["company_id", "year_end", "report", "revenue", "net_income", "assets", "long_term_debt"]
        print(reports.loc[sorted(drawn), shown].to_string())
        return
    table = build()
    table.to_csv(FILE, index=False, lineterminator="\n")
    print(f"{FILE.relative_to(C.ROOT)}: {table['company_id'].nunique()} companies, {len(table):,} days with a report")
    shares = coverage()
    print("\nCompany-months with each input:\n")
    percent = {name: "{:.1%}".format for name in shares.columns[1:]}
    print(shares.to_string(formatters={"company_months": "{:,}".format} | percent))
    low = shares.index[(shares.index >= 2012) & (shares["all five"] < ENOUGH)]
    print(f"\nEvery year from 2012 on has all five on at least {ENOUGH:.0%}" if not len(low) else
          f"\nSTOP: fewer than {ENOUGH:.0%} have all five in {', '.join(map(str, low))}")


if __name__ == "__main__":
    main()
