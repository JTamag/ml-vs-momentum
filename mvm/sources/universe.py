"""S&P 500 membership by company: who was in the index on each date?

Membership comes from fja05680/sp500 (MIT licence), copied into reference/ at
MEMBERSHIP_COMMIT. Prices are stored by company, not by ticker, so a company keeps
one company_id across renames, and an old ticker that now belongs to someone else
gets an id of its own.

reference/symbols.csv has one row per company and membership period. build_symbols()
makes it from the membership files plus the hand decisions below; it was then
checked by hand. Its source and source_symbol columns record where each company's
prices came from (filled in by data.py once a download has been checked).

Run: python -m mvm.sources.universe   rebuild reference/symbols.csv, keeping its source columns
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mvm import config as C

MEMBERSHIP_COMMIT = "f4ded53582bf937f7c002fb0f27640603f8c841e"
REF_DIR = C.ROOT / "reference"
INTERVALS_FILE = REF_DIR / "sp500_intervals.csv"
CHANGES_FILE = REF_DIR / "sp500_changes.csv"
SYMBOLS_FILE = REF_DIR / "symbols.csv"

# Periods that ended before this date are left out: the first decision is in January 2008.
MEMBERS_FROM = pd.Timestamp("2008-01-01")
COLUMNS = ["company_id", "name", "index_ticker", "start_date", "end_date", "source", "source_symbol", "note"]

# ---------------------------------------------------------------------------------
# Hand decisions. Each was checked against the membership files and company history.
# ---------------------------------------------------------------------------------

# 32 tickers appear in more than one index period since 2008. For these, the same
# company left and came back, so their periods share one company_id. The others are
# different companies that held the same ticker: AGN (Allergan Inc., then Allergan plc),
# CEG (Constellation Energy Group, then the 2022 spin-off), DD (old DuPont, then
# DowDuPont renamed), DELL (Dell Inc., then Dell Technologies), DOW (Dow Chemical, then
# Dow Inc.), GAS (Nicor, then AGL Resources), GM (old GM, then the post-2009 GM), MNST
# (Monster Worldwide, then Monster Beverage), Q (Qwest, Quintiles IMS, Qnity), SNDK
# (old SanDisk, then the 2025 Sandisk), TT (old Trane, then Trane Technologies) and WM
# (Washington Mutual, then Waste Management).
SAME_COMPANY_RETURNED = {
    "ACE", "AMD", "BMS", "CBE", "CIEN", "COV", "EQT", "ESV", "FSLR", "GGP",
    "ILMN", "IR", "JBL", "NE", "PCG", "RIG", "TEL", "TER", "TYC",
}

# Some renames move a ticker to another company while the ticker stays in the index,
# so the membership file shows one unbroken period for two companies (for example CB:
# Chubb Corporation until ACE bought it and took the name). build_symbols() finds these
# and splits the period on the rename date. CMCSK is the exception: its shares were
# converted into the existing CMCSA line, which stays one company.
NO_SPLIT = {("CMCSA", "2015-12-14")}

# Renames in the file that were really one company buying another, so the new ticker
# is a different stock with a different price. These are kept as separate companies.
NO_LINK = {
    ("BMS", "AMCR", "2019-06-11"),   # Amcor bought Bemis
    ("MWV", "WRK", "2015-07-02"),    # MeadWestvaco and RockTenn merged into a new WestRock
    ("WRK", "SW", "2024-07-08"),     # Smurfit Kappa and WestRock merged into Smurfit Westrock
}

# Names for the earlier part of a split period (the file only gives the latest name).
SPLIT_NAMES = {
    ("CB", "2016-01-15"): ("Chubb Corporation", "Chubb Limited (ACE renamed)"),
    ("JCI", "2016-09-06"): ("Johnson Controls Inc.", "Johnson Controls International (Tyco renamed)"),
    ("UA", "2016-12-07"): ("Under Armour (Class A)", "Under Armour (Class C)"),
    ("GOOG", "2014-04-03"): ("Google (Class A)", "Google (Class C)"),
    ("IR", "2020-03-03"): ("Ingersoll-Rand plc", "Ingersoll Rand Inc. (formerly Gardner Denver)"),
    ("NWSA", "2013-07-01"): ("News Corporation (old)", "News Corp (2013 spin-off)"),
    ("FOXA", "2019-03-19"): ("Twenty-First Century Fox", "Fox Corporation"),
    ("FOX", "2019-03-19"): ("Twenty-First Century Fox (Class B)", "Fox Corporation (Class B)"),
}

# Why a company left, where the changes file has no removal row for its last period
# (two acquired companies whose ticker passed to the buyer) or calls it a rename (NO_LINK).
EXIT_OVERRIDES = {
    "CB-201601": "acquired", "JCI-201609": "acquired",
    "BMS-201906": "acquired", "MWV-201507": "acquired", "WRK-202407": "acquired",
}


# Loading

def read_reference(path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def load_symbols(path=None) -> pd.DataFrame:
    df = read_reference(path or SYMBOLS_FILE)
    df["start"] = pd.to_datetime(df["start_date"])
    df["end"] = pd.to_datetime(df["end_date"].replace("", None))  # NaT: still a member
    return df


# Building symbols.csv

def _periods(intervals: pd.DataFrame) -> pd.DataFrame:
    iv = intervals.copy()
    iv["start"] = pd.to_datetime(iv["start_date"])
    iv["end"] = pd.to_datetime(iv["end_date"].replace("", None))
    iv = iv[iv["end"].isna() | (iv["end"] > MEMBERS_FROM)]
    return iv[["ticker", "company", "start", "end"]].reset_index(drop=True)


def _covers(iv, ticker, day) -> pd.Series:
    return (iv["ticker"] == ticker) & (iv["start"] < day) & (iv["end"].isna() | (iv["end"] > day))


def find_splits(intervals: pd.DataFrame, changes: pd.DataFrame) -> list[tuple[str, str]]:
    """Ticker periods that run straight through a rename, so two companies share them."""
    iv = _periods(intervals)
    ren = changes[(changes["reason"] == "rename") & (changes["date"] >= str(MEMBERS_FROM.date()))]
    splits = set()
    for _, r in ren.iterrows():
        day = pd.Timestamp(r["date"])
        # add B renamed from A: A's period should end here; remove A renamed to B: B's should start here
        other = r["related"]
        if (other, r["date"]) in NO_SPLIT:
            continue
        if _covers(iv, other, day).any():
            splits.add((other, r["date"]))
    return sorted(splits)


def _apply_splits(iv: pd.DataFrame, splits) -> pd.DataFrame:
    rows = []
    for _, r in iv.iterrows():
        cuts = sorted(pd.Timestamp(d) for t, d in splits if t == r["ticker"]
                      and r["start"] < pd.Timestamp(d) and (pd.isna(r["end"]) or pd.Timestamp(d) < r["end"]))
        bounds = [r["start"], *cuts, r["end"]]
        for i in range(len(bounds) - 1):
            name = r["company"]
            if cuts:
                key = (r["ticker"], str((cuts[i - 1] if i else cuts[0]).date()))
                names = SPLIT_NAMES.get(key)
                if names:
                    name = names[0] if i == 0 else names[1]
            rows.append({"ticker": r["ticker"], "company": name, "start": bounds[i], "end": bounds[i + 1]})
    return pd.DataFrame(rows)


def build_symbols(intervals: pd.DataFrame, changes: pd.DataFrame, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per company and membership period, with a company_id that survives renames."""
    iv = _apply_splits(_periods(intervals), find_splits(intervals, changes))
    iv = iv.sort_values(["start", "ticker"]).reset_index(drop=True)
    parent = list(range(len(iv)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j):
        parent[find(i)] = find(j)

    # Renames: the old ticker's period ends on the day the new ticker's period starts.
    ren = changes[changes["reason"] == "rename"]
    for _, r in ren.iterrows():
        day = pd.Timestamp(r["date"])
        old_t, new_t = (r["ticker"], r["related"]) if r["action"] == "remove" else (r["related"], r["ticker"])
        if (old_t, new_t, r["date"]) in NO_LINK:
            continue
        old = iv.index[(iv["ticker"] == old_t) & (iv["end"] == day)]
        new = iv.index[(iv["ticker"] == new_t) & (iv["start"] == day)]
        if len(old) == 1 and len(new) == 1:
            link(old[0], new[0])

    # The same company left and came back (a gap between its periods).
    for ticker in SAME_COMPANY_RETURNED:
        idx = iv.index[iv["ticker"] == ticker].tolist()
        for a, b in zip(idx, idx[1:]):
            if pd.notna(iv.at[a, "end"]) and iv.at[a, "end"] < iv.at[b, "start"]:
                link(a, b)

    iv["group"] = [find(i) for i in range(len(iv))]
    ids = {}
    for g, rows in iv.groupby("group"):
        open_end = pd.Timestamp("2200-01-01").as_unit(rows["end"].dt.unit)
        last = rows.assign(_e=rows["end"].fillna(open_end)).sort_values(["_e", "start"]).iloc[-1]
        ids[g] = last["ticker"] if pd.isna(last["end"]) else f"{last['ticker']}-{last['end']:%Y%m}"
    iv["company_id"] = iv["group"].map(ids)
    dupes = iv.groupby("company_id")["group"].nunique()
    assert (dupes == 1).all(), f"company_id used by two companies: {list(dupes[dupes > 1].index)}"

    out = pd.DataFrame({
        "company_id": iv["company_id"],
        "name": iv["company"],
        "index_ticker": iv["ticker"],
        "start_date": iv["start"].dt.strftime("%Y-%m-%d"),
        "end_date": iv["end"].dt.strftime("%Y-%m-%d").fillna(""),
        "source": "",
        "source_symbol": "",
        "note": "",
    }).sort_values(["company_id", "start_date"]).reset_index(drop=True)

    if existing is not None and len(existing):
        keep = existing.set_index(["company_id", "index_ticker", "start_date"])[["source", "source_symbol", "note"]]
        key = pd.MultiIndex.from_frame(out[["company_id", "index_ticker", "start_date"]])
        found = key.isin(keep.index)
        for col in ["source", "source_symbol", "note"]:
            out.loc[found, col] = keep.loc[key[found], col].values
    return out[COLUMNS]


# Questions about membership

def membership(dates: pd.DatetimeIndex, symbols: pd.DataFrame | None = None) -> pd.DataFrame:
    """True where a company was in the index at the close of that day (start <= day < end)."""
    symbols = load_symbols() if symbols is None else symbols
    dates = pd.DatetimeIndex(dates)
    out = {}
    for cid, rows in symbols.groupby("company_id", sort=True):
        m = np.zeros(len(dates), dtype=bool)
        for start, end in zip(rows["start"], rows["end"]):
            m |= (dates >= start) & ((dates < end) if pd.notna(end) else True)
        out[cid] = m
    return pd.DataFrame(out, index=dates)


def members_on(day, symbols: pd.DataFrame | None = None) -> list[str]:
    symbols = load_symbols() if symbols is None else symbols
    day = pd.Timestamp(day)
    inside = (symbols["start"] <= day) & (symbols["end"].isna() | (day < symbols["end"]))
    return sorted(symbols.loc[inside, "company_id"].unique())


def exit_reasons(symbols: pd.DataFrame | None = None, changes: pd.DataFrame | None = None) -> dict[str, str]:
    """Why each company left the index ('' if it is still a member)."""
    symbols = load_symbols() if symbols is None else symbols
    changes = read_reference(CHANGES_FILE) if changes is None else changes
    removed = changes[changes["action"] == "remove"].set_index(["ticker", "date"])["reason"]
    out = {}
    for cid, rows in symbols.groupby("company_id"):
        last = rows.sort_values("start").iloc[-1]
        if last["end_date"] == "":
            out[cid] = ""
        elif cid in EXIT_OVERRIDES:
            out[cid] = EXIT_OVERRIDES[cid]
        else:
            out[cid] = removed.get((last["index_ticker"], last["end_date"]), "unknown")
    return out


def main() -> None:
    existing = read_reference(SYMBOLS_FILE) if SYMBOLS_FILE.exists() else None
    out = build_symbols(read_reference(INTERVALS_FILE), read_reference(CHANGES_FILE), existing)
    out.to_csv(SYMBOLS_FILE, index=False)
    print(f"{SYMBOLS_FILE.relative_to(C.ROOT)}: {out['company_id'].nunique()} companies, {len(out)} periods")


if __name__ == "__main__":
    main()
