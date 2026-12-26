"""Prices: the 40-stock file used so far, and S&P 500 member prices stored by company.

get_prices()     adjusted closes for the 40 hand-picked stocks plus SPY (data/prices.csv)
load_panel()     adjusted close, dollar volume and membership for every S&P 500 member
daily_cash()     what cash paid each day, which the Sharpe ratio subtracts

Run:
    python -m mvm.sources.data              download member prices, one file per company in data/prices/
    python -m mvm.sources.data --no-wait    stop at the first rate limit instead of waiting it out
    python -m mvm.sources.data --only ID..  download (again) only these company_ids
    python -m mvm.sources.data --record     write each company's source into reference/symbols.csv
    python -m mvm.sources.data --check-wiki 20   compare 20 WIKI-priced companies with Tiingo
    python -m mvm.sources.data --check-days      settle days where our prices and WIKI disagree (majority of three)
    python -m mvm.sources.data --check-moves 0.25  list Yahoo moves above 25% in 2018-2023 that Tiingo disputes
    python -m mvm.sources.data --keys       show which API key names are set (never their values)

Everything returned stops before HOLDOUT_START unless final=True. API keys are read from
.env and sent only in request headers. Price files stay in data/, which git ignores,
because Tiingo's data may not be shared.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.config import BENCHMARK, DATA_DIR, HOLDOUT_START, START, UNIVERSE
from mvm.sources import universe as U

CACHE = DATA_DIR / "prices.csv"

PRICES_DIR = DATA_DIR / "prices"
RAW_DIR = DATA_DIR / "raw"                      # every reply as received, so nothing is fetched twice
PROGRESS_FILE = DATA_DIR / "download_progress.json"
DIRECTORY_FILE = RAW_DIR / "tiingo_directory.json"

DOWNLOAD_START = pd.Timestamp("2006-12-01")     # 13 months before the first decision
WIKI_END = pd.Timestamp("2018-03-27")           # the WIKI table stops here
BENCHMARK_SYMBOLS = ["SPY", "RSP"]
PRICE_COLUMNS = ["date", "adj_close", "close", "volume", "dollar_volume", "source"]
KEY_NAMES = ("TIINGO_API_KEY", "NASDAQ_DATA_LINK_API_KEY")

TIINGO_PER_HOUR = 45                            # Tiingo allows 50; the plan says at most 45
TIINGO_PER_DAY = 950                            # Tiingo allows 1,000
TIINGO_SYMBOLS_PER_MONTH = 470                  # Tiingo allows 500 different symbols a month
AGREE_WITHIN = 0.001                            # 0.1 percentage points of daily return
AGREE_SHARE = 0.99                              # the plan's rule, over the whole overlap
ONE_BAD_PRICE = 2                               # one wrong price spoils two returns: always allowed
SAME_COMPANY_SHARE = 0.90                       # below this on one old ticker: another company's prices
MIN_SHARED_RETURNS = 20                         # fewer than this is too little to compare
EDGE_GAP_DAYS = 10                              # look for a second source only past this many missing days

# Symbols to try first, from the plan. Each must still pass every check.
HINTS = {
    "GPS-202202": [("yahoo", "GAP")], "WLTW-202201": [("yahoo", "WTW")], "HFC-202106": [("yahoo", "DINO")],
    "ADS-202006": [("yahoo", "BFH")], "ESV-201603": [("tiingo", "VAL")], "SAI-201309": [("yahoo", "LDOS")],
    "FII-201301": [("yahoo", "FHI")], "DISCA-202204": [("yahoo", "WBD"), ("tiingo", "WBD")],
    "SIVB-202303": [("tiingo", "SIVBQ")], "FRC-202305": [("tiingo", "FRCB")], "WIN-201504": [("tiingo", "WINMQ")],
    "NE-201507": [("tiingo", "NEBLQ")], "ENDP-201703": [("tiingo", "ENDPQ")], "MNK-201707": [("tiingo", "MNKKQ")],
    "DF-201305": [("tiingo", "DFODQ")], "BIG-201302": [("tiingo", "BIGGQ")], "SHLD-201209": [("tiingo", "SHLDQ")],
    "UAA-202206": [("yahoo", "UAA")], "TFCFA-201903": [("tiingo", "TFCFA")], "TFCF-201903": [("tiingo", "TFCF")],
    "MON-201806": [("tiingo", "US000000000296")], "CA-201811": [("tiingo", "US000000000517")],
    "CSRA-201804": [("tiingo", "US000000035002")], "WRK-202407": [("tiingo", "US000000010670")],
    "BBBY-201707": [("tiingo", "US000000000258")],
    "PCP-201602": [("wiki", "PCP")], "BRCM-201602": [("wiki", "BRCM")], "DTV-201507": [("wiki", "DTV")],
    "SNDK-201605": [("wiki", "SNDK")],
    # found by hand after the first download (see WRONG_SERIES)
    "PCS-201305": [("yahoo", "TMUS")],                # MetroPCS took T-Mobile's name and ticker in 2013
    # kept trading after leaving, under a new ticker or name
    "FNM-200809": [("yahoo", "FNMA"), ("tiingo", "US000000009691")],    # Fannie Mae, off-exchange
    "FRE-200809": [("yahoo", "FMCC"), ("tiingo", "US000000001726")],    # Freddie Mac, off-exchange
    "GM-200906": [("tiingo", "US000000095966"), ("tiingo", "US000000012636")],   # Motors Liquidation
    "LEH-200809": [("tiingo", "US000000086472")],     # LEHMQ
    "CC-200803": [("tiingo", "US000000057101")],      # CCTYQ
    "WM-200809": [("tiingo", "US000000041533")],      # WAMUQ
    "DYN-200912": [("tiingo", "US000000000114")],     # DYNIQ
    "SLE-201206": [("wiki", "HSH"), ("tiingo", "US000000001930")],      # Sara Lee became Hillshire Brands
    "LIZ-200812": [("wiki", "KATE"), ("tiingo", "US000000008983")],     # Liz Claiborne became Kate Spade
    "WFR-201112": [("wiki", "SUNE"), ("tiingo", "US000000051165"), ("tiingo", "US000000002709")],  # MEMC became SunEdison
    "WFT-200902": [("tiingo", "US000000002975")],     # Weatherford, WFTIQ
    # Tiingo records the name match missed
    "BSC-200806": [("tiingo", "US000000077435")], "BUD-200811": [("tiingo", "US000000069247")],
    "ABI-200811": [("tiingo", "US000000012352")], "CEG-201203": [("tiingo", "US000000012475")],
    "Q-201104": [("tiingo", "US000000012912")],
}

# Series that hold another company's prices, found by hand. Each source files these under
# the company that uses the ticker later, so the identity check compares with the wrong
# company. They are never used for the company named, and WIKI's are not used to check it.
WRONG_SERIES = {
    "UAA-202206": {("wiki", "UA")},                        # WIKI's UA is the class C shares
    # Watson/Actavis, AGN from 2015. Tiingo's "Allergan Inc" record holds Actavis's prices too
    "AGN-201503": {("yahoo", "AGN"), ("tiingo", "AGN"), ("wiki", "AGN"), ("tiingo", "US000000000360")},
    # Tyco, JCI from 2016. Tiingo's Johnson Controls record holds Tyco's prices too
    "JCI-201609": {("yahoo", "JCI"), ("tiingo", "JCI"), ("wiki", "JCI"), ("tiingo", "US000000000566")},
    "TT-200806": {("yahoo", "TT"), ("tiingo", "TT"), ("wiki", "TT")},       # Ingersoll-Rand, TT from 2020
    "WM-200809": {("yahoo", "WM"), ("tiingo", "WM"), ("wiki", "WM")},       # Waste Management
}


def wiki_not_for(cid: str) -> set[str]:
    """WIKI tickers that hold another company's prices for this company."""
    return {sym for src, sym in WRONG_SERIES.get(cid, ()) if src == "wiki"}


# Companies whose prices end on their last day in the index: the next day is another security.
END_AT_EXIT = {
    "SLE-201206": "split into Hillshire Brands and D.E Master Blenders the day it left",
}

# Disputed days: our daily return and WIKI's differ by more than DISPUTE_GAP. A third source
# decides by siding with one of them (within THIRD_AGREES). Mostly spin-offs a source did not
# adjust for: Danaher's +61% on the day Fortive was spun off, for example.
DISPUTE_GAP = 0.10
THIRD_AGREES = 0.01
# Days the three sources could not settle, decided by hand from each source's adjusted and
# unadjusted prices: (company_id, date) -> "keep" (our return), a (source, symbol) whose return
# that day is used, or a return. Sources are named rather than copied, so that no Tiingo
# figure is published in the repo.
DAY_DECISIONS: dict[tuple[str, str], str | tuple[str, str] | float] = {
    # Lamb Weston spin-off: Yahoo and Tiingo both adjust it; WIKI's -28% is the unadjusted price
    ("CAG-202606", "2016-11-10"): "keep",
    # merger with a share consolidation: WIKI's +210% is the unadjusted price
    ("EVHC-201810", "2016-12-02"): "keep",
    # Motorola Mobility spin-off and 1-for-7 reverse split: Yahoo and Tiingo adjust both, WIKI only the split
    ("MSI", "2011-01-04"): "keep",
    # Varex spin-off: WIKI's -12.5% is the unadjusted price
    ("VAR-202104", "2017-01-30"): "keep",
    # Tiingo adjusts the special dividend twice: here, and on its real ex-date, 19 December (both sources)
    ("TSS-201909", "2007-12-13"): ("wiki", "TSS"),
    # Conduent spin-off, 1 share for 5: the price fell 21% (WIKI, unadjusted); Tiingo adds Conduent
    # back at its price before the split; Yahoo over-adjusts (its unadjusted prices do not match)
    ("XRX-202103", "2017-01-03"): ("tiingo", "XRX"),
    # News Corp split: from 19 June to 1 July Tiingo prices the shares as they traded after the
    # split, so every day differs; WIKI's returns for the whole window (its total is the same)
    **{("TFCFA-201903", d): ("wiki", "FOXA") for d in
       ["2013-06-19", "2013-06-20", "2013-06-21", "2013-06-24", "2013-06-25",
        "2013-06-26", "2013-06-27", "2013-06-28", "2013-07-01"]},
    # Moves above 25% after WIKI's end with no third source (Tiingo has no matching series under
    # the index tickers). Yahoo's adjusted and unadjusted returns are the same, none reverses the
    # next day, and each matches the news of that day.
    # COVID crash and the rebound of 24 March 2020
    ("ADS-202006", "2020-03-16"): "keep",
    ("ADS-202006", "2020-03-18"): "keep",
    ("ADS-202006", "2020-03-24"): "keep",
    ("GPS-202202", "2020-03-24"): "keep",
    ("SKYD", "2020-03-24"): "keep",
    # refiners jumped on Pfizer's vaccine news
    ("HFC-202106", "2020-11-09"): "keep",
    # ViacomCBS: banks sold the holdings of Archegos, a fund that had collapsed
    ("SKYD", "2021-03-26"): "keep",
    # Paramount cut its dividend after a loss
    ("SKYD", "2023-05-04"): "keep",
}


class LimitReached(Exception):
    """A source said stop for now. Wait and resume; never record this as 'no data'."""

    def __init__(self, message: str, retry_after: float = 900):
        super().__init__(message)
        self.retry_after = retry_after


class SourceError(Exception):
    """A reply that was neither data, 'no data' nor a rate limit."""


class TiingoBudgetUsed(Exception):
    """This month's allowance of different Tiingo symbols is used up: skip Tiingo, come back next month."""


# The 40-stock file

def _before_holdout(prices: pd.DataFrame, final: bool) -> pd.DataFrame:
    """Drop every date from HOLDOUT_START on, unless this is a one-off final run, the replay, explain.py or
    report_days.py."""
    if final:
        return prices
    return prices.loc[prices.index < pd.Timestamp(HOLDOUT_START)]


def get_prices(refresh: bool = False, final: bool = False) -> pd.DataFrame:
    """Adjusted close prices, one column per ticker
    The first call downloads from Yahoo Finance and caches to data/prices.csv.
    Later calls read the cache. Pass refresh=True to re-download.
    The cache keeps every date, but only dates before HOLDOUT_START are returned
    unless final=True.
    """

    tickers = sorted(set(UNIVERSE + [BENCHMARK]))
    if CACHE.exists() and not refresh:
        return _before_holdout(pd.read_csv(CACHE, index_col=0, parse_dates=True), final)

    import yfinance as yf # imported here so the rest of the code works

    raw = yf.download(tickers,start = START, auto_adjust=True,progress=False)
    prices = raw["Close"]

    if isinstance(prices,pd.Series):
        prices = prices.to_frame(tickers[0])

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index().dropna(axis=1,how="all")

    failed = [t for t in tickers if t not in prices.columns]
    if failed:
        print(f"Warning: no data for {failed}")
    DATA_DIR.mkdir(exist_ok=True)
    prices.to_csv(CACHE)
    return _before_holdout(prices, final)


# Member prices: reading

def read_price_file(name: str) -> pd.DataFrame:
    df = pd.read_csv(PRICES_DIR / f"{name}.csv", parse_dates=["date"], index_col="date")
    return df


def benchmark_prices(name: str = "SPY", final: bool = False) -> pd.Series:
    """Adjusted closes of SPY or RSP from data/prices/, stopping before HOLDOUT_START unless final=True."""
    return _before_holdout(read_price_file(name)[["adj_close"]], final)["adj_close"]


FRENCH_FOLDER = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_URL = FRENCH_FOLDER + "6_Portfolios_ME_Prior_12_2_CSV.zip"
CASH_URL = FRENCH_FOLDER + "F-F_Research_Data_Factors_daily_CSV.zip"
CASH_NOTE = "daily returns minus cash (the RF column of Kenneth French's daily factors)"


def french_text(url: str) -> str:
    """The text of a zip file on Kenneth French's website, downloaded once into data/raw/french/."""
    import zipfile
    path = RAW_DIR / "french" / url.rsplit("/", 1)[-1]
    if not path.exists():
        import requests
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0 (research script)"})
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def parse_french(text: str, column: str = "BIG HiPRIOR") -> pd.Series:
    """One column of the first table ("Average Value Weighted Returns -- Monthly") of a
    Kenneth French portfolio file, as monthly returns in decimals (the file is in percent)."""
    lines = text.splitlines()
    title = next(i for i, line in enumerate(lines) if "Average Value Weighted Returns -- Monthly" in line)
    at = next(i for i in range(title + 1, len(lines)) if lines[i].strip())
    header = [h.strip() for h in lines[at].split(",")]
    col = header.index(column)
    out = {}
    for line in lines[at + 1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(header) or not (parts[0].isdigit() and len(parts[0]) == 6):
            break                                     # the table ends at the first other line
        value = float(parts[col])
        if value > -99.99:                            # -99.99 means missing
            out[pd.Period(f"{parts[0][:4]}-{parts[0][4:]}", "M")] = value / 100
    return pd.Series(out, name=column, dtype=float)


def french_momentum(final: bool = False, minus_losers: bool = False) -> pd.Series:
    """Monthly returns of Kenneth French's large-company, high-momentum portfolio (BIG HiPRIOR), stopping
    before HOLDOUT_START unless final=True. With minus_losers, minus the large companies with the lowest
    momentum (BIG LoPRIOR)."""
    text = french_text(FRENCH_URL)
    s = parse_french(text)
    if minus_losers:
        s = (s - parse_french(text, "BIG LoPRIOR")).dropna()
    return s if final else s[s.index < pd.Period(HOLDOUT_START, "M")]


def parse_french_daily(text: str) -> pd.DataFrame:
    """The first daily table of a Kenneth French file, one column per series, in decimals (the
    file is in percent, and -99.99 means missing)."""
    rows = [[v.strip() for v in line.split(",")] for line in text.splitlines()]
    is_day = [row[0].isdigit() and len(row[0]) == 8 for row in rows]
    first = is_day.index(True)                        # the line above it holds the column names
    end = next((i for i in range(first, len(rows)) if not is_day[i]), len(rows))
    table = pd.DataFrame(rows[first:end], columns=["day"] + rows[first - 1][1:]).set_index("day").astype(float)
    table.index = pd.to_datetime(table.index, format="%Y%m%d")
    return table.where(table > -99.99) / 100


def daily_cash(days: pd.DatetimeIndex) -> pd.Series:
    """What cash paid on each of the given days: the Treasury bill rate (RF) in Kenneth French's
    daily factors, which the file rounds to 0.01% a day. The file ends a month or two before
    today; later days get its last value. A missing day before that is an error."""
    rate = parse_french_daily(french_text(CASH_URL))["RF"]
    cash = rate.reindex(days).where(days <= rate.index[-1], rate.iloc[-1])
    if cash.isna().any():
        raise ValueError(f"no cash rate for {cash.index[cash.isna()][0].date()}")
    return cash


def load_panel(final: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Adjusted close, dollar volume and membership, one column per company_id, on SPY's dates."""
    symbols = U.load_symbols()
    ids = sorted(symbols["company_id"].unique())
    days = read_price_file("SPY").index
    adj, dv = {}, {}
    for cid in ids:
        if (PRICES_DIR / f"{cid}.csv").exists():
            df = read_price_file(cid)
            adj[cid], dv[cid] = df["adj_close"], df["dollar_volume"]
    adj = pd.DataFrame(adj, columns=ids, dtype=float).reindex(days)    # no file: a column of NaN
    dv = pd.DataFrame(dv, columns=ids, dtype=float).reindex(days)
    members = U.membership(days, symbols)[ids]
    return _before_holdout(adj, final), _before_holdout(dv, final), _before_holdout(members, final)


def price_dates() -> dict[str, pd.DatetimeIndex]:
    """The dates each company has a price on. Reads only the date column: no prices, no returns."""
    out = {}
    for f in sorted(PRICES_DIR.glob("*.csv")):
        out[f.stem] = pd.DatetimeIndex(pd.read_csv(f, usecols=["date"], parse_dates=["date"])["date"])
    return out


# Member prices: rules (no network)

def company_window(rows: pd.DataFrame, today: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """13 months before the company first joined to two months after it last left."""
    start = max(DOWNLOAD_START, rows["start"].min() - pd.DateOffset(months=13))
    end = today if rows["end"].isna().any() else rows["end"].max() + pd.DateOffset(months=2)
    return start, min(end, today)


def member_days(rows: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    inside = np.zeros(len(days), dtype=bool)
    for start, end in zip(rows["start"], rows["end"]):
        inside |= (days >= start) & ((days < end) if pd.notna(end) else True)
    return days[inside & (days >= DOWNLOAD_START)]


def check_series(index: pd.DatetimeIndex, rows: pd.DataFrame, days: pd.DatetimeIndex, reason: str) -> str:
    """The plan's rejection rules. Returns '' if the series is usable, else why not."""
    if len(index) == 0:
        return "nothing came back"
    member = member_days(rows, days)
    left = None if rows["end"].isna().any() else rows["end"].max()
    if left is not None and index.min() >= left:
        return f"starts {index.min().date()}, after it left the index"
    shared = member.intersection(index)
    need = min(250, len(member))
    if len(shared) < need:
        return f"shares only {len(shared)} of {len(member)} member days"
    if left is None or reason in ("acquired", "bankruptcy"):
        late = member[member > index.max()]
        if len(late) > 10:
            return f"ends {index.max().date()}, {len(late)} member days before the end"
    return ""


def agreement(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """Share of shared daily returns that agree within 0.1 points, and how many were compared."""
    common = a.index.intersection(b.index)
    if len(common) < 2:
        return float("nan"), 0
    ra = a.loc[common].pct_change().iloc[1:]
    rb = b.loc[common].pct_change().iloc[1:]
    return float(((ra - rb).abs() <= AGREE_WITHIN).mean()), len(ra)


def disagrees(share: float, n: int) -> bool:
    """The plan's overlap rule: fewer than 99% of shared returns agree within 0.1 points.

    On a short overlap (under 200 returns) a single wrong price in one source would break
    that rule on its own, so up to two disagreeing returns (one bad price) are allowed.
    """
    bad = round((1 - share) * n)
    return bad > max(ONE_BAD_PRICE, (1 - AGREE_SHARE) * n)


def splice(primary: pd.DataFrame, fill: pd.DataFrame) -> pd.DataFrame:
    """Add the fill's dates before and after the primary, scaled to meet it on a shared day."""
    shared = primary.index.intersection(fill.index)
    if len(shared) == 0:
        return primary
    parts = [primary]
    before = fill[fill.index < primary.index.min()].copy()
    if len(before):
        day = shared.min()
        before["adj_close"] *= primary.at[day, "adj_close"] / fill.at[day, "adj_close"]
        parts.insert(0, before)
    after = fill[fill.index > primary.index.max()].copy()
    if len(after):
        day = shared.max()
        after["adj_close"] *= primary.at[day, "adj_close"] / fill.at[day, "adj_close"]
        parts.append(after)
    return pd.concat(parts).sort_index()


def missing_edges(df: pd.DataFrame, member: pd.DatetimeIndex) -> int:
    """Member days before a series starts or after it ends."""
    return int(((member < df.index.min()) | (member > df.index.max())).sum())


def download_order(groups: dict, reasons: dict) -> list[str]:
    """Current members first, then former members of the test years (2013 on), then the rest.

    Tiingo's monthly budget is spent first where the plan's limit is strict (2% missing in
    test years); if it runs out, the gaps fall in 2008-2012, where the limit is 10%.
    """
    test_start = pd.Timestamp("2013-01-01")

    def rank(cid):
        if reasons[cid] == "":
            return 0
        return 1 if groups[cid]["end"].max() > test_start else 2

    return sorted(groups, key=lambda c: (rank(c), c))


def big_moves(df: pd.DataFrame, limit: float = 0.5) -> list[str]:
    """Daily moves above 50% before HOLDOUT_START, for a manual look: a missed split looks like one."""
    r = df.loc[df.index < pd.Timestamp(HOLDOUT_START), "adj_close"].pct_change()
    return [f"{d.date()} {v:+.0%}" for d, v in r[r.abs() > limit].items()]


def ticker_until(rows: pd.DataFrame, symbol: str) -> pd.Timestamp | None:
    """For a company's old ticker, the day it stopped using it; None for its latest ticker.

    After that day an old ticker is unused or belongs to someone else (Tiingo's DOW is now
    Dow Inc., not Dow Chemical), so only earlier dates are taken from it.
    """
    ordered = rows.sort_values("start")
    latest = ordered["index_ticker"].iloc[-1]
    plain = symbol.replace("-", ".")
    if plain == latest or plain not in set(ordered["index_ticker"]):
        return None
    return ordered.loc[ordered["index_ticker"] == plain, "end"].max()


def candidates(cid: str, rows: pd.DataFrame, pinned: tuple[str, str] | None) -> list[tuple[str, str]]:
    """Sources to try: Yahoo, then Tiingo, then WIKI, as the plan orders them.

    For a company that left the index before WIKI stopped (March 2018), WIKI holds its
    whole history, so WIKI is tried before Tiingo. That saves Tiingo's scarce requests
    (50 an hour, 500 symbols a month) for the companies only Tiingo can cover. Every
    series still has to pass the same rules, and a sample is compared with Tiingo afterwards.
    Series in WRONG_SERIES for this company are left out.
    """
    wrong = WRONG_SERIES.get(cid, set())
    if pinned:
        return [c for c in zip(pinned[0].split("+"), pinned[1].split("+")) if c not in wrong]
    ordered = rows.sort_values("start", ascending=False)
    tickers = list(dict.fromkeys(ordered["index_ticker"]))
    hints = HINTS.get(cid, [])
    yahoo = [("yahoo", tickers[0].replace(".", "-"))]
    tiingo = [("tiingo", t.replace(".", "-")) for t in tickers] + [("tiingo-directory", "")]
    early = ordered[ordered["start"] < WIKI_END]["index_ticker"]
    wiki = [("wiki", t) for t in dict.fromkeys(early)]
    if rows["end"].notna().all() and rows["end"].max() <= WIKI_END:   # left before WIKI stopped
        hint = {s: [h for h in hints if h[0] == s] for s in ("yahoo", "wiki", "tiingo")}
        out = hint["yahoo"] + yahoo + hint["wiki"] + wiki + hint["tiingo"] + tiingo
    else:
        out = hints + yahoo + tiingo + wiki
    return [c for c in dict.fromkeys(out) if c not in wrong]


def resolve(cid, rows, days, reason, fetch, wiki, directory, today) -> dict:
    """Pick the price series for one company.

    fetch(source, symbol, end) returns a frame of adj_close, close and volume (or raises
    LimitReached); wiki(symbol) is the WIKI series used to cross-check each old ticker;
    directory(rows) lists Tiingo permaTickers that match the company by name or ticker.
    A series that passes every rule becomes the main one; a series that is right but too
    short (it fails only the coverage rules) is kept to fill the main one's gaps.
    """
    start, end = company_window(rows, today)
    member = member_days(rows, days)
    if cid in END_AT_EXIT and len(member):
        end = member.max()
    pinned = None
    if rows["source"].iloc[0]:
        pinned = (rows["source"].iloc[0], rows["source_symbol"].iloc[0])
    tried, review, partial, chosen, used = [], [], [], None, []
    wiki_check = [None, 0]
    budget_hit = False

    def edge_gaps(df):
        return member[(member < df.index.min()) | (member > df.index.max())]

    def fill(df, src, sym) -> str:
        nonlocal chosen, used
        share, n = agreement(chosen["adj_close"], df["adj_close"])
        if n < MIN_SHARED_RETURNS or disagrees(share, n):
            return f"cannot fill: {share:.1%} of {n} shared returns agree"
        filled = splice(chosen, df.assign(source=src))
        if len(filled) == len(chosen):
            return "ok, adds nothing"
        chosen, used = filled, used + [(src, sym)]
        return "ok, fills gaps"

    queue = candidates(cid, rows, pinned)
    while queue:
        src, sym = queue.pop(0)
        if src == "tiingo-directory":
            found = [("tiingo", p) for p in directory(rows) if ("tiingo", p) not in WRONG_SERIES.get(cid, set())]
            queue[:0] = [c for c in found if c not in queue and c[1] not in {t[1] for t in tried}]
            continue
        try:
            df = fetch(src, sym, end)
        except TiingoBudgetUsed:
            tried.append([src, sym, "skipped: this month's Tiingo symbols are used up"])
            budget_hit = True
            continue
        until = ticker_until(rows, sym)
        df = df.loc[(df.index >= start) & (df.index <= end) & ((df.index < until) if until is not None else True)]
        why = check_series(df.index, rows, days, reason)
        wrong, wiki_share, wiki_n = (("", float("nan"), 0) if src == "wiki"
                                     else wiki_comparison(df, rows, wiki, skip=wiki_not_for(cid)))
        if wrong or why.startswith(("nothing", "starts")):
            tried.append([src, sym, wrong or why])
            continue
        if why:                                   # right company, too short alone: keep to fill gaps
            tried.append([src, sym, f"{why}; kept to fill gaps"])
            partial.append((df, src, sym))
            if chosen is not None and len(edge_gaps(chosen)) > EDGE_GAP_DAYS:
                tried[-1][2] += f" ({fill(df, src, sym)})"
            continue
        tried.append([src, sym, "ok"])
        if chosen is None or (len(edge_gaps(df)) == 0 and len(edge_gaps(chosen)) > EDGE_GAP_DAYS and not pinned):
            chosen, used = df.assign(source=src), [(src, sym)]   # one source for the whole history where possible
            wiki_check = [round(wiki_share, 4) if wiki_n else None, wiki_n]
            for p in partial:
                if len(edge_gaps(chosen)) > EDGE_GAP_DAYS:
                    fill(*p)
        elif len(edge_gaps(chosen)) > EDGE_GAP_DAYS:
            tried[-1][2] = fill(df, src, sym)
        if len(edge_gaps(chosen)) <= EDGE_GAP_DAYS and not pinned:
            break
    if chosen is None and partial:
        # no series passes alone: join the right-company pieces, then apply the rules to the result
        partial.sort(key=lambda p: len(member.intersection(p[0].index)), reverse=True)
        df, src, sym = partial[0]
        chosen, used = df.assign(source=src), [(src, sym)]
        for p in partial[1:]:
            fill(*p)
        why = check_series(chosen.index, rows, days, reason)
        if why:
            tried.append(["joined", "+".join(s for _, s in used), why])
            chosen = None
        else:
            review.append("joined from series that were each too short alone")
    if chosen is None:
        # if Tiingo was skipped for lack of budget, try again next month instead of calling it missing
        return {"status": "deferred" if budget_hit else "missing", "tried": tried}
    if budget_hit and missing_edges(chosen, member) > EDGE_GAP_DAYS:
        review.append("Tiingo was skipped (monthly budget): download again next month to fill gaps")
    if any("WIKI" in t[2] for t in tried):
        review.append("another source disagreed with WIKI")
    if wiki_check[0] is not None and wiki_check[1] >= 100 and wiki_check[0] < 0.98:
        review.append(f"only {wiki_check[0]:.1%} of {wiki_check[1]} returns agree with WIKI")
    missing = member.difference(chosen.index)
    return {
        "status": "done",
        "source": "+".join(s for s, _ in used),
        "symbol": "+".join(s for _, s in used),
        "rows": len(chosen),
        "member_days": len(member),
        "missing_member_days": len(missing),
        "tried": tried,
        "review": review,
        "wiki_agreement": wiki_check,
        "big_moves": big_moves(chosen),
        "frame": chosen,
    }


def wiki_comparison(df: pd.DataFrame, rows: pd.DataFrame, wiki,
                    skip: set[str] = frozenset()) -> tuple[str, float, int]:
    """Compare a series with WIKI on each ticker the company had before WIKI stopped.

    Returns (problem, share of shared returns that agree, returns compared). The problem is
    set when one ticker's period agrees less than 90%, which means another company's
    prices. Small differences are not a problem here: WIKI itself has wrong closes on some
    days (5 February 2018 for every stock) and misses some dividends in its last months.
    The plan's 99% rule applies where two sources are joined (see resolve and splice).
    Tickers in skip are WIKI series known to hold another company's prices.
    """
    agree, total = 0.0, 0
    for _, r in rows.iterrows():
        if r["start"] >= WIKI_END or len(df) == 0 or r["index_ticker"] in skip:
            continue
        w = wiki(r["index_ticker"])
        stop = min(r["end"], WIKI_END) if pd.notna(r["end"]) else WIKI_END
        a = df.loc[(df.index >= r["start"]) & (df.index < stop), "adj_close"]
        b = w.loc[(w.index >= r["start"]) & (w.index < stop), "adj_close"] if len(w) else w
        share, n = agreement(a, b) if len(b) else (float("nan"), 0)
        if n >= MIN_SHARED_RETURNS and share < SAME_COMPANY_SHARE:
            return f"only {share:.1%} of {n} returns agree with WIKI {r['index_ticker']}: another company", share, n
        if n:
            agree, total = agree + share * n, total + n
    return "", (agree / total if total else float("nan")), total


def disputed_days(cid: str, frame: pd.DataFrame, rows: pd.DataFrame, wiki) -> list[tuple[pd.Timestamp, float, float]]:
    """Days before WIKI stopped where our daily return and WIKI's differ by more than 10 points.

    Returns (day, our return, WIKI's return). Days taken from WIKI itself are skipped, and so
    is a one-day shift (one source a day late), where the two-day returns agree.
    """
    r = frame["adj_close"].pct_change()
    source = frame["source"] if "source" in frame else pd.Series("", index=frame.index)
    ordered = rows.sort_values("start")
    out = {}
    for k, (_, row) in enumerate(ordered.iterrows()):
        t = row["index_ticker"]
        if row["start"] >= WIKI_END or t in wiki_not_for(cid):
            continue
        w = wiki(t)
        if len(w) < 2:
            continue
        lo = frame.index.min() if k == 0 else row["start"]       # the first ticker covers the prices before joining
        stop = min(row["end"], WIKI_END) if pd.notna(row["end"]) else WIKI_END
        both = pd.concat([r, w["adj_close"].pct_change()], axis=1, keys=["ours", "wiki"], sort=True).dropna()
        both = both[(both.index >= lo) & (both.index < stop)]
        for i in np.flatnonzero((both["ours"] - both["wiki"]).abs().to_numpy() > DISPUTE_GAP):
            day = both.index[i]
            if source.get(day) == "wiki":
                continue
            shifted = any(abs((1 + both["ours"].iloc[a]) * (1 + both["ours"].iloc[a + 1])
                              - (1 + both["wiki"].iloc[a]) * (1 + both["wiki"].iloc[a + 1])) <= THIRD_AGREES
                          for a in (i - 1, i) if 0 <= a and a + 1 < len(both))
            if not shifted:
                out[day] = (day, float(both["ours"].iloc[i]), float(both["wiki"].iloc[i]))
    return [out[d] for d in sorted(out)]


def third_opinion(cid: str, frame: pd.DataFrame, rows: pd.DataFrame, day: pd.Timestamp, fetch,
                  end: pd.Timestamp) -> tuple[float | None, str]:
    """The return on one day from a third source: Tiingo for a Yahoo day, Yahoo for a Tiingo day.

    The third series must be the same company (90% of its returns agree with ours); else the
    next symbol is tried. Returns (return or None, where it came from or why there is none).
    """
    ordered = rows.sort_values("start")
    held = ordered[(ordered["start"] <= day) & (ordered["end"].isna() | (ordered["end"] > day))]
    tickers = list(dict.fromkeys([(held if len(held) else ordered)["index_ticker"].iloc[0],
                                  ordered["index_ticker"].iloc[-1]]))
    other = "tiingo" if frame["source"].get(day) == "yahoo" else "yahoo"
    for t in tickers:
        cand = (other, t.replace(".", "-"))
        if cand in WRONG_SERIES.get(cid, set()):
            continue
        try:
            s = fetch(*cand, end)
        except TiingoBudgetUsed:
            return None, "Tiingo's monthly budget is used"
        if day not in s.index:
            continue
        share, n = agreement(frame["adj_close"], s["adj_close"])
        if n < MIN_SHARED_RETURNS or share < SAME_COMPANY_SHARE:
            continue
        r = s["adj_close"].pct_change().get(day)
        if pd.notna(r):
            return float(r), f"{cand[0]}:{cand[1]}"
    return None, "no third source"


def settle_disputes(cid: str, frame: pd.DataFrame, rows: pd.DataFrame, wiki, fetch,
                    end: pd.Timestamp) -> tuple[pd.DataFrame, list, list]:
    """Majority of three on each disputed day.

    If the third source sides with WIKI, that day's return is replaced: every earlier adjusted
    price is scaled, so later prices stay as the source gave them. If it sides with ours,
    nothing changes. If all three disagree, or there is no third source, the day is left
    for a decision by hand (DAY_DECISIONS). Returns (series, days changed, days left open).
    """
    frame = frame.copy()
    changed, left = [], []
    r = frame["adj_close"].pct_change()
    disputed = {day: (ours, w) for day, ours, w in disputed_days(cid, frame, rows, wiki)}
    by_hand = {pd.Timestamp(d): v for (c, d), v in DAY_DECISIONS.items() if c == cid and pd.Timestamp(d) in r.index}
    for day in sorted(set(disputed) | set(by_hand)):
        ours, w = disputed.get(day, (float(r[day]), float("nan")))
        decided = by_hand.get(day)
        if decided == "keep":
            continue
        if isinstance(decided, tuple):     # a hand decision may also cover a day the check did not flag
            src = wiki(decided[1]) if decided[0] == "wiki" else fetch(*decided, end)
            named = src["adj_close"].pct_change().get(day) if len(src) else None
            if named is None or pd.isna(named):
                left.append([str(day.date()), round(ours, 4), None, None, f"no price from {decided[0]}:{decided[1]}"])
                continue
            new, by = float(named), f"decided by hand: {decided[0]}:{decided[1]}"
        elif decided is not None:
            new, by = float(decided), "decided by hand"
        else:
            third, by = third_opinion(cid, frame, rows, day, fetch, end)
            if third is not None and abs(third - w) <= THIRD_AGREES:
                new = third
            elif third is not None and abs(third - ours) <= THIRD_AGREES:
                continue
            else:
                left.append([str(day.date()), round(ours, 4), round(w, 4),
                             None if third is None else round(third, 4), by])
                continue
        frame.loc[frame.index < day, "adj_close"] *= (1 + ours) / (1 + new)
        changed.append([str(day.date()), round(ours, 4), None if pd.isna(w) else round(w, 4), round(new, 4), by])
    return frame, changed, left


def check_days(cid: str, result: dict, rows: pd.DataFrame, wiki, fetch, today: pd.Timestamp) -> None:
    """Settle disputed days in a resolved series; records what changed and what is left open."""
    _, end = company_window(rows, today)
    frame, changed, left = settle_disputes(cid, result["frame"], rows, wiki, fetch, end)
    result["frame"], result["changed_days"], result["open_days"] = frame, changed, left
    if left:
        result["review"] = result.get("review", []) + [f"sources disagree on {len(left)} day(s): decide by hand"]
    result["big_moves"] = big_moves(frame)
    result["day_check"] = True


def name_key(name: str) -> str:
    words = "".join(ch if ch.isalnum() else " " for ch in name.lower()).split()
    drop = {"the", "inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "group",
            "holdings", "holding", "incorporated", "class", "a", "b", "c", "new", "old"}
    return " ".join(w for w in words if w not in drop)


# Member prices: sources (network)

def _keys() -> dict[str, str]:
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    return {k: os.environ.get(k, "") for k in KEY_NAMES}


def _raw_path(source: str, symbol: str, end: pd.Timestamp | None = None):
    safe = symbol.replace("/", "_")
    stem = f"{safe}_{end:%Y%m%d}" if end is not None else safe
    return RAW_DIR / source / f"{stem}.csv"


def _read_raw(path):
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df[["adj_close", "close", "volume"]]


def _write_raw(path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.rename_axis("date")[["adj_close", "close", "volume"]].to_csv(path)


def _frame(dates, adj, close, volume) -> pd.DataFrame:
    df = pd.DataFrame({"adj_close": adj, "close": close, "volume": volume},
                      index=pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(None).normalize())
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["adj_close"]).astype(float)


class Sources:
    """Yahoo, Tiingo and WIKI behind one cache. Keys go in headers, never in addresses."""

    def __init__(self, progress: dict):
        self.keys = _keys()
        self.progress = progress
        self.progress.setdefault("tiingo_calls", [])
        self._directory = None

    # Yahoo
    def yahoo(self, symbol: str) -> pd.DataFrame:
        path = _raw_path("yahoo", symbol)
        if path.exists():
            return _read_raw(path)
        import yfinance as yf
        import yfinance.shared as yf_shared
        from yfinance.exceptions import YFRateLimitError
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = yf.download(symbol, start=str(DOWNLOAD_START.date()), auto_adjust=False, actions=True,
                                  progress=False, multi_level_index=False)
        except YFRateLimitError as e:
            raise LimitReached(f"Yahoo: {e}")
        err = str(getattr(yf_shared, "_ERRORS", {}).get(symbol, ""))
        if "rate" in err.lower() or "too many" in err.lower():
            raise LimitReached(f"Yahoo: {err[:120]}")
        if raw is None or raw.empty or "Adj Close" not in raw:
            df = _frame([], [], [], [])
        else:
            df = _frame(raw.index, raw["Adj Close"].values, raw["Close"].values, raw["Volume"].values)
        _write_raw(path, df)
        time.sleep(0.3)
        return df

    # Tiingo
    def _tiingo_wait(self) -> None:
        calls = [t for t in self.progress["tiingo_calls"] if t > time.time() - 86400]
        self.progress["tiingo_calls"] = calls
        now = time.time()
        if len(calls) >= TIINGO_PER_DAY:
            raise LimitReached("Tiingo: daily budget used", retry_after=min(calls) + 86400 - now + 60)
        recent = [t for t in calls if t > now - 3600]
        if len(recent) >= TIINGO_PER_HOUR:
            raise LimitReached(f"Tiingo: {TIINGO_PER_HOUR} requests in the last hour",
                               retry_after=min(recent) + 3600 - now + 30)
        self.progress["tiingo_calls"].append(now)

    def _tiingo_get(self, url: str, params: dict | None = None):
        import requests
        if not self.keys["TIINGO_API_KEY"]:
            raise SourceError("TIINGO_API_KEY is not set")
        self._tiingo_wait()
        r = requests.get(url, params=params, timeout=60, headers={
            "Authorization": f"Token {self.keys['TIINGO_API_KEY']}", "Content-Type": "application/json"})
        if r.status_code in (403, 429):
            raise LimitReached(f"Tiingo status {r.status_code}", retry_after=3600)
        try:
            return r.status_code, r.json()
        except ValueError:
            raise LimitReached(f"Tiingo reply was not JSON (status {r.status_code})", retry_after=3600)

    def tiingo(self, symbol: str, end: pd.Timestamp) -> pd.DataFrame:
        path = _raw_path("tiingo", symbol, end)
        if path.exists():
            return _read_raw(path)
        month = time.strftime("%Y-%m")
        used = self.progress.setdefault("tiingo_symbols", {}).setdefault(month, [])
        if symbol not in used and len(used) >= TIINGO_SYMBOLS_PER_MONTH:
            raise TiingoBudgetUsed(f"{len(used)} different Tiingo symbols used in {month}")
        status, body = self._tiingo_get(f"https://api.tiingo.com/tiingo/daily/{symbol}/prices",
                                        {"startDate": str(DOWNLOAD_START.date()), "endDate": str(end.date()),
                                         "format": "json"})
        if symbol not in used:
            used.append(symbol)
        if isinstance(body, list):
            if body:
                d = pd.DataFrame(body)
                df = _frame(d["date"], d["adjClose"].values, d["close"].values, d["volume"].values)
            else:
                df = _frame([], [], [], [])
        elif status == 404 or "not found" in str(body).lower():
            df = _frame([], [], [], [])
        else:
            raise SourceError(f"Tiingo {symbol}: {str(body)[:160]}")
        _write_raw(path, df)
        return df

    def directory(self, rows: pd.DataFrame) -> list[str]:
        """The permaTicker that best matches the company in Tiingo's directory (by name, else by ticker)."""
        if self._directory is None:
            if DIRECTORY_FILE.exists():
                self._directory = json.loads(DIRECTORY_FILE.read_text(encoding="utf-8"))
            else:
                try:
                    status, body = self._tiingo_get("https://api.tiingo.com/tiingo/fundamentals/meta")
                except LimitReached:
                    raise
                if not isinstance(body, list):
                    body = {"unavailable": f"status {status}: {str(body)[:160]}"}
                DIRECTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
                DIRECTORY_FILE.write_text(json.dumps(body), encoding="utf-8")
                self._directory = body
        if isinstance(self._directory, dict):
            return []
        names = {name_key(n) for n in rows["name"]} - {""}
        tickers = {t.replace(".", "-").lower() for t in rows["index_ticker"]}
        by_name = [e["permaTicker"] for e in self._directory
                   if e.get("permaTicker") and name_key(e.get("name") or "") in names]
        by_ticker = [e["permaTicker"] for e in self._directory
                     if e.get("permaTicker") and (e.get("ticker") or "").lower() in tickers and not e.get("isActive")]
        return list(dict.fromkeys(by_name + by_ticker))[:1]

    # WIKI
    def wiki(self, symbol: str) -> pd.DataFrame:
        path = _raw_path("wiki", symbol)
        if path.exists():
            return _read_raw(path)
        import requests
        if not self.keys["NASDAQ_DATA_LINK_API_KEY"]:
            raise SourceError("NASDAQ_DATA_LINK_API_KEY is not set")
        rows, cursor = [], None
        while True:
            params = {"ticker": symbol, "date.gte": str(DOWNLOAD_START.date()),
                      "qopts.columns": "ticker,date,close,volume,adj_close"}
            if cursor:
                params["qopts.cursor_id"] = cursor
            r = requests.get("https://data.nasdaq.com/api/v3/datatables/WIKI/PRICES.json", params=params,
                             headers={"X-Api-Token": self.keys["NASDAQ_DATA_LINK_API_KEY"]}, timeout=60)
            if r.status_code == 429:
                raise LimitReached("WIKI status 429")
            try:
                body = r.json()
            except ValueError:
                raise SourceError(f"WIKI reply was not JSON (status {r.status_code})")
            if "datatable" not in body:
                err = body.get("quandl_error", {}) if isinstance(body, dict) else {}
                if str(err.get("code", "")).startswith("QELx"):
                    raise LimitReached(f"WIKI: {err.get('message', '')[:120]}")
                raise SourceError(f"WIKI {symbol}: {str(body)[:160]}")
            rows += body["datatable"]["data"]
            cursor = (body.get("meta") or {}).get("next_cursor_id")
            if not cursor:
                break
            time.sleep(0.2)
        d = pd.DataFrame(rows, columns=["ticker", "date", "close", "volume", "adj_close"])
        df = _frame(d["date"], d["adj_close"].values, d["close"].values, d["volume"].values)
        _write_raw(path, df)
        time.sleep(0.2)
        return df

    def fetch(self, source: str, symbol: str, end: pd.Timestamp) -> pd.DataFrame:
        if source == "yahoo":
            return self.yahoo(symbol)
        if source == "tiingo":
            return self.tiingo(symbol, end)
        if source == "wiki":
            return self.wiki(symbol)
        raise ValueError(source)


# Member prices: the download

def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    return {"companies": {}}


def save_progress(progress: dict) -> None:
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=1, default=str), encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


def write_price_file(name: str, df: pd.DataFrame, source: str | None = None) -> None:
    out = df.copy()
    if source is not None:
        out["source"] = source
    out["dollar_volume"] = out["close"] * out["volume"]
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    out.rename_axis("date").reset_index()[PRICE_COLUMNS].to_csv(
        PRICES_DIR / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def download(wait: bool = True, only: list[str] | None = None, sources: Sources | None = None,
             today: pd.Timestamp | None = None, sleep=time.sleep) -> dict:
    progress = load_progress()
    src = sources or Sources(progress)
    today = today or pd.Timestamp.today().normalize()
    symbols = U.load_symbols()
    reasons = U.exit_reasons(symbols)

    for name in BENCHMARK_SYMBOLS:
        if not (PRICES_DIR / f"{name}.csv").exists():
            write_price_file(name, src.yahoo(name), "yahoo")
    days = read_price_file("SPY").index

    groups = {cid: rows.sort_values("start") for cid, rows in symbols.groupby("company_id")}
    order = download_order(groups, reasons)
    if only:
        order = [c for c in order if c in only]
    wiki_series = lambda t: src.wiki(t)
    done = 0
    for cid in order:
        state = progress["companies"].get(cid, {})
        if not only and state.get("status") in ("done", "missing"):
            continue
        attempts = 0
        while True:
            try:
                result = resolve(cid, groups[cid], days, reasons[cid], src.fetch, wiki_series, src.directory, today)
                if result.get("frame") is not None:
                    check_days(cid, result, groups[cid], wiki_series, src.fetch, today)
                break
            except LimitReached as e:
                save_progress(progress)
                if not wait:
                    print(f"Stopped at {cid}: {e}. Run again later to resume.")
                    return progress
                pause = max(60, int(e.retry_after))
                print(f"{time.strftime('%H:%M')} {e}; waiting {pause // 60} min (at {cid})", flush=True)
                sleep(pause)
            except Exception as e:  # network trouble or an odd reply: retry, then leave for the next run
                attempts += 1
                if attempts < 3:
                    sleep(30)
                    continue
                result = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"}
                break
        frame = result.pop("frame", None)
        if frame is not None:
            write_price_file(cid, frame)
        elif result["status"] in ("missing", "deferred"):
            (PRICES_DIR / f"{cid}.csv").unlink(missing_ok=True)    # an earlier run's prices must not stay
        progress["companies"][cid] = result
        save_progress(progress)
        done += 1
        print(f"{time.strftime('%H:%M')} {cid:14} {result['status']:8} "
              f"{result.get('source', '')} {result.get('symbol', '')} "
              f"{result.get('missing_member_days', '')}", flush=True)
    print(f"Finished: {done} companies this run.")
    return progress


def check_existing_days(wait: bool = True, sources: Sources | None = None,
                        today: pd.Timestamp | None = None, sleep=time.sleep) -> dict:
    """Settle disputed days for companies downloaded before check_days existed (each once)."""
    progress = load_progress()
    src = sources or Sources(progress)
    today = today or pd.Timestamp.today().normalize()
    symbols = U.load_symbols()
    groups = {cid: rows.sort_values("start") for cid, rows in symbols.groupby("company_id")}
    todo = [c for c, s in sorted(progress["companies"].items()) if s.get("status") == "done" and not s.get("day_check")]
    for cid in todo:
        state, attempts = progress["companies"][cid], 0
        while True:
            try:
                result = {**state, "frame": read_price_file(cid)[["adj_close", "close", "volume", "source"]]}
                check_days(cid, result, groups[cid], src.wiki, src.fetch, today)
                break
            except LimitReached as e:
                save_progress(progress)
                if not wait:
                    print(f"Stopped at {cid}: {e}. Run again later to resume.")
                    return progress
                pause = max(60, int(e.retry_after))
                print(f"{time.strftime('%H:%M')} {e}; waiting {pause // 60} min (at {cid})", flush=True)
                sleep(pause)
            except Exception:  # network trouble: retry, then leave for the next run
                attempts += 1
                if attempts >= 3:
                    raise
                sleep(30)
        frame = result.pop("frame")
        if result["changed_days"]:
            write_price_file(cid, frame)
        progress["companies"][cid] = result
        save_progress(progress)
        if result["changed_days"] or result["open_days"]:
            print(f"{cid:14} changed {result['changed_days']} open {result['open_days']}", flush=True)
    done = [s for s in progress["companies"].values() if s.get("day_check")]
    print(f"Days checked for {len(done)} companies: {sum(len(s['changed_days']) for s in done)} changed, "
          f"{sum(len(s['open_days']) for s in done)} left for a decision by hand.")
    return progress


def check_late_moves(threshold: float, wait: bool = True, sources: Sources | None = None,
                     today: pd.Timestamp | None = None, sleep=time.sleep) -> dict:
    """Daily moves above threshold in Yahoo prices from WIKI's end to HOLDOUT_START, against Tiingo.

    WIKI stopped in March 2018, so later spin-offs have no second source in the download.
    With two sources there is no majority: a gap above DISPUTE_GAP is listed for a decision
    by hand, and nothing is changed. Results are saved per company, so a run can resume.
    """
    progress = load_progress()
    src = sources or Sources(progress)
    today = today or pd.Timestamp.today().normalize()
    symbols = U.load_symbols()
    groups = {cid: rows.sort_values("start") for cid, rows in symbols.groupby("company_id")}
    key = f"late_moves_{threshold:g}"
    checks = progress.setdefault(key, {})
    for cid, state in sorted(progress["companies"].items()):
        if state.get("status") != "done" or cid in checks:
            continue
        f = read_price_file(cid)
        f = f[(f.index >= WIKI_END) & (f.index < pd.Timestamp(HOLDOUT_START))]
        r = f["adj_close"].pct_change()
        days = r[(r.abs() > threshold) & (f["source"] == "yahoo")].index
        if len(days) == 0:
            continue
        _, end = company_window(groups[cid], today)
        try:
            out = []
            for day in days:
                third, by = third_opinion(cid, f, groups[cid], day, src.fetch, end)
                gap = None if third is None else abs(third - r[day])
                out.append([str(day.date()), round(float(r[day]), 4), None if third is None else round(third, 4),
                            by, "agrees" if gap is not None and gap <= DISPUTE_GAP else "decide by hand"])
        except LimitReached as e:
            save_progress(progress)
            if not wait:
                print(f"Stopped at {cid}: {e}. Run again later to resume.")
                return progress
            print(f"{time.strftime('%H:%M')} {e}; waiting (at {cid})", flush=True)
            sleep(max(60, int(e.retry_after)))
            return check_late_moves(threshold, wait, None, today, sleep)
        checks[cid] = out
        save_progress(progress)
        for row in out:
            if late_move_open(cid, row):
                print(f"{cid:14} {row}", flush=True)
    unsettled = [(cid, row) for cid, v in checks.items() for row in v if row[-1] != "agrees"]
    open_ = sum(late_move_open(cid, row) for cid, row in unsettled)
    print(f"Moves above {threshold:.0%} checked in {len(checks)} companies; {len(unsettled) - open_} "
          f"decided by hand, {open_} to decide by hand.")
    return progress


def late_move_open(cid: str, row: list) -> bool:
    """A late move that Tiingo did not confirm and that DAY_DECISIONS does not decide."""
    return row[-1] != "agrees" and (cid, row[0]) not in DAY_DECISIONS


def check_wiki_sample(n: int = 20, seed: int = 0, sources: Sources | None = None,
                      today: pd.Timestamp | None = None) -> dict:
    """Compare a fixed random sample of WIKI-priced companies with Tiingo, to measure WIKI's accuracy."""
    progress = load_progress()
    src = sources or Sources(progress)
    today = today or pd.Timestamp.today().normalize()
    symbols = U.load_symbols()
    wiki_only = sorted(c for c, s in progress["companies"].items() if s.get("status") == "done" and s["source"] == "wiki")
    pick = sorted(np.random.default_rng(seed).choice(wiki_only, size=min(n, len(wiki_only)), replace=False))
    results = progress.setdefault("wiki_vs_tiingo", {})
    for cid in pick:
        if cid in results:
            continue
        rows = symbols[symbols["company_id"] == cid].sort_values("start")
        start, end = company_window(rows, today)
        w = src.wiki(progress["companies"][cid]["symbol"])

        def tiingo_symbols():
            yield rows["index_ticker"].iloc[-1].replace(".", "-")
            yield from src.directory(rows)

        result = [None, 0, "not in Tiingo"]
        try:
            for sym in tiingo_symbols():
                t = src.tiingo(sym, end)
                t = t.loc[(t.index >= start) & (t.index <= end)]
                share, k = agreement(w["adj_close"], t["adj_close"])
                if k >= MIN_SHARED_RETURNS:
                    result = [round(share, 4), k, sym]
                    break
        except (LimitReached, TiingoBudgetUsed) as e:
            save_progress(progress)
            print(f"Stopped at {cid}: {e}. Run again later to finish the sample.")
            break
        results[cid] = result
        save_progress(progress)
        print(f"{cid:14} {result}", flush=True)
    compared = [v for v in results.values() if v[1]]
    total = sum(v[1] for v in compared)
    pooled = sum(v[0] * v[1] for v in compared) / total if total else float("nan")
    print(f"WIKI against Tiingo: {pooled:.2%} of {total:,} daily returns agree within 0.1 points "
          f"({len(compared)} of {len(results)} sampled companies found in Tiingo)")
    return results


def record_sources() -> None:
    """Write each downloaded company's source and symbol into reference/symbols.csv."""
    progress = load_progress()["companies"]
    sym = U.read_reference(U.SYMBOLS_FILE)
    for cid, state in progress.items():
        found = state.get("status") == "done"
        sym.loc[sym["company_id"] == cid, ["source", "source_symbol"]] = (
            [state["source"], state["symbol"]] if found else ["", ""])   # a company now missing keeps no old source
    sym.to_csv(U.SYMBOLS_FILE, index=False)
    print(f"Recorded sources for {sum(s.get('status') == 'done' for s in progress.values())} companies.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download S&P 500 member prices")
    parser.add_argument("--no-wait", action="store_true", help="stop at the first rate limit")
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these company_ids (downloads again)")
    parser.add_argument("--record", action="store_true", help="write sources into reference/symbols.csv")
    parser.add_argument("--keys", action="store_true", help="show which key names are set")
    parser.add_argument("--check-wiki", type=int, metavar="N", help="compare N WIKI-priced companies with Tiingo")
    parser.add_argument("--check-days", action="store_true",
                        help="settle days where our prices and WIKI disagree, for companies already downloaded")
    parser.add_argument("--check-moves", type=float, metavar="SHARE",
                        help="check Yahoo daily moves above SHARE (e.g. 0.25) from 2018 to 2023 against Tiingo")
    args = parser.parse_args(argv)
    if args.keys:
        print("keys set:", [k for k, v in _keys().items() if v] or "none")
    elif args.check_wiki:
        check_wiki_sample(args.check_wiki)
    elif args.check_days:
        check_existing_days(wait=not args.no_wait)
    elif args.check_moves:
        check_late_moves(args.check_moves, wait=not args.no_wait)
    elif args.record:
        record_sources()
    else:
        download(wait=not args.no_wait, only=args.only)


if __name__ == "__main__":
    main()
