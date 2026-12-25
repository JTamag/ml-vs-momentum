"""The SEC's free data: polite downloads, and which registrant filed the reports of each S&P 500 company.

Every US company files its reports with the SEC, the US market regulator, under a number of its own (its CIK).
reference/sec_registrants.csv says which number belongs to each company that was in the index since the end of
2011, and from which day to which day its reports count: some companies got a new parent company, with a new
number, while they were in the index.

How match() makes that table:
    still a member    by its ticker, in the SEC's list of tickers
    left the index    by its name, in the SEC's list of all names, today's and older ones. Of several with the same
                      name, the one that filed yearly reports with figures while the company was in the index
    anything else     by hand, with the lists below
Every company whose name at the SEC differs from ours was then checked by eye.

The SEC asks programs to say who they are, so a name and an email address go in .env as SEC_CONTACT. They are sent
only to the SEC, in the request header, and are never printed. The downloads make at most four requests a second (the
SEC allows ten), follow no redirects and keep every reply in data/raw/sec/, so nothing is fetched twice.

Run: python -m mvm.sources.sec            download the figures of every registrant in the table (812 files, 180 MB);
                                          it resumes
     python -m mvm.sources.sec --match    make the table again, from the SEC's two lists and the lists below
"""
from __future__ import annotations

import argparse
import functools
import gzip
import json
import os
import re
import time
from collections import defaultdict

import pandas as pd

from mvm import config as C
from mvm.sources import data as D
from mvm.sources import universe as U

FOLDER = D.RAW_DIR / "sec"
TABLE = U.REF_DIR / "sec_registrants.csv"
COLUMNS = ["company_id", "name", "cik", "sec_name", "from_date", "to_date", "how"]
TICKERS = "https://www.sec.gov/files/company_tickers.json"
NAMES = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
FIGURES = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
ALLOWED = ("https://www.sec.gov/", "https://data.sec.gov/")
PAUSE = 0.25                                        # seconds between two requests
TRIES = (5, 15, 60)                                 # seconds to wait after a lost connection or a busy server

FIRST_DAY = pd.Timestamp("2011-12-30")              # the first decision that models with financials learn from
LAST_DAY = pd.Timestamp("2200-01-01")               # stands for "still today"
YEARLY = {"10-K", "10-K/A", "10-KT", "10-KT/A"}      # the forms of a yearly report
QUARTERLY = {"10-Q", "10-Q/A", "10-QT", "10-QT/A"}
MONTHS = 15                                         # a yearly report counts for at most 15 months

# ---------------------------------------------------------------------------------------------------------------
# Decided by hand, from the SEC's own records of each registrant
# ---------------------------------------------------------------------------------------------------------------

# A new parent company took over the reports: (number, the day its reports count from). That day is the day of the
# SEC form that announces the successor (8-K12B), or the day the merger closed.
SUCCESSORS = {
    "AGN-202005": [(884629, ""), (1578845, "2013-10-02")],                      # Actavis, then Allergan plc
    "APA": [(6769, ""), (1841666, "2021-03-01")],                               # Apache, then APA Corporation
    "AVGO": [(1441634, ""), (1649338, "2016-02-02"), (1730168, "2018-04-04")],  # Avago, then two Broadcoms
    "BG": [(1144519, ""), (1996862, "2023-11-01")],                             # Bunge moved to Switzerland
    "BKR": [(808362, ""), (1701605, "2017-07-03")],                             # Baker Hughes, merged with GE's
    "BLK": [(1364742, ""), (2012383, "2024-10-01")],                            # BlackRock bought GIP
    "CI": [(701221, ""), (1739940, "2018-12-20")],                              # Cigna bought Express Scripts
    "DD": [(29915, ""), (1666700, "2017-09-01")],                               # Dow Chemical, then DowDuPont
    "DIS": [(1001039, ""), (1744489, "2019-03-20")],                            # Disney bought 21st Century Fox
    "ESRX-201812": [(885721, ""), (1532063, "2012-04-02")],                     # Express Scripts bought Medco
    "ETN": [(31277, ""), (1551182, "2012-11-30")],                              # Eaton moved to Ireland
    "FTI-202102": [(1135152, ""), (1681459, "2017-01-17")],                     # FMC Technologies, then TechnipFMC
    "GOOG": [(1288776, ""), (1652044, "2015-10-02")],                           # Google, then Alphabet
    "GOOGL": [(1288776, ""), (1652044, "2015-10-02")],
    "ICE": [(1174746, ""), (1571949, "2013-11-13")],                            # ICE bought the NYSE
    "LIN": [(884905, ""), (1707925, "2018-10-31")],                             # Praxair, then Linde plc
    "LLL-201907": [(1056239, ""), (1039101, "2017-01-03")],                     # L-3 Holdings, then L3 Technologies
    "MDT": [(64670, ""), (1613103, "2015-01-26")],                              # Medtronic moved to Ireland
    "PRGO-202109": [(820096, ""), (1585364, "2013-12-18")],                     # Perrigo moved to Ireland
    "SKYD": [(813828, ""), (2041610, "2025-08-07")],                            # CBS and Paramount, then Skydance
    "VTRS": [(69499, ""), (1623613, "2015-03-03"), (1792044, "2020-11-16")],    # Mylan Inc., Mylan N.V., Viatris
    "WBA-202508": [(104207, ""), (1618921, "2014-12-31")],                      # Walgreen, then Walgreens Boots
    "WRK-202407": [(1636023, ""), (1732845, "2018-11-07")],                     # WestRock bought KapStone
    "XOM": [(34088, ""), (2115436, "2026-07-01")],                              # Exxon Mobil, then its new parent
    "XRX-202103": [(108772, ""), (1770450, "2019-07-31")],                      # Xerox, then Xerox Holdings
}

# One registrant, but the ticker or the name alone does not find it, or finds several.
CHOSEN = {
    "ADT-201605": 1546640, "AGN-201503": 850693, "BBBY-201707": 886158, "BCR-201801": 9892, "CA-201811": 356028,
    "CB-201601": 20171, "CMCSK-201512": 1166691, "CZR-202509": 1590895, "DD-201709": 30554, "DNB-201704": 1115222,
    "DTV-201507": 1465112, "FCPT-201511": 1650132, "FLR-201906": 1124198, "HNZ-201306": 46640, "HONA": 2089271,
    "HOT-201609": 316206, "IPG-202511": 51644, "MBC-202212": 1941365, "MKTX-202509": 1278021, "MXIM-202108": 743316,
    "PAYC-202603": 1590955, "RRD-201212": 29669, "SEDG-202312": 1419612, "SOLS-202512": 2064953, "SYY": 96021,
    "TFCFA-201903": 1308161, "TGNA-201706": 39899, "UNM-202109": 5513, "VIAB-201912": 1339947, "VYLR": 2128626,
    "WCG-202001": 1279363,
}

# Banks without a holding company report to a bank regulator, not to the SEC, so their figures are not in its data.
NOT_AT_SEC = {"FRC-202305", "SBNY-202303"}


# Downloads

def contact() -> str:
    """The name and address the SEC asks for, from .env. A message about it never shows it."""
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    who = os.environ.get("SEC_CONTACT", "").strip()
    if not who:
        raise SystemExit("SEC_CONTACT is missing from .env (your name and email address), so nothing was downloaded")
    if not who.isascii() or "@" not in who:
        raise SystemExit("SEC_CONTACT needs a name without accents and an email address; nothing was downloaded")
    return who


def kept(url: str):
    """Where the reply to an address is kept."""
    return FOLDER / (url.split("//", 1)[1].replace("/", "_") + ".gz")


def fetch(url: str) -> bytes | None:
    """The reply to one of the SEC's addresses, from the folder if it is there. None if the SEC has nothing there."""
    path = kept(url)
    if path.exists():
        return gzip.decompress(path.read_bytes()) or None
    if not url.startswith(ALLOWED):
        raise SystemExit(f"Only the SEC's own addresses are allowed, not {url}")
    import requests
    header = {"User-Agent": contact(), "Accept-Encoding": "gzip"}
    for wait in (*TRIES, None):
        time.sleep(PAUSE)
        try:
            reply = requests.get(url, headers=header, timeout=120, allow_redirects=False)
            if reply.status_code in (200, 404):
                break
            if reply.status_code < 500:
                raise SystemExit(f"The SEC answered {reply.status_code} for {url}")
        except requests.RequestException:
            pass                                    # no connection; the message could hold the header, so no print
        if wait is None:
            raise SystemExit(f"No answer for {url}. Run it again later; it goes on where it stopped")
        time.sleep(wait)
    FOLDER.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(gzip.compress(reply.content if reply.status_code == 200 else b""))
    os.replace(part, path)                          # in one move, so a file is never half written
    return reply.content if reply.status_code == 200 else None


def figures(cik: int) -> dict | None:
    """Every figure a registrant ever filed: {"entityName": its name, "facts": ...}, or None if it filed none."""
    reply = fetch(FIGURES.format(cik))
    return json.loads(reply) if reply else None


# Which registrant is which company

LEGAL = {"the", "and", "inc", "incorporated", "corp", "corporation", "co", "company", "companies", "cos", "ltd",
         "limited", "plc", "llc", "lp", "nv", "sa", "class", "a", "b", "c", "com", "new", "old"}
GROUP = {"group", "holding", "holdings"}


def plain(name: str, also=()) -> str:
    """A name without spaces, punctuation, legal endings and a state such as /DE/."""
    name = re.sub(r"/[A-Za-z]{2,3}/?\s*$", " ", name)
    parts = re.sub(r"[^a-z0-9 ]", " ", re.sub(r"['.]", "", name.lower())).split()
    return "".join(w for w in parts if w not in LEGAL and w not in also)


@functools.lru_cache(maxsize=None)
def about(cik: int) -> tuple[str, pd.DatetimeIndex]:
    """A registrant's name at the SEC today, and the days on which it filed yearly reports with figures."""
    reports = figures(cik) or {}
    days = {row["filed"] for name in reports.get("facts", {}).get("us-gaap", {}).values()
            for unit in name["units"].values() for row in unit if row.get("form") in YEARLY}
    return (reports.get("entityName") or "").replace("\xa0", " ").strip(), pd.DatetimeIndex(sorted(days))


def reported_for(cik: int, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """Did it file a yearly report with figures that could be used while the company was in the index?"""
    days = about(cik)[1]
    return bool(((days >= start - pd.DateOffset(months=MONTHS)) & (days <= end)).any())


def match(symbols: pd.DataFrame, tickers: dict[str, set], names: list[tuple[str, int]],
          reported=reported_for) -> pd.DataFrame:
    """The table: one row for each company and registrant. It stops if a company needs a decision by hand."""
    exact, loose = defaultdict(set), defaultdict(set)       # loose also leaves out Group and Holdings
    for name, cik in names:
        exact[plain(name)].add(cik)
        loose[plain(name, GROUP)].add(cik)
    rows, undecided = [], []
    symbols = symbols[symbols["end"].isna() | (symbols["end"] > FIRST_DAY)].sort_values("start")
    for cid, own in symbols.groupby("company_id"):
        name, end = own["name"].iloc[-1], own["end"].iloc[-1]
        if cid in NOT_AT_SEC:
            rows.append((cid, name, "", "", "", "reports to a bank regulator"))
            continue
        if cid in SUCCESSORS or cid in CHOSEN:
            chain, how = SUCCESSORS.get(cid) or [(CHOSEN[cid], "")], "by hand"
        else:
            if pd.isna(end):
                found, how, end = tickers.get(own["index_ticker"].iloc[-1].replace(".", "-"), set()), "ticker", LAST_DAY
            else:
                found, how = set().union(*(exact[plain(n)] for n in own["name"])), "name"
                found = found or set().union(*(loose[plain(n, GROUP)] for n in own["name"]))
            found = [cik for cik in sorted(found) if reported(cik, max(own["start"].min(), FIRST_DAY), end)]
            if len(found) != 1:
                undecided.append(f"{cid} ({name}): {found or 'nobody'}")
                continue
            chain = [(found[0], "")]
        until = [day for _, day in chain[1:]] + [""]        # each one's reports count until the next one takes over
        rows += [(cid, name, cik, start, stop, how) for (cik, start), stop in zip(chain, until)]
    if undecided:
        raise SystemExit("These companies need a decision by hand:\n  " + "\n  ".join(undecided))
    return pd.DataFrame(rows, columns=["company_id", "name", "cik", "from_date", "to_date", "how"])


def make_table() -> pd.DataFrame:
    """The table from the SEC's two lists, with each registrant's name at the SEC today."""
    tickers = defaultdict(set)
    for row in json.loads(fetch(TICKERS)).values():
        tickers[row["ticker"].upper()].add(row["cik_str"])
    names = fetch(NAMES).decode("latin-1").splitlines()             # each line is NAME:NUMBER:
    lines = (line.rstrip(":").rsplit(":", 1) for line in names if line.count(":") > 1)
    table = match(U.load_symbols(), tickers, [(name, int(cik)) for name, cik in lines if cik.isdigit()])
    table["sec_name"] = [about(cik)[0] if cik != "" else "" for cik in table["cik"]]
    return table[COLUMNS]


def load_table(path=None) -> pd.DataFrame:
    """company_id, cik and the days between which its reports count (from start, before end)."""
    table = U.read_reference(path or TABLE)
    table = table[table["cik"] != ""].astype({"cik": int})
    table["start"] = pd.to_datetime(table["from_date"]).fillna(pd.Timestamp("1990-01-01"))
    table["end"] = pd.to_datetime(table["to_date"]).fillna(LAST_DAY)
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="The SEC's free data: polite downloads, and who is who")
    parser.add_argument("--match", action="store_true", help="make reference/sec_registrants.csv again")
    if parser.parse_args(argv).match:
        table = make_table()
        table.to_csv(TABLE, index=False, lineterminator="\n")
        print(f"{TABLE.relative_to(C.ROOT)}: {table['company_id'].nunique()} companies, {(table['cik'] != '').sum()} "
              f"rows with a registrant; found by {table['how'].value_counts().to_dict()}")
        return
    numbers = load_table()["cik"].unique()
    missing = [cik for cik in numbers if not kept(FIGURES.format(cik)).exists()]
    print(f"{len(numbers)} registrants, {len(missing)} still to download")
    for k, cik in enumerate(missing, 1):
        fetch(FIGURES.format(cik))
        if k % 50 == 0 or k == len(missing):
            print(f"  {k} of {len(missing)}", flush=True)


if __name__ == "__main__":
    main()
