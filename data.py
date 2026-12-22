"""Download and cache daily adjusted close prices"""
import pandas as pd

from config import BENCHMARK, DATA_DIR, HOLDOUT_START, START, UNIVERSE

CACHE = DATA_DIR / "prices.csv"


def _before_holdout(prices: pd.DataFrame, final: bool) -> pd.DataFrame:
    """Drop every date from HOLDOUT_START on, unless this is the final check."""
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
