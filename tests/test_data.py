"""Tests for the holdout lock: nothing from HOLDOUT_START on comes back by default."""
import sys
import types
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from mvm import config as C
from mvm.engine import baseline as B
from mvm.experiments import explore as X
from mvm.sources import data as D

HOLDOUT = pd.Timestamp(C.HOLDOUT_START)


def synthetic_prices(tickers, start="2021-01-01", end="2024-06-28") -> pd.DataFrame:
    """Random-walk prices that run past the holdout start."""
    index = pd.bdate_range(start, end)
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0004, 0.015, size=(len(index), len(tickers)))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index, columns=tickers)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A saved price file in a temporary folder that includes dates after the holdout start."""
    prices = synthetic_prices([f"S{i}" for i in range(12)] + ["SPY"])
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    monkeypatch.setattr(D, "CACHE", path)
    monkeypatch.setattr(C, "BENCHMARK", "SPY")
    monkeypatch.setattr(C, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(X, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    yield prices
    plt.close("all")


@pytest.fixture
def member_files(tmp_path, monkeypatch):
    """S&P 500 member prices and a member list in a temporary folder, running past the holdout
    start, so baseline.main() never needs the real data (which GitHub's test machine lacks)."""
    from mvm.sources import universe as U
    monkeypatch.setattr(D, "PRICES_DIR", tmp_path / "member_prices")
    days = pd.bdate_range("2011-01-03", "2024-06-28")
    rng = np.random.default_rng(1)
    tickers = [f"C{i}" for i in range(6)]
    for name in tickers + ["SPY", "RSP"]:
        adj = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(days)))
        D.write_price_file(name, pd.DataFrame({"adj_close": adj, "close": adj, "volume": 1e6}, index=days), "yahoo")
    symbols = pd.DataFrame([{"company_id": t, "name": t, "index_ticker": t, "start_date": "2005-01-03",
                             "end_date": "", "source": "yahoo", "source_symbol": t, "note": ""} for t in tickers])
    path = tmp_path / "symbols.csv"
    symbols[U.COLUMNS].to_csv(path, index=False)
    monkeypatch.setattr(U, "SYMBOLS_FILE", path)
    monkeypatch.setattr(C, "TOP_N", 3)
    months = pd.period_range("2011-01", "2023-12", freq="M")          # no download in tests
    monkeypatch.setattr(D, "french_momentum", lambda final=False: pd.Series(
        np.random.default_rng(2).normal(0.01, 0.04, len(months)), index=months))
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.0001, index=days))
    from mvm.engine import inference as I
    monkeypatch.setattr(I, "RESAMPLES", 200)                         # keep the test quick


def test_get_prices_stops_before_the_holdout_by_default(cache):
    prices = D.get_prices()
    assert prices.index.max() < HOLDOUT
    assert prices.index.max() == pd.Timestamp("2023-12-29")
    assert prices.index.min() == cache.index.min()


def test_get_prices_final_returns_every_date(cache):
    prices = D.get_prices(final=True)
    assert prices.index.max() == cache.index.max()
    assert len(prices) == len(cache)


def test_fresh_download_saves_every_date_but_returns_only_pre_holdout(tmp_path, monkeypatch):
    path = tmp_path / "data" / "prices.csv"
    monkeypatch.setattr(D, "CACHE", path)
    monkeypatch.setattr(D, "DATA_DIR", tmp_path / "data")

    def fake_download(tickers, **kwargs):
        return pd.concat({"Close": synthetic_prices(tickers)}, axis=1)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))

    returned = D.get_prices(refresh=True)
    saved = pd.read_csv(path, index_col=0, parse_dates=True)

    assert returned.index.max() < HOLDOUT
    assert saved.index.max() >= HOLDOUT


def test_baseline_backtest_period_ends_before_the_holdout(cache, member_files, capsys):
    B.main([])
    period = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Period:"))
    end = pd.Timestamp(period.split(" to ")[-1])
    assert end == pd.Timestamp("2023-12-29")


def test_explore_uses_only_pre_holdout_returns(cache, capsys):
    X.main("SPY")
    header = next(line for line in capsys.readouterr().out.splitlines() if "daily returns" in line)
    end = pd.Timestamp(header.split(" to ")[-1])
    assert end < HOLDOUT


# Kenneth French's daily files, and cash

FRENCH_DAILY = """Made up for this test, in the layout of the real file

,Mkt-RF,SMB,RF
20231227,    0.16,    0.12,    0.02
20231228,    0.02,  -99.99,    0.02
20231229,   -0.43,   -1.01,    0.01

  Average Equal Weighted Returns -- Daily
,Mkt-RF,SMB,RF
20231227,    9.99,    9.99,    9.99
"""


def test_a_french_daily_file_gives_its_first_table_in_decimals():
    table = D.parse_french_daily(FRENCH_DAILY)
    assert table.shape == (3, 3) and list(table.columns) == ["Mkt-RF", "SMB", "RF"]
    assert table.loc["2023-12-29"].tolist() == pytest.approx([-0.0043, -0.0101, 0.0001])
    assert np.isnan(table.loc["2023-12-28", "SMB"])                  # -99.99 means missing


def test_cash_keeps_its_last_rate_after_the_file_ends(monkeypatch):
    monkeypatch.setattr(D, "french_text", lambda url: FRENCH_DAILY)
    cash = D.daily_cash(pd.DatetimeIndex(["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"]))
    assert cash.tolist() == pytest.approx([0.0002, 0.0001, 0.0001, 0.0001])


def test_a_day_missing_before_the_cash_file_ends_is_an_error(monkeypatch):
    monkeypatch.setattr(D, "french_text", lambda url: FRENCH_DAILY)
    with pytest.raises(ValueError, match="no cash rate for 2023-12-26"):
        D.daily_cash(pd.DatetimeIndex(["2023-12-26", "2023-12-27"]))


def test_a_french_file_that_was_downloaded_before_is_read_from_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "RAW_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "requests", None)               # a download would fail
    (tmp_path / "french").mkdir()
    with zipfile.ZipFile(tmp_path / "french" / "made_up.zip", "w") as z:
        z.writestr("made_up.csv", FRENCH_DAILY)
    assert D.french_text("https://example.com/files/made_up.zip") == FRENCH_DAILY
