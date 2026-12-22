"""Tests for the holdout lock: nothing from HOLDOUT_START on comes back by default."""
import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import baseline as B
import config as C
import data as D
import explore as X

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


def test_baseline_backtest_period_ends_before_the_holdout(cache, capsys):
    B.main([])
    period = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Period:"))
    end = pd.Timestamp(period.split(" to ")[-1])
    assert end == pd.Timestamp("2023-12-29")


def test_explore_uses_only_pre_holdout_returns(cache, capsys):
    X.main("SPY")
    header = next(line for line in capsys.readouterr().out.splitlines() if "daily returns" in line)
    end = pd.Timestamp(header.split(" to ")[-1])
    assert end < HOLDOUT
