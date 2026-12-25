"""Shared test fixtures."""
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def scripts():
    """Finds the project's scripts, for the tests that check which of them may open the locked years."""
    def find(top=Path(__file__).resolve().parent.parent):
        """{path: text} of the Python files in `top` and in every folder under it, except the tests and what git
        ignores: data/, hidden folders and a Python environment."""
        folders = [d for d in top.iterdir() if d.is_dir() and d.name not in ("tests", "data")
                   and not d.name.startswith(".") and not (d / "pyvenv.cfg").exists()]
        files = [*top.glob("*.py"), *(p for d in folders for p in d.rglob("*.py"))]
        return {p.relative_to(top).as_posix(): p.read_text(encoding="utf-8") for p in sorted(files)}
    return find


@pytest.fixture
def member_history(tmp_path, monkeypatch):
    """Made-up member prices from 2006 to mid-2024 in a temporary folder, so the full 2013-2023
    schedule runs without the real data; results are saved to a temporary folder too."""
    import matplotlib
    matplotlib.use("Agg")
    from mvm import config as C
    from mvm.engine import experiment as E
    from mvm.engine import inference as I
    from mvm.sources import data as D
    from mvm.sources import universe as U
    monkeypatch.setattr(D, "PRICES_DIR", tmp_path / "member_prices")
    days = pd.bdate_range("2006-12-01", "2024-06-28")
    rng = np.random.default_rng(3)
    tickers = [f"C{i:02d}" for i in range(25)]
    for name in tickers + ["SPY", "RSP"]:
        adj = 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, len(days)))
        volume = rng.uniform(5e5, 2e6, len(days))
        D.write_price_file(name, pd.DataFrame({"adj_close": adj, "close": adj, "volume": volume}, index=days), "yahoo")
    symbols = pd.DataFrame([{"company_id": t, "name": t, "index_ticker": t, "start_date": "2005-01-03",
                             "end_date": "", "source": "yahoo", "source_symbol": t, "note": ""} for t in tickers])
    symbols[U.COLUMNS].to_csv(tmp_path / "symbols.csv", index=False)
    monkeypatch.setattr(U, "SYMBOLS_FILE", tmp_path / "symbols.csv")
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.0001, index=days))   # no download in tests
    monkeypatch.setattr(C, "TOP_N", 5)
    monkeypatch.setattr(I, "RESAMPLES", 100)
    monkeypatch.setattr(C, "ROOT", tmp_path)                             # results are saved here
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(E, "_data_fingerprint", lambda: "made-up")
    return tmp_path


@pytest.fixture
def final_setup(member_history, monkeypatch):
    """The made-up history with a clean git tree and quick LightGBM fits, for the final check."""
    from mvm.engine import experiment as E
    from mvm.engine import model as M
    from mvm.experiments import final_check as FC
    monkeypatch.setattr(FC, "OUT", member_history / "results" / "final_check")
    monkeypatch.setattr(FC, "REHEARSAL_OUT", member_history / "results" / "final_check_rehearsal")
    monkeypatch.setattr(E, "_git", lambda *args: "" if args[0] == "status" else "abc1234")   # a clean tree
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                 # quick
    return member_history
