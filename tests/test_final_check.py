"""Tests for the final check (step 7), on made-up member prices that run to mid-2024."""
import functools
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import final_check as FC


@pytest.fixture
def final_setup(member_history, monkeypatch):
    import experiment as E
    import model as M
    monkeypatch.setattr(FC, "OUT", member_history / "results" / "final_check")
    monkeypatch.setattr(FC, "REHEARSAL_OUT", member_history / "results" / "final_check_rehearsal")
    monkeypatch.setattr(E, "_git", lambda *args: "" if args[0] == "status" else "abc1234")   # a clean tree
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                 # quick
    return member_history


def test_the_last_full_month_ends_before_this_month():
    index = pd.bdate_range("2026-09-01", "2026-12-22")
    assert FC.last_full_month_end(index, "2026-12-23") == pd.Timestamp("2026-11-30")
    short = pd.bdate_range("2026-09-01", "2026-11-20")          # prices stop inside November
    assert FC.last_full_month_end(short, "2026-12-23") == pd.Timestamp("2026-10-30")


def test_the_real_run_is_saved_once_and_then_refused(final_setup, capsys):
    FC.main([], today="2024-06-15")
    out = capsys.readouterr().out
    assert "FINAL CHECK, run once" in out
    assert "Period: 2024-01-02 to 2024-05-31; first decision 2023-12-29" in out
    folder = final_setup / "results" / "final_check"
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "output.txt", "stats.csv",
                                                   "comparison.csv", "equity.png"}
    snap = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snap["final"] is True and snap["last_decision"] == "2024-04-30"
    assert snap["models"]["Ridge"]["retrain_days"] == ["2023-12-29"]
    comparison = pd.read_csv(folder / "comparison.csv")
    assert set(comparison["strategy"]) == {"Momentum (with costs)", "Ridge (20 bps)", "LightGBM (20 bps)"}
    runs = (final_setup / "results" / "runs.csv").read_text(encoding="utf-8")
    assert "final_check,abc1234,False" in runs
    with pytest.raises(SystemExit, match="runs only once"):
        FC.main([], today="2024-06-15")


def test_the_real_run_refuses_uncommitted_changes(final_setup, monkeypatch):
    import experiment as E
    monkeypatch.setattr(E, "_git", lambda *args: " M model.py" if args[0] == "status" else "abc1234")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        FC.main([], today="2024-06-15")
    assert not (final_setup / "results" / "final_check").exists()


def test_the_rehearsal_treats_2022_and_2023_as_final_and_can_run_again(final_setup, capsys):
    FC.main(["--rehearsal"])
    FC.main(["--rehearsal"])                                       # not limited to one run
    out = capsys.readouterr().out
    assert "REHEARSAL" in out and "Period: 2022-01-04 to 2023-12-29; first decision 2021-12-31" in out
    snap = json.loads((final_setup / "results" / "final_check_rehearsal" / "config_snapshot.json").read_text())
    assert snap["final"] is False and snap["models"]["LightGBM"]["retrain_days"] == ["2021-12-31", "2022-12-30"]
    assert not (final_setup / "results" / "runs.csv").exists()     # a rehearsal is not a result
    assert not (final_setup / "results" / "final_check").exists()


def test_only_the_final_check_reads_prices_from_2024_on():
    root = Path(__file__).resolve().parent.parent
    call = re.compile(r"(load_panel|benchmark_prices|french_momentum|get_prices)\([^)]*final\s*=\s*(True|final)")
    readers = [p.name for p in root.glob("*.py") if call.search(p.read_text(encoding="utf-8"))]
    assert readers == ["final_check.py"]
