"""Tests for the replay: it keeps daily results only if it repeats the saved tables (made-up data)."""
import json

import numpy as np
import pandas as pd
import pytest

from mvm.engine import experiment as E
from mvm.experiments import final_check as FC
from mvm.experiments import replay as RP
from mvm.sources import data as D

CASH_FILE = "Made up\n\n,Mkt-RF,RF\n20240102, 0.10, 0.010\n20240430, 0.10, 0.010\n\n"


@pytest.fixture
def after_the_final_check(final_setup, monkeypatch):
    """The results folder after a final check on made-up prices, which is the only run to replay."""
    monkeypatch.setattr(RP, "PERIODS", [("2023-12-29", "2024-05-31", True)])
    monkeypatch.setattr(RP, "FINGERPRINT", "made-up")
    monkeypatch.setattr(D, "french_text", lambda url: CASH_FILE)           # no download in tests
    FC.main([], today="2024-06-15")
    return final_setup / "results"


def test_a_run_that_is_repeated_exactly_has_its_daily_results_kept(after_the_final_check, capsys):
    results = after_the_final_check
    runs = (results / "runs.csv").read_bytes()
    RP.main()
    assert "Rebuilt final_check: every line of their saved tables came out the same" in capsys.readouterr().out
    folder = results / "replay"
    assert {p.name for p in folder.iterdir()} == {
        "before_costs.csv", "after_costs.csv", "turnover.csv", "picks.csv", "monthly_scores.csv",
        "lightgbm_importance.csv", "stats.csv", "comparison.csv", "config_snapshot.json", "output.txt"}

    before, after, turnover = (pd.read_csv(folder / f"{file}.csv", index_col="date", parse_dates=True)
                               for file in RP.DAILY)
    assert list(after.columns) == ["Ridge", "LightGBM", "Momentum", "Equal weight", "SPY", "RSP"]
    assert (str(after.index[0].date()), str(after.index[-1].date())) == ("2024-01-02", "2024-05-31")
    assert np.allclose(after, before - turnover * 0.002, atol=1e-8)       # 20 bps of what was traded

    decisions = ["2023-12-29", "2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30"]
    picks = pd.read_csv(folder / "picks.csv")
    assert (picks["stocks"].str.split().map(set).str.len() == 5).all()    # the top 5 in the made-up runs
    assert {model: list(rows) for model, rows in picks.groupby("model")["decision"]} == {
        "Ridge": decisions, "LightGBM": decisions}
    scores = pd.read_csv(folder / "monthly_scores.csv")
    assert list(scores.columns) == ["decision", "Ridge", "LightGBM"]
    assert scores["decision"].tolist() == decisions[:-1]                  # the last month has no result yet
    importance = pd.read_csv(folder / "lightgbm_importance.csv", index_col="retrained")
    assert importance.shape == (1, 10) and importance.sum(axis=1).iloc[0] == pytest.approx(1)

    assert (results / "runs.csv").read_bytes() == runs                    # not a new experiment
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["replay_of"] == ["final_check"] and snapshot["git_commit"] == "abc1234"
    assert snapshot["cash_file_ends"] == "2024-04-30" and snapshot["days_with_the_last_cash_rate"] == 23

    # The tables with cash subtracted: only the Sharpe ratios change
    saved, again = (pd.read_csv(results / run / "stats.csv") for run in ("final_check", "replay"))
    assert (again.pop("run") == "final_check").all()
    assert (again.pop("sharpe") < saved.pop("sharpe")).all()              # cash earned something every day
    pd.testing.assert_frame_equal(again, saved)
    saved, again = (pd.read_csv(results / run / "comparison.csv") for run in ("final_check", "replay"))
    assert (again["sharpe_diff"] != saved["sharpe_diff"]).all()
    same = [column for column in saved if not column.startswith("sharpe")]
    pd.testing.assert_frame_equal(again[same], saved[same])


def test_one_different_number_stops_the_replay_and_nothing_is_saved(after_the_final_check):
    stats = after_the_final_check / "final_check" / "stats.csv"
    lines = stats.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[2] = lines[2].replace("0.", "0.9", 1)
    stats.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(SystemExit, match="nothing is saved") as stop:
        RP.main()
    assert str(stop.value).count("final_check/stats.csv: saved") == 1     # it names the line that differs
    assert not (after_the_final_check / "replay").exists()


def test_the_replay_refuses_other_price_files_and_uncommitted_changes(final_setup, monkeypatch):
    with pytest.raises(SystemExit, match="not the price files"):          # the prices here are made up
        RP.main()
    monkeypatch.setattr(E, "_git", lambda *args: " M model.py")
    with pytest.raises(SystemExit, match="commit your changes first"):
        RP.main()
