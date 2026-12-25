"""Tests for experiment tracking: run folders, config snapshots, stats files and the run log."""
import csv
import hashlib
import json

import pandas as pd
import pytest

from mvm.engine import experiment as E


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            "CAGR": [0.20123, 0.149],
            "Vol": [0.1971, 0.169],
            "Sharpe": [1.0349, 0.91],
            "MaxDD": [-0.3021, -0.337],
            "Turnover/yr": [6.83, float("nan")],
        },
        index=["Momentum (with costs)", "Buy & hold SPY"],
    )


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point experiment tracking at a temporary folder (outside any git repo)."""
    monkeypatch.setattr(E.C, "ROOT", tmp_path)
    monkeypatch.setattr(E.C, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    return tmp_path


def test_stats_csv_matches_the_saved_experiments(table):
    saved = pd.read_csv(E.C.ROOT / "results" / "exp_002_equal_weight_benchmark" / "stats.csv")
    formatted = E._format_stats_csv(table)
    assert list(formatted.columns) == list(saved.columns)
    first = formatted.iloc[0]
    assert (first["cagr"], first["vol"], first["sharpe"], first["max_drawdown"], first["turnover_per_year"]) == (
        "0.201", "0.197", "1.03", "-0.302", "6.8")
    assert formatted.iloc[1]["turnover_per_year"] == ""


def test_next_id_follows_existing_runs(sandbox):
    (sandbox / "results" / "exp_007_old").mkdir(parents=True)
    (sandbox / "results" / "notes").mkdir()
    assert E._next_id() == 8


def test_next_id_also_follows_runs_without_an_experiment_folder(sandbox):
    (sandbox / "results" / "exp_005_old").mkdir(parents=True)
    (sandbox / "results" / "runs.csv").write_text("id,date,name\n5,2026-12-23,exp_005_old\n6,2026-12-23,final_check\n",
                                                  encoding="utf-8")
    assert E._next_id() == 7


def test_save_run_writes_snapshot_stats_and_log(sandbox, table, capsys):
    prices = sandbox / "data" / "prices"
    prices.mkdir(parents=True)
    (prices / "B.csv").write_text("date,adj_close\n2023-01-02,50\n", encoding="utf-8")
    (prices / "A.csv").write_text("date,adj_close\n2023-01-02,100\n", encoding="utf-8")
    h = hashlib.sha256()
    for name in ["A.csv", "B.csv"]:                     # every price file, in name order
        h.update(name.encode())
        h.update((prices / name).read_bytes())
    expected_fp = h.hexdigest()[:12]
    comparison = pd.DataFrame([{"strategy": "Momentum (with costs)", "versus": "Buy & hold SPY",
                                "sharpe_diff": 0.1, "sharpe_low": -0.2, "sharpe_high": 0.4, "cagr_diff": 0.02,
                                "cagr_low": -0.01, "cagr_high": 0.05, "block_days": 21, "resamples": 10000,
                                "seed": 0}])

    first = E.save_run("Equal Weight!", table, console_text="report", note="added EW",
                       comparison=comparison, extra={"average_members": 501.2})
    second = E.save_run("trend filter", table)

    assert first.name == "exp_001_equal_weight"
    assert second.name == "exp_002_trend_filter"

    snapshot = json.loads((first / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["experiment"] == "exp_001_equal_weight"
    assert snapshot["git_commit"] == "uncommitted"  # the sandbox is not a git repo
    assert snapshot["variants"] == list(table.index)
    assert snapshot["change_vs_previous"] == "added EW"
    assert snapshot["membership_commit"] == "f4ded53582bf937f7c002fb0f27640603f8c841e"
    assert snapshot["average_members"] == 501.2 and "universe_size" not in snapshot
    assert snapshot["data_fingerprint"] == expected_fp
    saved = pd.read_csv(first / "comparison.csv")
    assert list(saved.columns) == list(comparison.columns) and saved["sharpe_high"].iloc[0] == 0.4
    assert not (second / "comparison.csv").exists()
    assert (first / "output.txt").read_text(encoding="utf-8") == "report"
    assert (first / "stats.csv").exists()
    assert not (second / "output.txt").exists()

    with open(sandbox / "results" / "runs.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["id", "date", "name", "git_commit", "dirty", "data_fingerprint", "note"]
    assert [r[0] for r in rows[1:]] == ["1", "2"]
    assert rows[1][5] == expected_fp
    assert "uncommitted changes" in capsys.readouterr().out


def test_a_run_on_other_data_saves_the_fingerprint_of_those_data(sandbox, table, monkeypatch):
    monkeypatch.setattr(E, "_data_fingerprint", lambda: "price files")
    folders = [E.save_run("stocks", table), E.save_run("industries", table, fingerprint="other data")]
    saved = [json.loads((f / "config_snapshot.json").read_text(encoding="utf-8"))["data_fingerprint"] for f in folders]
    assert saved == ["price files", "other data"]
    assert pd.read_csv(sandbox / "results" / "runs.csv")["data_fingerprint"].tolist() == saved


def test_a_table_of_scores_is_saved_as_it_is_without_strategy_settings(sandbox):
    scores = pd.DataFrame({"months": [131.0, 131.0], "score": [0.123456789, 0.5]},
                          index=pd.Index(["Ridge (22 inputs)", "Same as last year"], name="ranking"))
    fifths = pd.DataFrame({"real_swing": [0.2, 0.4]}, index=pd.Index([1, 2], name="fifth"))
    folder = E.save_run("danger", scores, tables={"fifths": fifths})
    assert (folder / "stats.csv").read_text().splitlines() == [
        "ranking,months,score", "Ridge (22 inputs),131,0.12345679", "Same as last year,131,0.5"]
    assert (folder / "fifths.csv").read_text().splitlines() == ["fifth,real_swing", "1,0.2", "2,0.4"]
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert not {"lookback_days", "top_n", "delay_days", "cost_bps_per_side"} & set(snapshot)
    assert snapshot["variants"] == ["Ridge (22 inputs)", "Same as last year"]


def test_a_final_run_has_its_own_folder_and_a_rehearsal_is_not_logged(sandbox, capsys):
    scores = pd.DataFrame({"score": [0.5]}, index=["Ridge"])
    (sandbox / "results").mkdir()
    (sandbox / "results" / "runs.csv").write_text("id,date,name\n7,2026-12-24,exp_007_danger\n", encoding="utf-8")
    rehearsal = E.save_run("danger", scores, folder=sandbox / "results" / "rehearsal", log=False)
    assert (rehearsal / "stats.csv").exists() and "Paste into log.md" not in capsys.readouterr().out
    final = E.save_run("danger", scores, note="run once", folder=sandbox / "results" / "danger_final")
    assert json.loads((final / "config_snapshot.json").read_text(encoding="utf-8"))["experiment"] == "danger_final"
    with open(sandbox / "results" / "runs.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert [row[0] for row in rows] == ["id", "7", "8"] and rows[2][2] == "danger_final" and rows[2][-1] == "run once"
