"""Experiment tracking: saves runs to results/exp_NNN_name/.

Each saved run folder contains:
    config_snapshot.json   full parameters, git commit, and data fingerprint
    stats.csv              standardized performance metrics table (for danger.py, the scores)
    comparison.csv         differences against the benchmarks, with 90% ranges (inference.py)
    output.txt             text report printed to console
    equity.png             the equity curves and drawdowns chart (strategies only)
    other .csv files       any other tables the run passes on

Also logs each experiment to results/runs.csv for trial-counting and auditability. A one-off final
run has a folder of its own, and its rehearsal stays out of runs.csv.
"""
import csv
import hashlib
import json
import re
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from mvm import config as C

RESULTS = C.ROOT / "results"
RUNS_LOG = RESULTS / "runs.csv"


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=C.ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _data_fingerprint() -> str | None:
    """Short hash of every price file in data/prices/, in name order (name and contents).

    Detects whether the prices behind a run changed later (a re-download, a repaired day)."""
    files = sorted((C.DATA_DIR / "prices").glob("*.csv"))
    if not files:
        return None
    h = hashlib.sha256()
    for path in files:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _next_id() -> int:
    """One more than the highest number used so far, by an exp_NNN folder or in runs.csv (the
    final check has number 6 there, but no exp_NNN folder)."""
    RESULTS.mkdir(exist_ok=True)
    ids = [int(m.group(1)) for p in RESULTS.iterdir() if (m := re.match(r"exp_(\d+)_", p.name))]
    if RUNS_LOG.exists():
        with open(RUNS_LOG, newline="", encoding="utf-8") as f:
            ids += [int(row["id"]) for row in csv.DictReader(f)]
    return max(ids, default=0) + 1


def _format_stats_csv(table: pd.DataFrame) -> pd.DataFrame:
    """Formats table matching exp_001 and exp_002 stats.csv exact schema and precision."""
    rows = []
    for strat, row in table.iterrows():
        cagr = f"{row['CAGR']:.3f}" if "CAGR" in row and pd.notna(row["CAGR"]) else ""
        vol = f"{row['Vol']:.3f}" if "Vol" in row and pd.notna(row["Vol"]) else ""
        sharpe = f"{row['Sharpe']:.2f}" if "Sharpe" in row and pd.notna(row["Sharpe"]) else ""
        max_dd = f"{row['MaxDD']:.3f}" if "MaxDD" in row and pd.notna(row["MaxDD"]) else ""
        turnover = ""
        if "Turnover/yr" in row and pd.notna(row["Turnover/yr"]):
            turnover = f"{row['Turnover/yr']:.1f}"

        rows.append({
            "strategy": strat,
            "cagr": cagr,
            "vol": vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "turnover_per_year": turnover,
        })
    return pd.DataFrame(rows)


def _format_key_result(table: pd.DataFrame) -> str:
    """Builds a one-line summary for log.md."""
    parts = []
    for name in [s for s in table.index if s.endswith("(20 bps)") and "without" not in s]:   # a model
        r = table.loc[name]
        parts.append(f"{name}: CAGR {r['CAGR']:.1%}, Sharpe {r['Sharpe']:.2f}, MaxDD {r['MaxDD']:.1%}")
    if "Momentum (with costs)" in table.index:
        r = table.loc["Momentum (with costs)"]
        parts.append(f"Mom net: CAGR {r['CAGR']:.1%}, Sharpe {r['Sharpe']:.2f}, MaxDD {r['MaxDD']:.1%}")
    if "Equal weight (with costs)" in table.index:
        r = table.loc["Equal weight (with costs)"]
        parts.append(f"EW net: CAGR {r['CAGR']:.1%}, Sharpe {r['Sharpe']:.2f}")
    return ". ".join(parts) if parts else "TODO"


def save_run(
    name: str,
    table: pd.DataFrame,
    fig=None,
    console_text: str | None = None,
    note: str = "",
    period: tuple | None = None,
    data_dates: tuple | None = None,
    comparison: pd.DataFrame | None = None,
    extra: dict | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    folder: Path | None = None,
    log: bool = True,
    fingerprint: str | None = None,
) -> Path:
    """Save one run. extra replaces or adds settings in the snapshot. fingerprint is that of the data
    behind the run, by default the S&P 500 price files."""
    RESULTS.mkdir(exist_ok=True)
    strategies = "CAGR" in table            # otherwise a table of scores, with no portfolio or costs

    exp_id = _next_id()
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "run"
    folder = folder or RESULTS / f"exp_{exp_id:03d}_{slug}"
    folder.mkdir(parents=True, exist_ok=True)

    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    today = date.today().isoformat()
    fingerprint = fingerprint or _data_fingerprint()

    # Determine data dates
    data_start = str(data_dates[0].date()) if data_dates else C.START
    data_end = str(data_dates[1].date()) if data_dates else today
    eval_period_str = f"{period[0].date()} to {period[1].date()}" if period else f"{data_start} to {data_end}"

    # 1. config_snapshot.json (flat, like exp_001 and exp_002; the universe is now the index)
    from mvm.sources.universe import MEMBERSHIP_COMMIT
    config_dict = {
        "run_date": today,
        "data_start": data_start,
        "data_end": data_end,
        "evaluation_period": eval_period_str,
        "benchmark": C.BENCHMARK,
        "universe": "S&P 500 members of each day, including companies that left (fja05680/sp500)",
        "membership_commit": MEMBERSHIP_COMMIT,
        **({
            "lookback_days": C.LOOKBACK,
            "skip_days": C.SKIP,
            "top_n": C.TOP_N,
            "rebalance": "month-end",
            "delay_days": C.DELAY,
            "cost_bps_per_side": C.COST_BPS_PER_SIDE,
        } if strategies else {}),
        "known_limitations": [
            "49 of 890 index companies have no free price data, mostly ones that left in 2008-2010",
            "one flat cost per side for every stock and day; no taxes",
            "experiments 1 and 2 saw 2024 to October 2026 for momentum and equal weight (40 stocks)",
        ],
        "experiment": folder.name,
        "git_commit": commit or "uncommitted",
        "data_fingerprint": fingerprint,
        "variants": list(table.index),
        **(extra or {}),
    }
    if note:
        config_dict["change_vs_previous"] = note

    (folder / "config_snapshot.json").write_text(
        json.dumps(config_dict, indent=2), encoding="utf-8"
    )

    # 2. stats.csv (exact matching schema & precision for strategies) and any other tables
    if strategies:
        _format_stats_csv(table).to_csv(folder / "stats.csv", index=False)
    else:
        table.to_csv(folder / "stats.csv", float_format="%.8g")
    for file, data in (tables or {}).items():
        data.to_csv(folder / f"{file}.csv", float_format="%.8g")

    # 3. comparison.csv: differences against the benchmarks, with their 90% ranges
    if comparison is not None:
        comparison.to_csv(folder / "comparison.csv", index=False, float_format="%.4f")

    # 4. output.txt (named output.txt to match existing experiments)
    if console_text:
        (folder / "output.txt").write_text(console_text, encoding="utf-8")

    # 5. equity.png
    if fig is not None:
        fig.savefig(folder / "equity.png", dpi=130)

    print(f"\nSaved run to {folder.relative_to(C.ROOT)}")
    if commit is None or dirty:
        print("Warning: uncommitted changes (or no git repo). Commit before relying on reproducibility.")
    if not log:
        return folder

    # 6. Append to results/runs.csv
    new_log = not RUNS_LOG.exists()
    with open(RUNS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(["id", "date", "name", "git_commit", "dirty", "data_fingerprint", "note"])
        writer.writerow([exp_id, today, folder.name, commit, dirty, fingerprint, note])

    key_res = _format_key_result(table)
    print("\nPaste into log.md:")
    print(f"| {exp_id} | {today} | {note or name} | {key_res} | TODO | TODO |")

    return folder
