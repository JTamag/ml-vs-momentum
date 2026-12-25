"""Replays the saved runs (experiments 3, 4 and 5 and the final check) and keeps their daily results.

The saved folders only hold summary tables. This script rebuilds the same runs from the same
prices with the same functions, and checks that every line of their stats.csv and
comparison.csv comes out the same. Only then does it save, to results/replay/:

    before_costs.csv, after_costs.csv   each strategy's return on each day
    turnover.csv                        what each strategy traded (buys plus sells; 1 is the whole
                                        portfolio), on the day its cost is charged
    picks.csv                           the stocks each model chose each month, best first
    monthly_scores.csv                  the rank correlation between each model's order and what
                                        happened, each month
    lightgbm_importance.csv             how much LightGBM relied on each input, each December
    stats.csv, comparison.csv           the saved tables again, with cash subtracted in the Sharpe

Nothing is chosen or changed here. It is not a new experiment, so it gets no number, and it is not
a second final check: that run is rebuilt up to its own last day, 30 November 2026.

Run: python -m mvm.experiments.replay   a few minutes; refuses if git has uncommitted changes
"""
from __future__ import annotations

import json
from datetime import date
from itertools import zip_longest

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import experiment as E
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import report as R
from mvm.engine import walkforward as WF
from mvm.sources import data as D
from mvm.sources import universe as U

FINGERPRINT = "7750f3d40b40"            # the price files behind every saved run
PERIODS = [(WF.FIRST_TEST, "2023-12-29", False),      # first decision, last day, reads 2024 onwards
           ("2023-12-29", "2026-11-30", True)]
MODEL_RUNS = {"Ridge": "exp_004_ridge", "LightGBM": "exp_005_lightgbm"}
NAMES = {B.MOMENTUM: "Momentum", B.EQUAL_WEIGHT: "Equal weight", "Buy & hold SPY": "SPY", "Buy & hold RSP": "RSP"}
DAILY = {"before_costs": "gross", "after_costs": "net", "turnover": "turnover"}      # file -> backtest column


def rebuild(first: str, end: str, final: bool) -> dict:
    """One test period: the prices, and both models retrained and asked for their predictions again."""
    adj, dollar_volume, members = (x.loc[:end] for x in D.load_panel(final=final))
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    exits = {"last_day": last_day, "bankrupt": bankrupt}
    spy, rsp = (D.benchmark_prices(name, final=final).loc[:end] for name in (C.BENCHMARK, "RSP"))
    decisions = WF.decision_days(adj.index)
    last = str(decisions[decisions < pd.Timestamp(end)][-1].date())      # a decision on the last day cannot trade
    allowed = WF.eligible(adj, members, decisions)
    labels = WF.rank_scale(WF.forward_returns(adj, decisions, **exits), allowed)
    features = F.Features(adj, dollar_volume, spy, allowed)
    predictions, fitted = {}, {}
    for label, fit_name, predict_name in WF.MODELS.values():
        models = fitted[label] = []

        def fit_and_keep(X, y, fit=getattr(M, fit_name), models=models):
            models.append(fit(X, y))
            return models[-1]

        predictions[label] = WF.walk_forward(fit_and_keep, getattr(M, predict_name), features, labels,
                                             decisions, adj.index, first=first, last=last)
    return {"first": first, "final": final, "adj": adj, "members": members, "spy": spy, "rsp": rsp,
            "exits": exits, "allowed": allowed, "labels": labels, "predictions": predictions,
            "retrained": WF.retrain_days(decisions, first, last), "fitted": fitted}


def tables(p: dict, cash: pd.Series | None = None) -> tuple[dict, dict]:
    """The period's saved runs as {folder: (statistics, ranges)}, with the rows in the order they
    were saved, and each strategy's backtest."""
    panel = (p["adj"], p["members"], p["spy"], p["rsp"])
    daily, table = B.run(*panel, **p["exits"], first_decision=p["first"], cash=cash)
    others = daily[[B.EQUAL_WEIGHT, B.MOMENTUM]]
    settings = {"resamples": I.RESAMPLES, "cash": cash}
    rows, ranges, backtests = {}, {}, {}
    for label, predictions in p["predictions"].items():
        out = R.model_report(predictions, p["labels"], p["adj"], p["allowed"], others, **p["exits"],
                             top_n=C.TOP_N, **settings)
        rows[label] = out["costs"].rename(index=lambda cost, label=label: f"{label} ({cost})")
        if not p["final"]:
            rows[label].loc[f"{label} without {out['best_stock']} ({C.COST_BPS_PER_SIDE} bps)"] = out["without_best"]
        ranges[label] = out["ranges"].assign(strategy=f"{label} ({C.COST_BPS_PER_SIDE} bps)")
        backtests[label] = out["backtest"]
    simple = B.simple_strategies(*panel, **p["exits"], first_decision=p["first"])
    backtests.update({NAMES[name]: bt for name, bt in simple.items()})

    if p["final"]:
        momentum = I.comparison_table(daily, B.MOMENTUM, [B.EQUAL_WEIGHT], **settings)
        return {"final_check": (pd.concat([*rows.values(), table]), pd.concat([momentum, *ranges.values()]))}, backtests
    versus = [name for name in simple if name != B.MOMENTUM]
    runs = {"exp_003_sp500_members": (table, I.comparison_table(daily, B.MOMENTUM, versus, **settings))}
    for label, folder in MODEL_RUNS.items():
        runs[folder] = (pd.concat([rows[label], table.drop(index="Momentum (no costs)")]), ranges[label])
    return runs, backtests


def differences(folder: str, stats: pd.DataFrame, ranges: pd.DataFrame) -> list[str]:
    """Every line of a saved run's two tables that the rebuilt ones do not repeat exactly."""
    rebuilt = {"stats.csv": E._format_stats_csv(stats).to_csv(index=False),
               "comparison.csv": ranges.to_csv(index=False, float_format="%.4f")}
    out = []
    for file, text in rebuilt.items():
        saved = (E.RESULTS / folder / file).read_text(encoding="utf-8").splitlines()
        out += [f"{folder}/{file}: saved {old!r}, rebuilt {new!r}"
                for old, new in zip_longest(saved, text.splitlines()) if old != new]
    return out


def picks(p: dict) -> pd.DataFrame:
    """The stocks each model chose on each decision day, best first."""
    rows = []
    for label, predictions in p["predictions"].items():
        W = WF.top_weights(predictions, p["allowed"], p["adj"].index, C.TOP_N)
        for d in predictions.index:
            chosen = predictions.loc[d, W.loc[d] > 0].sort_values(ascending=False)
            rows.append({"decision": d.date(), "model": label, "stocks": " ".join(chosen.index)})
    return pd.DataFrame(rows)


def monthly_scores(p: dict) -> pd.DataFrame:
    """Each model's rank correlation with next month's results, for each decision day with a result."""
    return pd.DataFrame({label: WF.monthly_scores(predictions, p["labels"])
                         for label, predictions in p["predictions"].items()}).rename_axis("decision")


def importance(p: dict) -> pd.DataFrame:
    """How much LightGBM relied on each input, one row per December's model: the share of all the
    error its trees removed that came from splits on that input, averaged over the five seeds."""
    rows = {}
    for d, model in zip(p["retrained"], p["fitted"]["LightGBM"]):
        gain = np.mean([b.feature_importance("gain") for b in model.boosters], axis=0)
        rows[d] = pd.Series(gain / gain.sum(), index=model.columns)
    return pd.DataFrame(rows).T.rename_axis("retrained")


def replay() -> dict[str, pd.DataFrame]:
    """Rebuild every period and check it against the saved runs: {file name: table} to keep."""
    parts, wrong = [], []
    for period in PERIODS:
        p = rebuild(*period)
        saved, backtests = tables(p)
        wrong += [line for folder, (stats, ranges) in saved.items() for line in differences(folder, stats, ranges)]
        with_cash, _ = tables(p, D.daily_cash(p["adj"].index))
        part = {file: pd.DataFrame({name: bt[column] for name, bt in backtests.items()}).rename_axis("date")
                for file, column in DAILY.items()}
        part |= {"picks": picks(p), "monthly_scores": monthly_scores(p), "lightgbm_importance": importance(p)}
        part["stats"] = pd.concat([E._format_stats_csv(stats).assign(run=folder)
                                   for folder, (stats, _) in with_cash.items()])
        part["comparison"] = pd.concat([ranges.assign(run=folder) for folder, (_, ranges) in with_cash.items()])
        parts.append(part)
    if wrong:
        raise SystemExit("The rebuilt tables are not the saved ones, so nothing is saved:\n" + "\n".join(wrong))
    out = {file: pd.concat([part[file] for part in parts]) for file in parts[0]}
    for file in ("stats", "comparison"):
        out[file] = out[file][["run", *out[file].columns.drop("run")]]        # the run's name comes first
    return out


def save(folder, kept: dict[str, pd.DataFrame]) -> str:
    """Write every table and a snapshot of the settings, and return the report."""
    folder.mkdir(parents=True, exist_ok=True)
    for file, table in kept.items():
        table.to_csv(folder / f"{file}.csv", index=table.index.name is not None,
                     float_format="%.4f" if file == "comparison" else "%.8g")      # 4 decimals, as saved
    runs = list(kept["stats"]["run"].unique())
    days = kept["after_costs"].index
    cash_end = D.parse_french_daily(D.french_text(D.CASH_URL)).index[-1]
    snapshot = {"replay_of": runs, "same_tables_as_saved": True, "sharpe": D.CASH_NOTE,
                "cash_file_ends": str(cash_end.date()),
                "days_with_the_last_cash_rate": int((days > cash_end).sum()),
                "first_day": str(days[0].date()), "last_day": str(days[-1].date()), "days": len(days),
                "top_n": C.TOP_N, "cost_bps_per_side": C.COST_BPS_PER_SIDE, "resamples": I.RESAMPLES,
                "run_date": date.today().isoformat(), "git_commit": E._git("rev-parse", "--short", "HEAD"),
                "data_fingerprint": E._data_fingerprint()}
    (folder / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    ranges = kept["comparison"].drop(columns=["block_days", "resamples", "seed"])
    report = "\n".join([
        f"Rebuilt {', '.join(runs)}: every line of their saved tables came out the same.",
        f"Kept {len(days)} days, {days[0].date()} to {days[-1].date()}.",
        "",
        f"The same tables again, with the Sharpe ratio on {D.CASH_NOTE}:",
        "",
        kept["stats"].to_string(index=False),
        "",
        ranges.to_string(index=False, float_format="{:.4f}".format),
    ])
    (folder / "output.txt").write_text(report, encoding="utf-8")
    return report


def refuse_unless_ready(what: str) -> None:
    """Stop unless everything is committed and the price files are the ones behind the saved runs."""
    if E._git("status", "--porcelain", "--untracked-files=no") != "":        # None without a repository
        raise SystemExit(f"Refused: commit your changes first, so {what} is tied to its code")
    if E._data_fingerprint() != FINGERPRINT:
        raise SystemExit("Refused: these are not the price files behind the saved runs")


def main() -> None:
    refuse_unless_ready("the replay")
    print("\n" + save(E.RESULTS / "replay", replay()))


if __name__ == "__main__":
    main()
