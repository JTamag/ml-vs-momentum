"""Step 7: the final check, run once on the years nothing has seen (January 2024 onwards).

python -m mvm.experiments.final_check --rehearsal   the same run with 2022-2023 as the final period, on data
                                                    before the holdout, to catch a crash before the real run;
                                                    saved to results/final_check_rehearsal/ (ignored by git)
python -m mvm.experiments.final_check               the real run, January 2024 to the last full month; refuses if
                                                    git has uncommitted changes or results/final_check/ exists

Every strategy runs as before: momentum, equal weight, SPY and RSP, and ridge and LightGBM
retrained each December (2023, 2024 and 2025) on earlier months only, choosing settings as in
step 6. The first decision is 29 December 2023. The result is saved before it is printed, so a
crash after seeing it cannot allow a second run. Seven other scripts read data from 2024 on:
replay.py, which rebuilds the same run for its daily results, explain.py, which compares its picks
with random ones, danger.py --final, industries.py --final and with_financials.py --final, which
came later, report_days.py, an exploratory test of danger on years already used, and
paper_numbers.py, which works out the simple rules on the industry groups for the paper, with no
model. No model, input or setting changes after the real run.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date

import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import walkforward as WF

FIRST = "2023-12-29"
REHEARSAL_FIRST = "2021-12-31"
REHEARSAL_END = "2023-12-29"
OUT = C.ROOT / "results" / "final_check"
REHEARSAL_OUT = C.ROOT / "results" / "final_check_rehearsal"


def last_full_month_end(index: pd.DatetimeIndex, today) -> pd.Timestamp:
    """The last trading day of the last month that ended before today's month, and that the
    prices cover to its end (they must run into the next month)."""
    month_start = pd.Timestamp(today).normalize().replace(day=1)
    ends = B.month_end_dates(index[index < month_start])
    if index.max() < month_start:            # the prices stop inside the last month: not full
        ends = ends[:-1]
    return ends[-1]


def where(low: float, high: float) -> str:
    return "fully above zero" if low > 0 else "fully below zero" if high < 0 else "includes zero"


def refusal(folder) -> str | None:
    """Why the real run may not start, or None."""
    from mvm.engine import experiment as E
    if folder.exists():
        return f"{folder.name}/ already exists: the final check runs only once"
    status = E._git("status", "--porcelain", "--untracked-files=no")
    if status is None:
        return "no git repository: the run must be tied to a commit"
    if status:
        return "git has uncommitted changes: commit first, so the run is tied to its code"
    return None


def run(first: str, end: pd.Timestamp, final: bool, resamples: int | None = None) -> dict:
    """Every strategy from the decision of first to end, through the same backtest."""
    from mvm.engine import features as F
    from mvm.engine import inference as I
    from mvm.engine import model as M
    from mvm.engine import report as R
    from mvm.sources import data as D
    from mvm.sources import universe as U
    resamples = I.RESAMPLES if resamples is None else resamples
    adj, dollar_volume, members = (x.loc[:end] for x in D.load_panel(final=final))
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    spy = D.benchmark_prices(C.BENCHMARK, final=final).loc[:end]
    rsp = D.benchmark_prices("RSP", final=final).loc[:end]
    decisions = WF.decision_days(adj.index)
    last = decisions[decisions < pd.Timestamp(end)][-1]          # the decision at end cannot trade
    allowed = WF.eligible(adj, members, decisions)
    labels = WF.rank_scale(WF.forward_returns(adj, decisions, last_day=last_day, bankrupt=bankrupt), allowed)
    features = F.Features(adj, dollar_volume, spy, allowed)

    daily, table = B.run(adj, members, spy, rsp, last_day, bankrupt, first_decision=first)
    others = daily[["Equal weight (with costs)", B.MOMENTUM]]
    curves = {}
    stats, ranges, lines = [], [I.comparison_table(daily, B.MOMENTUM, ["Equal weight (with costs)"],
                                                    resamples=resamples)], []
    snapshot = {"models": {}}
    for name in ["ridge", "lightgbm"]:
        label, fit_name, predict_name = WF.MODELS[name]
        fit, predict = getattr(M, fit_name), getattr(M, predict_name)
        fitted = []

        def fit_and_keep(X, y, fit=fit, fitted=fitted):
            fitted.append(fit(X, y))
            return fitted[-1]

        preds = WF.walk_forward(fit_and_keep, predict, features, labels, decisions, adj.index,
                                first=first, last=str(last.date()))
        out = R.model_report(preds, labels, adj, allowed, others, last_day, bankrupt,
                             top_n=C.TOP_N, resamples=resamples)
        main_row = f"{label} ({C.COST_BPS_PER_SIDE} bps)"
        curves[main_row] = out["daily"]
        stats.append(out["costs"].rename(index=lambda k, label=label: f"{label} ({k})"))
        ranges.append(out["ranges"].assign(strategy=main_row))
        retrained = [d.date().isoformat() for d in WF.retrain_days(decisions, first, str(last.date()))]
        ic, f = out["ic"], out["fifths"]
        lines += [f"{label}: monthly rank correlation {ic['average']:+.3f} over {int(ic['months'])} months "
                  f"(t-statistic {ic['t_stat']:.2f}); fifths before costs, lowest to highest: "
                  + ", ".join(f"{v:+.1%}" for v in f) + f"; best stock {out['best_stock']}"]
        learnt = ({d: {k: round(float(v), 4) for k, v in m.items()} for d, m in zip(retrained, fitted)}
                  if name == "ridge" else {d: list(m.choice) for d, m in zip(retrained, fitted)})
        snapshot["models"][label] = {"retrain_days": retrained, "learnt": learnt,
                                     "rank_correlation": {k: round(float(v), 4) for k, v in ic.items()},
                                     "fifths_before_costs": {k: round(float(v), 4) for k, v in f.items()},
                                     "best_stock": out["best_stock"]}

    stats = pd.concat(stats + [table])
    ranges = pd.concat(ranges, ignore_index=True)
    start, stop = daily.index[0], daily.index[-1]
    fmt = stats.copy()
    for col in ["CAGR", "Vol", "MaxDD"]:
        fmt[col] = fmt[col].map("{:.1%}".format)
    fmt["Sharpe"] = fmt["Sharpe"].map("{:.2f}".format)
    fmt["Turnover/yr"] = fmt["Turnover/yr"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}x")
    text = "\n".join([
        f"{'REHEARSAL (2022-2023 treated as the final period)' if not final else 'FINAL CHECK, run once'}",
        f"Period: {start.date()} to {stop.date()}; first decision {first}; models retrained each December "
        f"from {first[:4]} on earlier months only",
        f"Universe: S&P 500 members of each day, including companies that left | Top {C.TOP_N} | "
        f"cost {C.COST_BPS_PER_SIDE} bps per side",
        "",
        fmt.to_string(),
        "",
        *lines,
        "",
        f"Differences with 90% ranges ({resamples:,} resamples of {I.BLOCK_DAYS}-day blocks, seed {I.SEED}):",
        *(f"  {r.strategy} vs {r.versus}: Sharpe {r.sharpe_diff:+.2f} [{r.sharpe_low:+.2f}, {r.sharpe_high:+.2f}] "
          f"({where(r.sharpe_low, r.sharpe_high)}), yearly return {r.cagr_diff:+.1%} "
          f"[{r.cagr_low:+.1%}, {r.cagr_high:+.1%}]" for r in ranges.itertuples()),
    ])
    snapshot.update({"period": f"{start.date()} to {stop.date()}", "first_decision": first,
                     "last_decision": str(last.date()), "final": final, "top_n": C.TOP_N,
                     "cost_bps_per_side": C.COST_BPS_PER_SIDE, "resamples": resamples,
                     "average_members": round(float(members.loc[daily.index].sum(axis=1).mean()), 1)})
    curves.update({k: daily[k] for k in ["Equal weight (with costs)", B.MOMENTUM, "Buy & hold SPY"]})
    return {"text": text, "stats": stats, "ranges": ranges, "curves": pd.DataFrame(curves),
            "snapshot": snapshot}


def save(folder, result: dict, once: bool) -> None:
    """Write the result; with once, the folder must not exist yet and the run goes into runs.csv."""
    import matplotlib.pyplot as plt
    from mvm.engine import experiment as E
    folder.mkdir(parents=True, exist_ok=not once)
    commit = E._git("rev-parse", "--short", "HEAD")
    snapshot = {**result["snapshot"], "run_date": date.today().isoformat(), "git_commit": commit,
                "data_fingerprint": E._data_fingerprint()}
    (folder / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    (folder / "output.txt").write_text(result["text"], encoding="utf-8")
    E._format_stats_csv(result["stats"]).to_csv(folder / "stats.csv", index=False)
    result["ranges"].to_csv(folder / "comparison.csv", index=False, float_format="%.4f")
    eq = (1 + result["curves"]).cumprod()
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[3, 1.5])
    eq.plot(ax=ax[0], logy=True)
    ax[0].set_title(f"Final check{' (rehearsal)' if not once else ''}: every strategy (start = 1, log scale)")
    (eq / eq.cummax() - 1).plot(ax=ax[1], legend=False)
    ax[1].set_title("Drawdowns")
    fig.tight_layout()
    fig.savefig(folder / "equity.png", dpi=130)
    plt.close(fig)
    if once:
        rows = list(csv.reader(open(E.RUNS_LOG, encoding="utf-8"))) if E.RUNS_LOG.exists() else []
        ids = [int(r[0]) for r in rows[1:] if r and r[0].isdigit()]
        with open(E.RUNS_LOG, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not rows:
                writer.writerow(["id", "date", "name", "git_commit", "dirty", "data_fingerprint", "note"])
            writer.writerow([max(ids, default=0) + 1, date.today().isoformat(), folder.name, commit, False,
                             snapshot["data_fingerprint"],
                             f"final check, every strategy, {snapshot['period']}, run once"])


def main(argv=None, today=None) -> None:
    parser = argparse.ArgumentParser(description="Step 7: the final check, run once")
    parser.add_argument("--rehearsal", action="store_true",
                        help="treat 2022-2023 as the final period (data before the holdout only)")
    args = parser.parse_args(argv)
    if args.rehearsal:
        result = run(REHEARSAL_FIRST, pd.Timestamp(REHEARSAL_END), final=False)
        save(REHEARSAL_OUT, result, once=False)
    else:
        reason = refusal(OUT)
        if reason:
            raise SystemExit(f"Refused: {reason}")
        from mvm.sources import data as D
        end = last_full_month_end(D.benchmark_prices(C.BENCHMARK, final=True).index,
                                  today if today is not None else pd.Timestamp.today())
        result = run(FIRST, end, final=True)
        save(OUT, result, once=True)                 # saved before it is shown
    print("\n" + result["text"])


if __name__ == "__main__":
    main()
