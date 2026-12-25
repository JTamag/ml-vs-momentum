"""How complete are the S&P 500 member prices? Missing member-days by year.

A member-day is one trading day (SPY's dates) for one company in the index. It is
missing when that company has no adjusted close that day. Counting uses only the
dates in the price files, never prices or returns, so it may include 2024 onwards.

Two checks use returns, and only before HOLDOUT_START: daily moves above 50% (a missed
split looks like one) and pairs of companies holding the same price history.

Run: python -m mvm.sources.coverage   prints the report, writes results/coverage/ and the chart
                                      docs/coverage_by_year.png (shown in the README)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.sources import data as D
from mvm.sources import universe as U

FIRST_YEAR = 2008
TEST_YEARS = range(2013, 2024)          # at most 2% missing
TRAINING_YEARS = range(2008, 2013)      # at most 10% missing
OUT_DIR = C.ROOT / "results" / "coverage"
CHART = C.ROOT / "docs" / "coverage_by_year.png"
SAME_HISTORY_SHARE = D.SAME_COMPANY_SHARE   # two companies agreeing this often hold one company's prices
MOVED_AT_LEAST = 0.005                      # quiet days agree by chance, so count only days that moved
MIN_SHARED_DAYS = 60


def limit_for(year: int) -> float:
    if year in TEST_YEARS:
        return 0.02
    if year in TRAINING_YEARS:
        return 0.10
    return float("nan")                 # final-check years: reported, no limit set


def availability(dates_by_company: dict[str, pd.DatetimeIndex], days: pd.DatetimeIndex,
                 ids: list[str]) -> pd.DataFrame:
    out = {cid: days.isin(dates_by_company[cid]) if cid in dates_by_company else np.zeros(len(days), bool)
           for cid in ids}
    return pd.DataFrame(out, index=days)


def coverage_by_year(available: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    m = members.loc[members.index.year >= FIRST_YEAR]
    a = available.reindex(index=m.index, columns=m.columns, fill_value=False)
    missing = m & ~a
    year = m.index.year
    out = pd.DataFrame({
        "member_days": m.groupby(year).sum().sum(axis=1),
        "missing": missing.groupby(year).sum().sum(axis=1),
    })
    out["missing_share"] = out["missing"] / out["member_days"]
    out["limit"] = [limit_for(y) for y in out.index]
    out["passes"] = np.where(out["limit"].isna(), "", np.where(out["missing_share"] <= out["limit"], "yes", "NO"))
    out.index.name = "year"
    return out


def missing_companies(available: pd.DataFrame, members: pd.DataFrame, symbols: pd.DataFrame,
                      reasons: dict[str, str], progress: dict) -> pd.DataFrame:
    m = members.loc[members.index.year >= FIRST_YEAR]
    a = available.reindex(index=m.index, columns=m.columns, fill_value=False)
    gaps = (m & ~a).sum()
    rows = []
    for cid, n in gaps[gaps > 0].items():
        own = symbols[symbols["company_id"] == cid].sort_values("start")
        state = progress.get(cid, {})
        rows.append({
            "company_id": cid,
            "name": own["name"].iloc[-1],
            "tickers": " ".join(dict.fromkeys(own["index_ticker"])),
            "first_member_day": m.index[m[cid]].min().date(),
            "last_member_day": m.index[m[cid]].max().date(),
            "member_days": int(m[cid].sum()),
            "missing_days": int(n),
            "left_because": reasons.get(cid) or "still a member",
            "download": state.get("status", "not tried"),
        })
    cols = ["company_id", "name", "tickers", "first_member_day", "last_member_day", "member_days",
            "missing_days", "left_because", "download"]
    return pd.DataFrame(rows, columns=cols).sort_values("missing_days", ascending=False)


def same_histories(adj: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Pairs of companies, both in the index on the same days, whose daily moves match.

    Two different companies never agree within 0.1 points on 90% of the days one of them
    moved more than 0.5%. Such a pair means one company was given the other's prices, as
    the old Johnson Controls was given Tyco's. Share classes of one company (GOOG and
    GOOGL) agree on about half of those days. adj comes from load_panel, so only returns
    before HOLDOUT_START are used.
    """
    r = adj.pct_change().to_numpy()
    m = members.reindex(index=adj.index, columns=adj.columns, fill_value=False).to_numpy()
    has = ~np.isnan(r) & m
    x = np.nan_to_num(r)
    moved = has & (np.abs(x) > MOVED_AT_LEAST)
    cols = list(adj.columns)
    out = []
    for i in range(len(cols) - 1):
        both = moved[:, [i]] & has[:, i + 1:]
        n = both.sum(axis=0)
        same = ((np.abs(x[:, [i]] - x[:, i + 1:]) < D.AGREE_WITHIN) & both).sum(axis=0)
        for k in np.where((n >= MIN_SHARED_DAYS) & (same >= SAME_HISTORY_SHARE * n))[0]:
            out.append({"company_a": cols[i], "company_b": cols[i + 1 + k],
                        "shared_days": int(n[k]), "same_share": round(float(same[k] / n[k]), 4)})
    return pd.DataFrame(out, columns=["company_a", "company_b", "shared_days", "same_share"])


def survivor_agreement(symbols: pd.DataFrame, progress: dict) -> tuple[float, int, int]:
    """For companies priced from Yahoo (still trading), how often do WIKI's daily returns agree?

    Uses the saved raw replies only (no new requests) and only dates before WIKI stopped.
    Returns (share agreeing within 0.1 points, returns compared, companies compared).
    """
    agree, total, companies = 0.0, 0, 0
    for cid, state in progress.items():
        if state.get("status") != "done" or state.get("source") != "yahoo":
            continue
        ypath = D._raw_path("yahoo", state["symbol"])
        if not ypath.exists():
            continue
        y = D._read_raw(ypath)["adj_close"]
        used = False
        for _, r in symbols[symbols["company_id"] == cid].iterrows():
            wpath = D._raw_path("wiki", r["index_ticker"])
            if r["start"] >= D.WIKI_END or not wpath.exists() or r["index_ticker"] in D.wiki_not_for(cid):
                continue
            w = D._read_raw(wpath)["adj_close"]
            stop = min(r["end"], D.WIKI_END) if pd.notna(r["end"]) else D.WIKI_END
            share, n = D.agreement(y[(y.index >= r["start"]) & (y.index < stop)],
                                   w[(w.index >= r["start"]) & (w.index < stop)])
            if n:
                agree += share * n
                total += n
                used = True
        companies += used
    return (agree / total if total else float("nan")), total, companies


def save_chart(by_year: pd.DataFrame, path) -> None:
    """Bars of the missing share by year, with the plan's limits (none for the final-check years)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, ink2, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    share = by_year["missing_share"] * 100
    years = share.index.to_numpy()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(years, share, width=0.7, color=blue, label="Missing share of member-days")
    limited = by_year["limit"].dropna() * 100
    xs, ys = [], []
    for y, v in limited.items():
        xs += [y - 0.4, y + 0.4]
        ys += [v, v]
    ax.plot(xs, ys, color=ink2, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Limit set in advance (10% training years, 2% test years)")
    for y in [years[0], 2013, 2023, years[-1]]:
        if y in share.index:
            text = "<0.01%" if share[y] < 0.01 else f"{share[y]:.2f}%"
            ax.annotate(text, (y, share[y]), xytext=(0, 4), textcoords="offset points",
                        ha="center", color=ink, fontsize=9)
    final = [y for y in years if pd.isna(by_year.loc[y, "limit"])]
    if final:
        ax.annotate("final check:\nno limit set", (np.mean(final), 2.4), ha="center", color=ink2, fontsize=9)
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylabel("Missing (% of member-days)", color=ink2)
    ax.set_ylim(0, max(11, share.max() * 1.15))
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(grid)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=ink2)
    ax.legend(frameon=False, loc="upper right", labelcolor=ink)
    ax.set_title("S&P 500 member-days with no price, by year", color=ink, loc="left", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    symbols = U.load_symbols()
    ids = sorted(symbols["company_id"].unique())
    dates = D.price_dates()
    if "SPY" not in dates:
        raise SystemExit("No data/prices/SPY.csv yet: run python -m mvm.sources.data first.")
    days = dates["SPY"]
    members = U.membership(days, symbols)[ids]
    available = availability(dates, days, ids)
    progress = D.load_progress().get("companies", {})
    reasons = U.exit_reasons(symbols)

    by_year = coverage_by_year(available, members)
    missing = missing_companies(available, members, symbols, reasons, progress)
    share, n, k = survivor_agreement(symbols, progress)
    adj, _, members_before = D.load_panel()            # stops before HOLDOUT_START
    twins = same_histories(adj, members_before)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_year.to_csv(OUT_DIR / "coverage_by_year.csv", float_format="%.4f")
    missing.to_csv(OUT_DIR / "missing_companies.csv", index=False)
    twins.to_csv(OUT_DIR / "same_histories.csv", index=False)
    save_chart(by_year, CHART)

    shown = by_year.assign(missing_share=by_year["missing_share"].map("{:.2%}".format),
                           limit=by_year["limit"].map(lambda x: "" if pd.isna(x) else f"{x:.0%}"))
    print("\nMissing member-days by year (a member-day is one company in the index on one trading day)\n")
    print(shown.to_string())
    statuses = pd.Series([s.get("status") for s in progress.values()]).value_counts().to_dict()
    print(f"\nDownload status: {statuses} of {len(ids)} companies")
    print(f"Companies with any missing member-day since {FIRST_YEAR}: {len(missing)}")
    print(missing.head(25).to_string(index=False))
    print(f"\nSurviving stocks, WIKI against Yahoo: {share:.2%} of {n:,} daily returns agree within "
          f"0.1 points ({k} companies, before {D.WIKI_END.date()})")
    review = {c: s["review"] for c, s in progress.items() if s.get("review")}
    moves = {c: m for c in adj.columns if (m := D.big_moves(adj[[c]].dropna().set_axis(["adj_close"], axis=1)))}
    print(f"Flagged for review: {len(review)} companies. Daily moves above 50% before "
          f"{C.HOLDOUT_START}: {len(moves)} companies.")
    changed = [d for s in progress.values() for d in s.get("changed_days", [])]
    by_hand = sum(str(d[-1]).startswith("decided by hand") for d in changed)
    left = {c: len(s["open_days"]) for c, s in progress.items() if s.get("open_days")}
    print(f"Days changed: {len(changed)} ({len(changed) - by_hand} by a majority of three sources, "
          f"{by_hand} decided by hand). Days left for a decision by hand: "
          f"{sum(left.values())}" + (f" ({', '.join(left)})" if left else ""))
    print(f"Company pairs with the same price history while both were members: {len(twins)}")
    if len(twins):
        print(twins.to_string(index=False))
    print(f"\nWritten to {OUT_DIR.relative_to(C.ROOT)}/ and {CHART.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
