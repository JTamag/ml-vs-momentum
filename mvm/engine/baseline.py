""" Baseline - no ML yet

Run: python -m mvm.engine.baseline              momentum on the S&P 500 members of each day
     python -m mvm.engine.baseline --rsp-check  our equal-weight S&P 500 against the RSP fund, 2013-2023

Strategy: at each month-end, rank the stocks in the index that day by their trailing
return, and hold the top TOP_N equally weighted until the next month-end.
Optional: if the benchmark is below its long-term average, go to cash.

How the backtest treats holdings:
    * Weights drift with prices between month-ends. Costs are paid on the trades needed
      to get back to the targets, COST_BPS_PER_SIDE on each side.
    * A gap in the middle of a price series carries the last price (0% that day).
    * When prices stop for good, the holding becomes cash at the last price, at no cost.
      A company removed for bankruptcy loses 100% instead.
    * A company bought out becomes cash at its last price while it was in the index.
    * A stock picked on the decision day that has no price left on the trade day: that
      slice stays in cash.
Simplifications still left: one flat cost per side for every stock and day; no taxes.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import inference as I


# Signals
def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last day of each calendar month present in the index"""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)


def momentum_signal(prices: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return from (t-skip-lookback) to (t-skip). Uses only data up to day t"""
    return prices.shift(skip) / prices.shift(skip + lookback) - 1


def carry_gaps(prices: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps inside each price series with the last price; leave both ends empty."""
    return prices.ffill().where(prices.bfill().notna())


def _eligible(prices: pd.DataFrame, d, members: pd.DataFrame | None) -> pd.Series:
    """Stocks with a price on day d and, if members is given, in the index that day.

    Never give it carry_gaps(prices): that fills day d only if a price comes later, which nobody
    knows on day d.
    """
    ok = prices.loc[d].notna()
    if members is not None:
        ok &= members.loc[d].reindex(prices.columns, fill_value=False).astype(bool)
    return ok


def target_weights(prices, universe, top_n, lookback, skip, benchmark=None, trend_window=None, members=None):
    """Weights decided at the close of each month-end. NaN on all other days.

    A stock can be picked if it has a price that day and a momentum signal, which needs a
    price lookback + skip trading days earlier. With members (True where a company was in
    the index), it must also be in the index that day.
    """
    stocks = prices[universe]
    mom = momentum_signal(carry_gaps(stocks), lookback, skip)
    trend_ok = None

    if benchmark is not None and trend_window:
        b = prices[benchmark]
        trend_ok = b > b.rolling(trend_window).mean()

    W = pd.DataFrame(np.nan, index=prices.index, columns=universe)
    for d in month_end_dates(prices.index):
        W.loc[d] = 0.0
        if trend_ok is not None and not trend_ok.loc[d]:
            continue  # downtrend : opt for cash
        scores = mom.loc[d][_eligible(stocks, d, members)].dropna()
        if len(scores) < top_n:
            continue  # not enough info : opt for cash
        W.loc[d, scores.nlargest(top_n).index] = 1.0 / top_n

    return W


def equal_weights(prices, universe, members=None) -> pd.DataFrame:
    """Every stock with a price (and in the index, with members) at each month-end, equally weighted."""
    stocks = prices[universe]
    W = pd.DataFrame(np.nan, index=prices.index, columns=universe)
    for d in month_end_dates(prices.index):
        ok = _eligible(stocks, d, members)
        W.loc[d] = 0.0
        if ok.any():
            W.loc[d, ok[ok].index] = 1.0 / ok.sum()
    return W


def buy_once(prices, ticker: str, on) -> pd.DataFrame:
    """All in one ticker, bought on one decision day and never traded again."""
    W = pd.DataFrame(np.nan, index=prices.index, columns=[ticker])
    W.loc[on, ticker] = 1.0
    return W


# Backtest
def holding_returns(prices: pd.DataFrame, last_day: dict | None = None,
                    bankrupt=()) -> tuple[pd.DataFrame, pd.Series]:
    """The daily return of holding each stock, and the last day each one has a price.

    Gaps inside a series carry the last price. last_day (column -> date) ends a series
    early: a company bought out is cash from the day after its last day in the index.
    For a company in bankrupt whose prices stop, the day after its last price is -100%.
    """
    px = carry_gaps(prices)
    for c, d in (last_day or {}).items():
        if c in px.columns:
            px.loc[px.index > d, c] = np.nan
    end = px.apply(lambda s: s.last_valid_index())
    R = px.pct_change().fillna(0.0)
    for c in bankrupt:
        if c in R.columns and pd.notna(end[c]) and end[c] < R.index[-1]:
            R.iloc[R.index.get_loc(end[c]) + 1, R.columns.get_loc(c)] = -1.0
    return R, end


def backtest(prices: pd.DataFrame, W: pd.DataFrame, cost_bps: float, delay: int, drift: bool = True,
             last_day: dict | None = None, bankrupt=()) -> pd.DataFrame:
    """Daily gross and net returns, and turnover.

    Weights decided at the close of day t are traded at the close of day t + delay - 1, so
    they first earn day t + delay's return: the strategy never trades on information it
    would not have had. Each day the holdings earn their returns (cash earns 0); with
    drift, their weights then move with prices. At a trade, turnover is the sum of
    |target - weight| over stocks, not cash, and its cost comes off the next day's return.
    A holding whose prices stop becomes cash at no cost. drift=False keeps the weights at
    the targets every day, as the backtest did before step 3.

    attrs["contribution"] gives each stock's weight times return, summed over the days: what
    it added to the gross returns (summed, not compounded).
    """
    cols = list(W.columns)
    R, end = holding_returns(prices[cols], last_day, bankrupt)
    r = R.to_numpy()
    T, n = r.shape
    end_row = np.array([prices.index.get_loc(e) if pd.notna(e) else -1 for e in end])

    trades = {}
    weights = W.fillna(0.0).to_numpy()
    for d in np.flatnonzero(W.notna().any(axis=1).to_numpy()):
        t = d + delay - 1
        if t < T:
            target = weights[d].copy()
            target[end_row <= t] = 0.0          # no price after the trade: that slice stays in cash
            trades[t] = target

    to_cash = {}                               # row -> holdings that become cash after its close
    bankrupt = set(bankrupt)
    for i, e in enumerate(end_row):
        if e >= 0:
            to_cash.setdefault(e + 1 if cols[i] in bankrupt and e + 1 < T else e, []).append(i)

    w = np.zeros(n)
    gross, net, turnover = np.zeros(T), np.zeros(T), np.zeros(T)
    contribution = np.zeros(n)
    traded = 0.0
    for t in range(T):
        contribution += w * r[t]
        g = float(w @ r[t])
        gross[t], turnover[t] = g, traded
        net[t] = g - traded * cost_bps / 1e4
        traded = 0.0
        if drift:
            w = w * (1 + r[t]) / (1 + g) if 1 + g > 0 else np.zeros(n)
        if t in to_cash:
            w[to_cash[t]] = 0.0
        if t in trades:
            traded = float(np.abs(trades[t] - w).sum())
            w = trades[t].copy()
    out = pd.DataFrame({"gross": gross, "net": net, "turnover": turnover}, index=prices.index)
    out.attrs["contribution"] = pd.Series(contribution, index=cols)
    return out


def departures(members: pd.DataFrame, reasons: dict[str, str]) -> tuple[dict, set]:
    """The last day in the index of each company bought out, and the companies removed for bankruptcy."""
    last_day = {c: members.index[members[c].to_numpy()].max() for c in members.columns
                if reasons.get(c) == "acquired" and members[c].any()}
    bankrupt = {c for c in members.columns if reasons.get(c) == "bankruptcy"}
    return last_day, bankrupt


# Metrics
def perf_stats(daily: pd.Series, turnover: pd.Series | None = None, cash: pd.Series | None = None) -> dict:
    """Yearly return, volatility, Sharpe ratio, deepest fall and yearly turnover.

    With cash (what cash paid each day, data.daily_cash), the Sharpe ratio uses the returns
    minus cash. Everything else always uses the plain returns.
    """
    eq = (1 + daily).cumprod()
    years = len(daily) / 252
    over = I.over_cash(daily, cash)
    over_vol = over.std()
    out = {
        "CAGR": eq.iloc[-1] ** (1 / years) - 1,
        "Vol": daily.std() * np.sqrt(252),
        # Floating-point noise can leave a tiny non-zero std on a constant series
        "Sharpe": over.mean() / over_vol * np.sqrt(252) if over_vol > 1e-12 else np.nan,
        "MaxDD": (eq / eq.cummax() - 1).min(),
    }

    if turnover is not None:
        out["Turnover/yr"] = turnover.sum() / years

    return out


def tracking(daily: pd.Series, fund: pd.Series, start: str, end: str) -> dict:
    """How closely daily returns track a fund's adjusted prices, month by month."""
    ours = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    theirs = fund.groupby(fund.index.to_period("M")).last().pct_change()
    both = pd.concat([ours, theirs], axis=1, keys=["ours", "fund"]).loc[start:end].dropna()
    years = len(both) / 12
    ours_yr = (1 + both["ours"]).prod() ** (1 / years) - 1
    fund_yr = (1 + both["fund"]).prod() ** (1 / years) - 1
    return {
        "months": len(both),
        "ours_per_year": ours_yr,
        "fund_per_year": fund_yr,
        "difference_per_year": ours_yr - fund_yr,
        "tracking_error": (both["ours"] - both["fund"]).std() * np.sqrt(12),
        "correlation": both["ours"].corr(both["fund"]),
    }


MOMENTUM = "Momentum (with costs)"
EQUAL_WEIGHT = "Equal weight (with costs)"


def simple_strategies(adj: pd.DataFrame, members: pd.DataFrame | None, benchmark: pd.Series,
                      rsp: pd.Series | None = None, last_day: dict | None = None, bankrupt=(),
                      first_decision: str | None = None, top_n: int | None = None,
                      lookback: int | None = None) -> dict[str, pd.DataFrame]:
    """Momentum, equal weight, SPY and RSP, on the index members of each day: each one's daily
    returns before and after costs, and its turnover.

    Every strategy goes through the same backtest and costs. With first_decision, no decision
    is taken before that day, every strategy starts in cash, and the days start with the
    first one the new positions earn (first_decision + DELAY rows). Momentum holds the top_n
    stocks (by default TOP_N) that rose most over lookback days (by default LOOKBACK). The
    trend filter was rejected in experiment 2 and is not run.
    """
    universe = list(adj.columns)
    top_n = C.TOP_N if top_n is None else top_n
    lookback = C.LOOKBACK if lookback is None else lookback
    prices = adj.copy()
    prices[C.BENCHMARK] = benchmark.reindex(adj.index)
    if rsp is not None:
        prices["RSP"] = rsp.reindex(adj.index)
    exits = {"last_day": last_day, "bankrupt": bankrupt}

    W_mom = target_weights(prices, universe, top_n, lookback, C.SKIP, members=members)
    W_equal = equal_weights(prices, universe, members)
    if first_decision is not None:
        decision = month_end_dates(prices.index)[month_end_dates(prices.index) <= pd.Timestamp(first_decision)][-1]
        for W in (W_mom, W_equal):
            W.loc[W.index < decision] = np.nan              # nothing decided before: start in cash
    else:
        decision = W_mom.index[(W_mom.fillna(0.0).sum(axis=1) > 0).argmax()]

    out = {MOMENTUM: backtest(prices, W_mom, C.COST_BPS_PER_SIDE, C.DELAY, **exits),
           EQUAL_WEIGHT: backtest(prices, W_equal, C.COST_BPS_PER_SIDE, C.DELAY, **exits)}
    for name in [C.BENCHMARK] + (["RSP"] if rsp is not None else []):
        out[f"Buy & hold {name}"] = backtest(prices, buy_once(prices, name, decision),
                                             C.COST_BPS_PER_SIDE, C.DELAY)
    start = prices.index[prices.index.get_loc(decision) + C.DELAY]      # first day the positions earn
    return {k: bt.loc[start:] for k, bt in out.items()}


def run(adj: pd.DataFrame, members: pd.DataFrame | None, benchmark: pd.Series, rsp: pd.Series | None = None,
        last_day: dict | None = None, bankrupt=(), first_decision: str | None = None,
        cash: pd.Series | None = None, top_n: int | None = None,
        lookback: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The simple strategies' daily returns and their table of statistics (cash as in perf_stats)."""
    results = simple_strategies(adj, members, benchmark, rsp, last_day, bankrupt, first_decision, top_n, lookback)
    columns = {"Momentum (no costs)": (results[MOMENTUM], "gross"),
               **{k: (bt, "net") for k, bt in results.items()}}
    daily = pd.DataFrame({k: bt[col] for k, (bt, col) in columns.items()})
    table = pd.DataFrame({k: perf_stats(daily[k], bt["turnover"], cash) for k, (bt, _) in columns.items()})
    return daily, table.T


def load_members():
    """Prices, membership and departures for the S&P 500, all before HOLDOUT_START."""
    from mvm.sources import data as D
    from mvm.sources import universe as U
    adj, _, members = D.load_panel()
    last_day, bankrupt = departures(members, U.exit_reasons())
    return adj, members, last_day, bankrupt


def rsp_check() -> dict:
    """Step 3's check: our equal-weight portfolio before costs against RSP, 2013 to 2023.

    RSP holds the S&P 500 at equal weights; its adjusted close already includes its fees.
    It passes if the yearly returns differ by at most 1 point and the monthly returns
    correlate at least 0.99. This checks the stock list, the prices and the departures.
    """
    from mvm.sources import data as D
    adj, members, last_day, bankrupt = load_members()
    W = equal_weights(adj, list(adj.columns), members)
    bt = backtest(adj, W, 0.0, C.DELAY, last_day=last_day, bankrupt=bankrupt)
    out = tracking(bt["gross"], D.benchmark_prices("RSP"), "2013-01", "2023-12")
    out["passes"] = abs(out["difference_per_year"]) <= 0.01 and out["correlation"] >= 0.99
    return out


# Main
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Momentum baseline backtest")
    parser.add_argument("--save", metavar="NAME",
                        help="save this run to results/exp_NNN_NAME/ (default: don't save)")
    parser.add_argument("--note", default="", help="one line: what changed in this run")
    parser.add_argument("--no-chart", action="store_true", help="with --save, skip saving chart")
    parser.add_argument("--rsp-check", action="store_true",
                        help="only compare our equal-weight portfolio with RSP (no strategy results)")
    args = parser.parse_args(argv)

    if args.rsp_check:
        out = rsp_check()
        print(f"\nEqual weight before costs against RSP, {out['months']} months from January 2013 to December 2023")
        print(f"  ours {out['ours_per_year']:.2%} a year, RSP {out['fund_per_year']:.2%} a year, "
              f"difference {out['difference_per_year']:+.2%} (limit 1 point)")
        print(f"  monthly correlation {out['correlation']:.4f} (needs 0.99), tracking error {out['tracking_error']:.2%} a year")
        print(f"  {'passes' if out['passes'] else 'FAILS'}")
        return

    from mvm.sources import data as D
    adj, members, last_day, bankrupt = load_members()
    cash = D.daily_cash(adj.index)
    daily, table = run(adj, members, D.benchmark_prices(C.BENCHMARK), D.benchmark_prices("RSP"),
                       last_day, bankrupt, first_decision=C.FIRST_DECISION, cash=cash)
    versus = [c for c in daily.columns if c not in ("Momentum (no costs)", MOMENTUM)]
    comparison = I.comparison_table(daily, MOMENTUM, versus, resamples=I.RESAMPLES, cash=cash)
    monthly = (1 + daily["Momentum (no costs)"]).groupby(daily.index.to_period("M")).prod() - 1
    french = D.french_momentum()
    french_corr = float(pd.concat([monthly, french], axis=1).dropna().corr().iloc[0, 1])
    average_members = float(members.loc[daily.index].sum(axis=1).mean())
    C.FIG_DIR.mkdir(exist_ok=True)

    fmt = table.copy()
    for col in ["CAGR", "Vol", "MaxDD"]:
        fmt[col] = fmt[col].map("{:.1%}".format)
    fmt["Sharpe"] = fmt["Sharpe"].map("{:.2f}".format)
    fmt["Turnover/yr"] = fmt["Turnover/yr"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}x")
    ranges = "\n".join(
        f"  {r.strategy} vs {r.versus}: Sharpe {r.sharpe_diff:+.2f} [{r.sharpe_low:+.2f}, {r.sharpe_high:+.2f}], "
        f"yearly return {r.cagr_diff:+.1%} [{r.cagr_low:+.1%}, {r.cagr_high:+.1%}]"
        for r in comparison.itertuples())

    report = "\n".join([
        f"Period: {daily.index[0].date()} to {daily.index[-1].date()}",
        f"First decision {C.FIRST_DECISION}; every strategy starts in cash",
        f"Universe: S&P 500 members of each day, {average_members:.0f} on average, including companies that left",
        f"Cost per side: {C.COST_BPS_PER_SIDE} bps | Top {C.TOP_N} | lookback {C.LOOKBACK}d skip {C.SKIP}d",
        f"Sharpe: {D.CASH_NOTE}",
        "",
        fmt.to_string(),
        "",
        f"Differences with 90% ranges ({I.RESAMPLES:,} resamples of {I.BLOCK_DAYS}-day blocks, seed {I.SEED}):",
        ranges,
        "",
        f"Cross-check: monthly correlation of momentum (no costs) with Kenneth French's large-company "
        f"high-momentum portfolio: {french_corr:.2f} (below about 0.85 would point to a mistake)",
    ])
    print("\n" + report)

    eq = (1 + daily).cumprod()
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[3, 1.5])
    eq.plot(ax=ax[0], logy=True)
    ax[0].set_title("Equity curves (start = 1, log scale)")
    (eq / eq.cummax() - 1).plot(ax=ax[1], legend=False)
    ax[1].set_title("Drawdowns")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "baseline_equity.png", dpi=130)
    print(f"Scratch figure saved to {C.FIG_DIR / 'baseline_equity.png'}")

    if args.save:
        from mvm.engine.experiment import save_run
        save_run(
            name=args.save,
            table=table,
            fig=None if args.no_chart else fig,
            console_text=report,
            note=args.note,
            period=(daily.index[0], daily.index[-1]),
            data_dates=(adj.index[0], adj.index[-1]),
            comparison=comparison,
            extra={"sharpe": D.CASH_NOTE, "average_members": round(average_members, 1),
                   "first_decision": C.FIRST_DECISION, "french_correlation": round(french_corr, 3)},
        )

    plt.show()


if __name__ == "__main__":
    main()
