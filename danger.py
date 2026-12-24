"""Danger: which S&P 500 stocks will swing the most next month?

A stock's swing over some days is the square root of its average squared daily return, times the
square root of 252 to make it a yearly rate. It measures how much the price jumps around, up or
down.

What is predicted: each stock's swing over the same days as walkforward.forward_returns, from the
close after one decision day to the close after the next. Only days with a price count, at least
15 of them, and so does the -100% day of a bankruptcy. The swings are ranked each month, like the
old labels.

Five rankings go through walkforward.walk_forward, with the same months and the same stocks:
    Ridge (22 inputs)         the main model, the only one that decides the headline: the ten inputs
                              in features.py and the stock's swing in each of the last 12 months
    Ridge (10 old inputs)     only the ten inputs in features.py
    LightGBM (22 inputs)      with the settings and seeds of experiment 5
    Same as last year         a simple guess: the swing of the last 252 days
    Standard formula (HAR)    a simple guess from textbooks: ridge on the swings of the last 5, 21,
                              63 and 252 days
Every input is ranked among that day's stocks and a missing one counts as the middle, so all five
rankings cover the same stocks.

The score is the rank correlation between a ranking and the real swings, each month, averaged. The
main model beats a simple guess only if the 90% range of the average monthly difference is fully
above zero.

Run: python danger.py       2013 to 2023; every run is saved as the next numbered experiment
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import baseline as B
import config as C
import data as D
import experiment as E
import features as F
import inference as I
import model as M
import report as R
import universe as U
import walkforward as WF

MIN_NEXT = 15                   # days with a price that next month's swing needs
MIN_PAST = 12                   # the same for the swing of a past month
WINDOW_SHARE = 0.8              # a window of days needs prices on 80% of them
MONTHS = [f"swing_m{k}" for k in range(1, 13)]                      # swing_m1 is the last month
WINDOWS = {"swing_5d": 5, "swing_21d": 21, "swing_63d": 63, "swing_252d": 252}
YEAR = "swing_252d"

MAIN, LGB = "Ridge (22 inputs)", "LightGBM (22 inputs)"
LAST_YEAR, FORMULA = "Same as last year", "Standard formula (HAR)"
RANKINGS = {                    # name: (its inputs, its model in model.py)
    MAIN: ([*F.INPUTS, *MONTHS], "ridge"),
    "Ridge (10 old inputs)": (F.INPUTS, "ridge"),
    LGB: ([*F.INPUTS, *MONTHS], "lgb"),
    LAST_YEAR: ([YEAR], None),                                      # no model: the input is the ranking
    FORMULA: (list(WINDOWS), "ridge"),
}
BLOCK_MONTHS = 6                # the 90% ranges resample blocks of 6 months
BIG_FALL = -0.20


# Swings

def daily_moves(prices: pd.DataFrame, last_day: dict | None = None, bankrupt=()) -> pd.DataFrame:
    """Each stock's return on the days that count towards a swing, NaN on every other day.

    A day counts if the stock has a price that day and an earlier one to compare it with. As in
    baseline.holding_returns, a company bought out stops after its last day in the index, and a
    bankruptcy loses 100% on the day after its last price; that day counts too.
    """
    returns, end = B.holding_returns(prices, last_day, bankrupt)
    before_the_end = prices.index.to_numpy()[:, None] <= pd.to_datetime(end).to_numpy()
    counts = prices.notna() & prices.ffill().shift().notna() & before_the_end
    return returns.where(counts | (returns == -1.0))


def swing(moves: pd.DataFrame, min_days: int) -> pd.Series:
    """Each stock's swing over the given days, NaN if fewer than min_days of them count."""
    return np.sqrt((moves ** 2).mean() * 252).where(moves.notna().sum() >= min_days)


def next_swings(moves: pd.DataFrame, decisions, delay: int = C.DELAY) -> pd.DataFrame:
    """For each decision: every stock's swing from the close after it to the close after the next one."""
    row = [moves.index.get_loc(d) for d in decisions]
    return pd.DataFrame({d: swing(moves.iloc[i + delay:j + delay], MIN_NEXT)
                         for d, i, j in zip(decisions, row, row[1:]) if j + delay <= len(moves)}).T


def past_swings(moves: pd.DataFrame, decisions) -> dict[str, pd.DataFrame]:
    """What is known at each decision's close, {input: decisions x stocks}: the swing in each of the
    last 12 months, from one month-end to the next, and over the last 5, 21, 63 and 252 days."""
    ends = B.month_end_dates(moves.index)
    row = [moves.index.get_loc(d) for d in ends]
    monthly = pd.DataFrame({d: swing(moves.iloc[i + 1:j + 1], MIN_PAST)
                            for d, i, j in zip(ends[1:], row, row[1:])}).T
    out = {name: monthly.shift(k).reindex(decisions) for k, name in enumerate(MONTHS)}
    for name, n in WINDOWS.items():
        out[name] = pd.DataFrame({d: swing(moves.loc[:d].iloc[-n:], int(n * WINDOW_SHARE)) for d in decisions}).T
    return out


# The test

def study(prices: pd.DataFrame, dollar_volume: pd.DataFrame, members: pd.DataFrame | None, market: pd.Series,
          last_day: dict | None = None, bankrupt=(), first: str = WF.FIRST_TEST, last: str = WF.LAST_TEST) -> dict:
    """The five rankings through the walk-forward test, for the decisions from first to last."""
    decisions = WF.decision_days(prices.index)
    allowed = WF.eligible(prices, members, decisions)
    moves = daily_moves(prices, last_day, bankrupt)
    real = next_swings(moves, decisions).where(allowed)
    labels = WF.rank_scale(real, allowed)
    past = past_swings(moves, decisions)
    features = F.Features(prices, dollar_volume, market, allowed, extra=past)

    def run(inputs, kind):
        """One ranking: its predictions, and the model fitted each December."""
        fit = getattr(M, f"fit_{kind}") if kind else lambda X, y: None
        predict = getattr(M, f"predict_{kind}") if kind else lambda model, X: X.iloc[:, 0]
        models = []

        def fit_and_keep(X, y):
            models.append(fit(X, y))
            return models[-1]

        return WF.walk_forward(fit_and_keep, predict, lambda d: features(d)[inputs], labels, decisions,
                               prices.index, first, last), models

    runs = {name: run(*how) for name, how in RANKINGS.items()}
    predictions = {name: predicted for name, (predicted, _) in runs.items()}
    scores = pd.DataFrame({name: WF.monthly_scores(p, labels) for name, p in predictions.items()})
    months = scores.index
    returns = WF.forward_returns(prices, decisions, last_day=last_day, bankrupt=bankrupt)
    fell = (returns <= BIG_FALL).astype(float).where(returns.notna())          # a missing return is no fall
    return {
        "real": real, "predictions": predictions, "models": {name: models for name, (_, models) in runs.items()},
        "scores": scores.rename_axis("decision"), "ranges": against_guesses(scores),
        "fifths": pd.DataFrame({"real_swing": by_fifth(predictions[MAIN], real).mean(),
                                "big_falls": by_fifth(predictions[MAIN], fell).mean()}),
        "feared": most_feared(predictions[MAIN], real),
        "pattern": three_month_pattern(past, real.loc[months]),
        "retrained": WF.retrain_days(decisions, first, last),
        "period": (prices.index[prices.index.get_loc(months[0]) + C.DELAY],
                   WF.known_on(decisions, prices.index)[months[-1]]),
        "ranked": int(allowed.loc[months].sum().sum()), "scored": int(real.loc[months].notna().sum().sum())}


def against_guesses(scores: pd.DataFrame) -> pd.DataFrame:
    """The main model's score minus each simple guess's: the average month and its 90% range."""
    rows = []
    for guess in (LAST_YEAR, FORMULA):
        average, low, high = I.mean_range(scores[MAIN] - scores[guess], BLOCK_MONTHS, I.RESAMPLES, I.SEED)
        rows.append({"ranking": MAIN, "versus": guess, "score_diff": average, "score_low": low, "score_high": high,
                     "block_months": BLOCK_MONTHS, "resamples": I.RESAMPLES, "seed": I.SEED})
    return pd.DataFrame(rows)


def headline(ranges: pd.DataFrame) -> str:
    """The sentence fixed before any result; a guess is beaten if the whole range is above zero."""
    beaten = ranges["score_low"] > 0
    if beaten.all():
        return "The model ranks next month's danger a little better than the simple guesses do."
    if beaten.any():
        won, lost = ranges.loc[beaten, "versus"].iloc[0], ranges.loc[~beaten, "versus"].iloc[0]
        return f"The model ranks next month's danger better than '{won}', but not better than '{lost}'."
    return "Danger can be predicted, but a simple guess does it just as well."


def by_fifth(predictions: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Each month's average of values in every fifth of the ranking, from 1 (the lowest scores) to 5."""
    out = {}
    for d in predictions.index.intersection(values.index):
        fifth = R.fifth_of(predictions.loc[d].dropna()) + 1
        out[d] = values.loc[d, fifth.index].groupby(fifth).mean()
    return pd.DataFrame(out).T.rename_axis(columns="fifth")


def most_feared(predictions: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Each December: the stock with the highest score, its real swing and the typical (median) stock's."""
    rows = {}
    for d in predictions.index.intersection(real.index):
        if d.month == 12:
            stock = predictions.loc[d].idxmax()
            rows[d] = {"stock": stock, "real_swing": real.loc[d, stock], "typical_swing": real.loc[d].median()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("decision")


def three_month_pattern(past: dict[str, pd.DataFrame], real: pd.DataFrame) -> pd.Series:
    """How well the swing of each of the last 12 months goes with next month's (real): their rank
    correlation each month, averaged. Both are first divided by the stock's swing over the last
    year, so a stock that is always wild is not mistaken for a pattern."""
    year = past[YEAR].loc[real.index]
    links = {k: WF.monthly_scores(past[name].loc[real.index] / year, real / year).mean()
             for k, name in enumerate(MONTHS, start=1)}
    return pd.Series(links, name="link").rename_axis("months_before")


# The experiment

def report(out: dict) -> tuple[pd.DataFrame, str]:
    """The table of scores, and the text to print and save."""
    stats = pd.DataFrame({name: R.ic_summary(s) for name, s in out["scores"].items()}).T
    stats = stats.rename(columns={"average": "score"}).rename_axis("ranking")
    fifths = pd.DataFrame({"average real swing": out["fifths"]["real_swing"].map("{:.1%}".format),
                           "fell 20% or more": out["fifths"]["big_falls"].map("{:.2%}".format)})
    percent = lambda x: "-" if pd.isna(x) else f"{x:.0%}"
    feared = out["feared"].assign(**{c: out["feared"][c].map(percent) for c in ("real_swing", "typical_swing")})
    start, end = out["period"]
    return stats, "\n".join([
        "Danger: which S&P 500 stocks will swing the most next month?",
        f"Main model: {MAIN}, retrained each December from {out['retrained'][0].date()} to "
        f"{out['retrained'][-1].date()} on earlier months only",
        f"Period: {start.date()} to {end.date()}, {len(out['scores'])} months; {out['scored']:,} of {out['ranked']:,} "
        f"stock-months are scored (the rest have fewer than {MIN_NEXT} days with a price)",
        "",
        "Score of each ranking (rank correlation with the real swings, each month, averaged):",
        *(f"  {name:<24}{score:.3f}" for name, score in stats["score"].items()),
        "",
        f"{MAIN} minus each simple guess, with 90% ranges ({I.RESAMPLES:,} resamples of "
        f"{BLOCK_MONTHS}-month blocks, seed {I.SEED}):",
        *(f"  vs {r.versus}: {r.score_diff:+.3f} [{r.score_low:+.3f}, {r.score_high:+.3f}]"
          for r in out["ranges"].itertuples()),
        f"Headline: {headline(out['ranges'])}",
        "",
        "Each fifth of the main model's ranking, from the least feared (1) to the most feared (5):",
        fifths.to_string(),
        "",
        "The stock the main model feared most each December, beside the typical stock:",
        feared.to_string(),
        "",
        "How well the swing of each past month goes with next month's (rank correlation, both divided by",
        "the last year's swing), from 1 to 12 months before:",
        "  " + "  ".join(f"{k}: {link:+.3f}" for k, link in out["pattern"].items()),
    ])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Danger: which stocks will swing the most next month?")
    parser.add_argument("--note", default="danger: next month's swing ranked by ridge with 22 inputs, 2013-2023",
                        help="one line: what this run is")
    args = parser.parse_args(argv)

    adj, dollar_volume, members = D.load_panel()
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    out = study(adj, dollar_volume, members, D.benchmark_prices(C.BENCHMARK), last_day, bankrupt)
    names = U.load_symbols().drop_duplicates("company_id", keep="last").set_index("company_id")["name"]
    out["feared"].insert(1, "name", out["feared"]["stock"].map(names))
    stats, text = report(out)

    retrained = [d.date().isoformat() for d in out["retrained"]]
    settings = {
        "predicts": "each stock's swing from the close after a decision to the close after the next one",
        "headline_model": MAIN, "headline": headline(out["ranges"]),
        "inputs": {name: inputs for name, (inputs, _) in RANKINGS.items()},
        "ridge_penalty": M.RIDGE_PENALTY, "delay_days": C.DELAY, "retrain_days": retrained,
        "min_days": {"next_month": MIN_NEXT, "past_month": MIN_PAST, "window_share": WINDOW_SHARE},
        "months_scored": len(out["scores"]),
        "stock_months": {"ranked": out["ranked"], "scored": out["scored"]},
        "ridge_weights": {d: {k: round(float(v), 4) for k, v in m.items()}
                          for d, m in zip(retrained, out["models"][MAIN])},
        "lightgbm_choices": {d: list(m.choice) for d, m in zip(retrained, out["models"][LGB])},
        "known_limitations": [
            "49 of 890 index companies have no free price data, mostly ones that left in 2008-2010",
            f"a stock with fewer than {MIN_NEXT} days with a price in the month has no score that month",
            "quick checks outside this repo had already looked at danger on 2013-2023 (log.md)"]}
    E.save_run("danger", stats, console_text=text, note=args.note, period=out["period"],
               data_dates=(adj.index[0], adj.index[-1]), comparison=out["ranges"], extra=settings,
               tables={"monthly_scores": out["scores"], "fifths": out["fifths"], "feared": out["feared"],
                       "three_month_pattern": out["pattern"].to_frame()})
    print("\n" + text)


if __name__ == "__main__":
    main()
