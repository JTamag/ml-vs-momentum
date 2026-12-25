"""Why picking winners fails: what ridge and LightGBM were really doing, 2013 to November 2026.

Nothing is trained or chosen here. This script takes what the earlier runs saved (the replay's daily
results and picks, and ridge's weights) and answers three questions, in results/explain/:

    hidden_bet.csv       What did they bet on? Each model's daily return minus equal weight, before
                         costs, is explained by a linear regression on six known styles: Kenneth
                         French's daily five factors and momentum. A style's share of the gap is the
                         model's weight on it times the style's average return. The parts are in points
                         a year: average days times 252, not compounded, so that they add up.
    random_pickers.csv   Did they beat luck? Every month, 1,000 pickers each draw 50 of that month's
                         members at random. against_luck.csv has the models and momentum, measured the
                         same way, and how many of the pickers each one beat.
    ridge_weights.csv    What did ridge learn? Its weight on each input, every December.

It is not an experiment, so it gets no number. The random pickers need every member's return in every
month up to the end, so this script reads prices from 2024 on, like the replay.

Run: python -m mvm.experiments.explain   less than a minute; refuses if git has uncommitted changes
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from mvm import config as C
from mvm.engine import baseline as B
from mvm.engine import experiment as E
from mvm.engine import inference as I
from mvm.engine import walkforward as WF
from mvm.experiments import replay as RP
from mvm.sources import data as D
from mvm.sources import universe as U

FACTOR_FILES = ["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"]
STYLES = {"Mkt-RF": "Whole market", "SMB": "Small companies", "HML": "Cheap companies",
          "RMW": "Profitable companies", "CMA": "Companies that invest little", "Mom": "Recent winners"}
UNEXPLAINED, COSTS, TOTAL = "Unexplained", "Extra trading costs", "Total"
POINTS_A_YEAR = 252 * 100               # turns an average daily return into points a year
PICKERS = 1000
SEED = 0


# The hidden bet

def style_returns() -> pd.DataFrame:
    """What each style earned, on the days that both of Kenneth French's files have."""
    files = [D.parse_french_daily(D.french_text(D.FRENCH_FOLDER + name)) for name in FACTOR_FILES]
    return pd.concat(files, axis=1, join="inner")[list(STYLES)].rename(columns=STYLES).dropna()


def hidden_bet(gap: pd.Series, extra_costs: pd.Series, styles: pd.DataFrame, chunk: int = 500) -> pd.DataFrame:
    """One model's average gap to equal weight, split into parts that add up to the total.

    gap is the model's daily return before costs minus equal weight's, and extra_costs is what the
    model paid each day on top of equal weight's costs. The regression's constant is what the styles
    leave unexplained. Every part is in points a year, with the 90% range from repeating the whole
    regression on resampled days. A bet on a style is real only if the range of its weight leaves out
    zero; the other parts have no weight, so for them the range of the part itself counts.
    """
    days = gap.index.intersection(styles.index)
    n = len(days)
    x, y, paid = (daily.loc[days].to_numpy() for daily in (styles, gap, extra_costs))

    def split(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The styles' weights and all the parts, for each sample of days (one sample per line of rows)."""
        style, own = x[rows], y[rows]
        style_mean, own_mean = style.mean(axis=1), own.mean(axis=1)
        style = style - style_mean[:, None]
        turned = style.transpose(0, 2, 1)
        weights = np.linalg.solve(turned @ style, turned @ (own - own_mean[:, None])[:, :, None])[:, :, 0]
        shares, costs = weights * style_mean, -paid[rows].mean(axis=1)
        parts = [shares, own_mean - shares.sum(axis=1), costs, own_mean + costs]
        return weights, np.column_stack(parts) * POINTS_A_YEAR

    def with_range(name: str, actual: np.ndarray, resampled: list, index: list) -> pd.DataFrame:
        low, high = np.percentile(np.vstack(resampled), [I.LOW, I.HIGH], axis=0)
        return pd.DataFrame({name: actual[0], f"{name}_low": low, f"{name}_high": high}, index=index)

    weights, points = split(np.arange(n)[None])
    starts = I.block_starts(n, resamples=I.RESAMPLES)
    resampled = [split(I.resampled_days(starts[lo:lo + chunk], n)) for lo in range(0, len(starts), chunk)]
    all_weights, all_points = zip(*resampled)
    out = with_range("points", points, all_points, [*styles.columns, UNEXPLAINED, COSTS, TOTAL])
    out = with_range("weight", weights, all_weights, list(styles.columns)).reindex(out.index).join(out)
    low, high = (out[f"weight_{end}"].fillna(out[f"points_{end}"]) for end in ("low", "high"))
    out["real"] = (low > 0) | (high < 0)
    return out.rename_axis("part")


# The random pickers

def yearly(growth, months: int):
    """The yearly return behind a total growth over so many months."""
    return growth ** (12 / months) - 1


def random_pickers(monthly: pd.DataFrame, top_n: int, pickers: int = PICKERS, seed: int = SEED) -> pd.Series:
    """The yearly return of each picker, who draws top_n different members at random every month and holds
    them equally weighted. monthly has one row per month: each member's return, NaN for everyone else."""
    rng = np.random.default_rng(seed)
    growth = np.ones(pickers)
    for _, month in monthly.iterrows():
        returns = np.tile(month.dropna().to_numpy(), (pickers, 1))
        growth *= 1 + rng.permuted(returns, axis=1)[:, :top_n].mean(axis=1)       # each picker's own shuffle
    return pd.Series(yearly(growth, len(monthly)), name="yearly_return",
                     index=pd.RangeIndex(1, pickers + 1, name="picker"))


def against_luck(monthly: pd.DataFrame, picks: dict[str, pd.Series], pickers: pd.Series) -> pd.DataFrame:
    """Each strategy's yearly return, measured like the pickers' from the stocks it held each month, and
    how many of the pickers it beat."""
    own = {name: yearly(np.prod([1 + monthly.loc[d, stocks.loc[d]].mean(skipna=False) for d in monthly.index]),
                        len(monthly)) for name, stocks in picks.items()}
    return pd.DataFrame({"yearly_return": own, "pickers_beaten": {name: int((pickers < r).sum())
                                                                  for name, r in own.items()}}).rename_axis("strategy")


def load_picks(prices: pd.DataFrame, members: pd.DataFrame) -> dict[str, pd.Series]:
    """The stocks each strategy held after each decision day: the models' as the replay kept them, and
    momentum's, which it did not keep, decided again by the same function."""
    kept = pd.read_csv(E.RESULTS / "replay" / "picks.csv", parse_dates=["decision"])
    out = {model: kept[kept["model"] == model].set_index("decision")["stocks"].str.split() for model in RP.MODEL_RUNS}
    W = B.target_weights(prices, list(prices.columns), C.TOP_N, C.LOOKBACK, C.SKIP, members=members)
    out["Momentum"] = pd.Series({d: list(W.columns[W.loc[d] > 0]) for d in W.dropna(how="all").index})
    return out


# What ridge learned

def ridge_weights() -> pd.DataFrame:
    """Ridge's weight on each input, one row per December, as saved by experiment 4 and the final check."""
    old, new = (json.loads((E.RESULTS / run / "config_snapshot.json").read_text(encoding="utf-8"))
                for run in (RP.MODEL_RUNS["Ridge"], "final_check"))
    saved = {**old["ridge_weights"], **new["models"]["Ridge"]["learnt"]}
    return pd.DataFrame.from_dict(saved, orient="index").rename_axis("retrained")


# The run

def report(bets: pd.DataFrame, pickers: pd.Series, luck: pd.DataFrame, weights: pd.DataFrame, about: dict) -> str:
    """The text to print and save."""
    parts = pd.DataFrame({
        "weight": ["" if pd.isna(r.weight) else f"{r.weight:+.2f} [{r.weight_low:+.2f}, {r.weight_high:+.2f}]"
                   for r in bets.itertuples()],
        "points a year": [f"{r.points:+.1f} [{r.points_low:+.1f}, {r.points_high:+.1f}]" for r in bets.itertuples()],
        "real": np.where(bets["real"], "yes", "no")}, index=bets.index)
    low, middle, high = pickers.quantile([0.05, 0.5, 0.95])
    return "\n".join([
        "Why picking winners fails: what ridge and LightGBM were really doing. Nothing is trained here.",
        "",
        "1. The hidden bet: each model's daily return minus equal weight, split into known styles",
        f"{about['bet_days']:,} days, {about['bet_first_day']} to {about['bet_last_day']}. Points a year are average "
        "days times 252, not compounded, so that they add up.",
        "A weight above zero is a bet on that style, below zero a bet against it. Real: the 90% range leaves out",
        f"zero (for a style, the range of its weight; {I.RESAMPLES:,} resamples of {I.BLOCK_DAYS}-day blocks, "
        f"seed {I.SEED}).",
        *(f"\n{model}\n{parts.loc[model].to_string()}" for model in RP.MODEL_RUNS),
        "",
        f"2. Against luck: {len(pickers):,} pickers draw {C.TOP_N} of each month's members at random (seed {SEED})",
        f"{about['months']} months, decided from {about['first_decision']} to {about['last_decision']}, before costs.",
        f"The middle picker made {middle:.1%} a year, and 9 in 10 made between {low:.1%} and {high:.1%}.",
        *(f"  {r.Index}: {r.yearly_return:.1%} a year, more than {r.pickers_beaten} of the {len(pickers):,} pickers"
          for r in luck.itertuples()),
        "",
        "3. What ridge learned: its weight on each input, every December",
        weights.rename(index=lambda day: day[:4]).T.to_string(float_format="{:+.3f}".format),
    ])


def main() -> None:
    RP.refuse_unless_ready("this run")
    before, after = (pd.read_csv(E.RESULTS / "replay" / f"{file}.csv", index_col="date", parse_dates=True)
                     for file in ("before_costs", "after_costs"))
    gaps, extra = (daily.sub(daily["Equal weight"], axis=0) for daily in (before, before - after))
    styles = style_returns()
    bets = pd.concat({model: hidden_bet(gaps[model], extra[model], styles) for model in RP.MODEL_RUNS}, names=["model"])
    bet_days = before.index.intersection(styles.index)

    first, end = RP.PERIODS[0][0], RP.PERIODS[-1][1]                              # the same days as the replay
    adj, _, members = (x.loc[:end] for x in D.load_panel(final=True))
    last_day, bankrupt = B.departures(members, U.exit_reasons())
    decisions = WF.decision_days(adj.index, first)
    monthly = WF.forward_returns(adj, decisions, last_day=last_day, bankrupt=bankrupt)
    monthly = monthly.where(WF.eligible(adj, members, decisions))
    pickers = random_pickers(monthly, C.TOP_N)
    luck = against_luck(monthly, load_picks(adj, members), pickers)
    weights = ridge_weights()

    about = {"bet_first_day": str(bet_days[0].date()), "bet_last_day": str(bet_days[-1].date()),
             "bet_days": len(bet_days), "factor_files": FACTOR_FILES, "styles": STYLES,
             "block_days": I.BLOCK_DAYS, "resamples": I.RESAMPLES, "range_seed": I.SEED,
             "first_decision": str(monthly.index[0].date()), "last_decision": str(monthly.index[-1].date()),
             "last_month": str(monthly.index[-1].to_period("M") + 1), "months": len(monthly),
             "pickers": PICKERS, "picker_seed": SEED, "top_n": C.TOP_N,
             "ridge_weights_from": [RP.MODEL_RUNS["Ridge"], "final_check"],
             "run_date": date.today().isoformat(), "git_commit": E._git("rev-parse", "--short", "HEAD"),
             "data_fingerprint": E._data_fingerprint()}
    text = report(bets, pickers, luck, weights, about)
    folder = E.RESULTS / "explain"
    folder.mkdir(exist_ok=True)
    for file, table in {"hidden_bet": bets, "random_pickers": pickers, "against_luck": luck,
                        "ridge_weights": weights}.items():
        table.to_csv(folder / f"{file}.csv", float_format="%.8g")
    (folder / "config_snapshot.json").write_text(json.dumps(about, indent=2), encoding="utf-8")
    (folder / "output.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
