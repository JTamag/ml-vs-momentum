"""Draws the pictures in docs/ from the saved results, all in one style.

Every picture has one message, written as its title in plain words, on a white background with no
grid and with text that is large enough for a phone. Blue is for picking winners, orange for danger
and grey for the rest.

Run: python -m mvm.charts   reads the saved results of the experiments, the final runs, replay.py and
                            explain.py; needs no prices or keys
"""
from __future__ import annotations

import json
import textwrap

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter

from mvm import config as C

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8c8c8c"
INK, SOFT_INK, AXIS = "#191919", "#666666", "#c2c2c2"       # main text, other text, axis lines
matplotlib.rcParams["font.family"] = "DejaVu Sans"            # comes with matplotlib, so every computer has it
DOCS = C.ROOT / "docs"
RETURNS = C.ROOT / "results" / "exp_004_ridge"
RETURNS_FINAL = C.ROOT / "results" / "final_check"
REPLAY = C.ROOT / "results" / "replay"
DANGER = C.ROOT / "results" / "exp_007_danger"
DANGER_FINAL = C.ROOT / "results" / "danger_final"
EXPLAIN = C.ROOT / "results" / "explain"
INDUSTRIES = C.ROOT / "results" / "exp_009_industries"
INDUSTRIES_FINAL = C.ROOT / "results" / "industries_final"
INDUSTRIES_12 = C.ROOT / "results" / "exp_011_industries_momentum_12"
FINANCIALS = C.ROOT / "results" / "exp_012_with_financials"
FINANCIALS_FINAL = C.ROOT / "results" / "with_financials_final"

START_MONEY = 10_000
FINAL_CHECK = pd.Timestamp("2024-01-02")                     # the day between the two runs
MODELS = ["Ridge", "LightGBM"]
LABELS = {"SPY": "S&P 500 (SPY)", "Equal weight": "Equal weight", "Momentum": "Momentum",
          "Ridge": "Ridge", "LightGBM": "LightGBM"}
INPUTS = {"ret_12m": "Up over 12 months", "ret_6m": "Up over 6 months", "ret_3m": "Up over 3 months",
          "ret_1m": "Up last month", "volatility": "Swings a lot", "beta": "Moves with the market",
          "max_gain": "Big one-day jump", "from_high": "Near its yearly high",
          "trading_value": "Traded a lot", "volume_trend": "Trading is picking up"}


def new_picture(title: str, subtitle: str, height: float = 5.6, size: float = 19) -> Figure:
    """A white picture with only its title and the lines below it, in the shared style. height is in inches and size,
    the title's, in points."""
    fig = Figure(figsize=(7.2, height), facecolor="white")
    fig.text(0.03, 1 - 0.196 / height, title, fontsize=size, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 1 - 0.616 / height, subtitle, fontsize=14, color=SOFT_INK, va="top", linespacing=1.35)
    return fig


def new_chart(title: str, subtitle: str, box: tuple, size: float = 19) -> tuple:
    """An empty chart in the shared style. box is the plot's (left, bottom, width, height), as
    shares of the picture."""
    fig = new_picture(title, subtitle, size=size)
    return fig, add_plot(fig, box)


def add_plot(fig: Figure, box: tuple):
    """A plot with only a grey line below it, and names without tick marks."""
    ax = fig.add_axes(box)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, labelsize=14, labelcolor=SOFT_INK, pad=6)
    return ax


def spread(heights: list[float], gap: float) -> list[float]:
    """Label heights in rising order, neighbours pushed apart equally until gap separates them."""
    heights = sorted(heights)
    for _ in range(200):
        for i in range(len(heights) - 1):
            push = max(0.0, gap - (heights[i + 1] - heights[i])) / 2
            heights[i] -= push
            heights[i + 1] += push
    return heights


def growth(after_costs: pd.DataFrame) -> pd.DataFrame:
    """What $10,000 became, day by day. The day between the two runs counts as 0%."""
    daily = after_costs[list(LABELS)].copy()
    daily.loc[FINAL_CHECK] = 0.0
    money = START_MONEY * (1 + daily.sort_index()).cumprod()
    money.loc[money.index[0] - pd.offsets.BDay(1)] = START_MONEY          # the day everything was bought
    return money.sort_index()


def ten_thousand(after_costs: pd.DataFrame) -> Figure:
    """What $10,000 became with each strategy, after costs."""
    money = growth(after_costs)
    first, last = money.index[0], money.index[-1]
    amounts = money.iloc[-1].sort_values()
    fig, ax = new_chart("The two models made the least money",
                        "What $10,000 became after trading costs,\nJanuary 2013 to November 2026",
                        box=(0.135, 0.085, 0.585, 0.68))

    # Each line, a dot at its end, and its name and final amount beside it
    label_at = last + pd.Timedelta(days=300)
    text = {"textcoords": "offset points", "fontsize": 15, "color": INK, "annotation_clip": False}
    for (name, amount), height in zip(amounts.items(), spread(list(amounts), gap=9_000)):
        color, front = (BLUE, 3) if name in MODELS else (GREY, 2)
        ax.plot(money.index, money[name], color=color, lw=1.6, zorder=front)
        ax.plot(last, amount, "o", color=color, ms=6, clip_on=False, zorder=4)
        ax.plot([last, label_at], [amount, height], color=AXIS, lw=1, clip_on=False, zorder=1)
        ax.annotate(LABELS[name], (label_at, height), (5, 2), va="bottom", **text)
        ax.annotate(f"${round(amount, -2):,.0f}", (label_at, height), (5, 0), va="top", fontweight="bold", **text)

    text["fontsize"] = 14
    key_at = first + pd.Timedelta(days=130)
    for color, meaning, height in [(BLUE, "The two models", 65_000), (GREY, "Simple strategies", 58_500)]:
        ax.plot(key_at, height, "s", color=color, ms=9)
        ax.annotate(meaning, (key_at, height), (11, 0), va="center", **text)
    ax.axvline(FINAL_CHECK, color=SOFT_INK, lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.annotate("Final check starts", (FINAL_CHECK, 0), (-7, 10), ha="right", **{**text, "color": SOFT_INK})

    ax.set(xlim=(first, last), ylim=(0, 70_000), yticks=range(0, 70_000, 20_000))
    ax.yaxis.set_major_formatter(lambda dollars, _: f"${dollars:,.0f}")
    years = range(2014, 2027, 3)
    ax.set_xticks([pd.Timestamp(year, 1, 2) for year in years], [str(year) for year in years])
    return fig


def bars(ax, heights: pd.Series, colors, number: str, lows=None, highs=None, size: int | None = None) -> None:
    """One bar for each entry of heights: its name below, its number on it, and so no scale. With lows and
    highs, a thin line on each bar shows its range, and the number stands beyond the line's end."""
    places = range(len(heights))
    ax.bar(places, heights, width=0.76, color=colors)
    ax.axhline(0, color=AXIS, lw=1, clip_on=False)
    ax.spines["bottom"].set_visible(False)
    if lows is None:
        lows = highs = heights
    else:
        ax.vlines(places, lows, highs, color=INK, lw=1.5)
    size = size or (15 if len(heights) < 8 else 12)
    for place, height, bottom, top in zip(places, heights, lows, highs):
        up = height >= 0
        ax.annotate(number.format(height), (place, top if up else bottom), (0, 5 if up else -5),
                    textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=size,
                    fontweight="bold", color=INK)
    low, high = min(0, lows.min()), max(0, highs.max())
    room = 0.12 * (high - low)                                  # for the numbers beyond the bars
    ax.set(yticks=[], ylim=(low - room * (low < 0), high + room), xlim=(-0.5, len(heights) - 0.5))
    ax.set_xticks(places, heights.index)


def danger_bars(ax, real_swing: pd.Series) -> None:
    """One orange bar for each fifth of the model's ranking, from the least to the most feared."""
    bars(ax, real_swing.set_axis(["Least\nfeared", "", "", "", "Most\nfeared"]), ORANGE, "{:.0%}")


def winner_bars(ax, yearly_return: pd.Series) -> None:
    """One blue bar for each fifth of the model's ranking, from the least to the most liked."""
    bars(ax, yearly_return.set_axis(["Liked\nleast", "", "", "", "Liked\nmost"]), BLUE, "{:.0%}")


def two_periods(fig: Figure, draw, both: list[pd.Series], bottom: float, height: float, pad: float = 10) -> None:
    """The same five groups in 2013 to 2023 and in the newest years, side by side on one scale. pad is the
    space between the plots and the years above them, in points."""
    plots = [add_plot(fig, (left, bottom, 0.45, height)) for left in (0.03, 0.52)]
    for ax, heights, years in zip(plots, both, ("2013 to 2023", "2024 to November 2026")):
        draw(ax, heights)
        ax.set_title(years, loc="left", fontsize=15, color=INK, pad=pad)
    lows, highs = zip(*(ax.get_ylim() for ax in plots))
    for ax in plots:
        ax.set_ylim(min(lows), max(highs))


def main_picture(winners: list[pd.Series], swings: list[pd.Series]) -> Figure:
    """The picture on top of the README: what the S&P 500 stocks in each fifth of ridge's two rankings did next,
    in both periods. The title follows the numbers: ridge spots danger if the most feared fifth swung most both
    times, and winners if the most liked fifth earned most at least once."""
    danger, luck = ([group.idxmax() == group.index[-1] for group in both] for both in (swings, winners))
    fig = new_picture("The model can spot danger, but not winners" if all(danger) and not any(luck) else
                      "What the stocks did after the model ranked them",
                      "Each month it sorted the S&P 500 stocks into five equal groups.\n"
                      "Rising bars mean it knew something, flat bars mean it guessed", height=8.6)
    for name, meaning, top in (("Picking winners", "What each group earned a year, before trading costs", 0.838),
                               ("Spotting danger", "How much prices swung, up or down, as a yearly rate", 0.425)):
        fig.text(0.03, top, name, fontsize=16, fontweight="bold", color=INK, va="top")
        fig.text(0.03, top - 0.038, meaning, fontsize=14, color=SOFT_INK, va="top")
    two_periods(fig, winner_bars, winners, bottom=0.522, height=0.192, pad=17)
    two_periods(fig, danger_bars, swings, bottom=0.072, height=0.23, pad=17)
    return fig


def danger_staircase(real_swing: pd.Series) -> Figure:
    """How much the stocks in each fifth of the model's ranking really swung, on average."""
    fig, ax = new_chart("The stocks the model feared swung most",
                        "How much prices really swung in the next month, as a yearly\n"
                        "rate, S&P 500 stocks in five equal groups, 2013 to 2023",
                        box=(0.03, 0.13, 0.94, 0.62))
    danger_bars(ax, real_swing)
    return fig


def danger_two_periods(before: pd.Series, newest: pd.Series) -> Figure:
    """The same bars for 2013 to 2023 and for the newest years, side by side on one scale. The title
    follows the numbers: it says "both times" only if the most feared group swung most in both."""
    both_times = all(swing.idxmax() == swing.index[-1] for swing in (before, newest))
    fig = new_picture("Both times, the feared stocks swung most" if both_times else
                      "The feared stocks did not always swing most",
                      "How much prices really swung in the next month, as a\n"
                      "yearly rate, S&P 500 stocks in five equal groups")
    two_periods(fig, danger_bars, [before, newest], bottom=0.13, height=0.55)
    return fig


def three_month_pattern(link: pd.Series) -> Figure:
    """How well the swing of each of the last 12 months goes with next month's."""
    fig, ax = new_chart("Stocks swing again every third month",
                        "How much each past month tells about next month's swing,\n"
                        "beyond the stock's usual swing (0 = nothing), 2013 to 2023",
                        box=(0.03, 0.15, 0.94, 0.60))
    bars(ax, link, [ORANGE if month % 3 == 0 else GREY for month in link.index], "{:.2f}")
    ax.set_xlabel("Months before", fontsize=14, color=SOFT_INK, labelpad=6)
    return fig


def hidden_bet(bets: pd.DataFrame, end: str) -> Figure:
    """Each model's gap to equal weight, split into its bets on known styles, what they leave unexplained
    and the extra trading costs. The numbers have the colour of their bar, which can be too thin to see. The
    title follows the numbers: a model shows skill of its own only if the 90% range of its unexplained part is
    fully above zero."""
    skilled = [model for model in MODELS if bets.loc[(model, "Unexplained"), "points_low"] > 0]
    title = ["Neither model shows skill of its own", f"Only {' '.join(skilled)} shows skill of its own",
             "Both models show skill of their own"][len(skilled)]
    fig, left = new_chart(title, "What made each model differ from owning every stock\n"
                                 f"equally, in points a year, January 2013 to {end}", box=(0.345, 0.095, 0.31, 0.63))
    right = add_plot(fig, (0.675, 0.095, 0.31, 0.63))
    low, high = min(0, bets["points"].min()), max(0, bets["points"].max())
    room = 0.45 * (high - low)                                  # for the numbers beyond the bars
    for ax, model in zip((left, right), MODELS):
        parts = bets.loc[model]
        places = range(len(parts))
        ax.axvline(0, color=AXIS, lw=1)
        ax.axhline(len(parts) - 1.5, color=AXIS, lw=1)          # the total is the sum of the rows above it
        ax.barh(places, parts["points"], height=0.7, color=np.where(parts["real"], BLUE, GREY), zorder=3)
        for place, points, real in zip(places, parts["points"].round(1), parts["real"]):
            ax.annotate(f"{points:+.1f}" if points else "0.0", (points, place), (5 if points >= 0 else -5, 0),
                        textcoords="offset points", ha="left" if points >= 0 else "right", va="center_baseline",
                        fontsize=14, fontweight="bold", color=BLUE if real else SOFT_INK)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(model, fontsize=15, color=INK, pad=4)
        ax.set(xticks=[], yticks=[], xlim=(low - room * (low < 0), high + room), ylim=(len(parts) - 0.5, -0.5))
    left.set_yticks(places, [textwrap.fill(part, 20) for part in parts.index], color=INK, linespacing=0.9)
    for x, color, meaning in [(0.36, BLUE, "Real"), (0.52, GREY, "Could be chance")]:
        fig.text(x, 0.043, "\u25a0", fontsize=17, color=color, va="center")
        fig.text(x + 0.035, 0.04, meaning, fontsize=14, color=SOFT_INK, va="center")
    return fig


def random_pickers(pickers: pd.Series, luck: pd.DataFrame, end: str) -> Figure:
    """The hill of the random pickers' yearly returns, with a line for each strategy and how many pickers it
    beat. The title follows the numbers."""
    behind = [model for model in MODELS if luck.loc[model, "pickers_beaten"] < len(pickers) / 2]
    title = ["Both models beat most random pickers", f"Most random pickers beat only {' '.join(behind)}",
             "Most random pickers beat both models"][len(behind)]
    fig, ax = new_chart(title, f"{len(pickers):,} pickers who each drew 50 random stocks every month:\n"
                               f"yearly return before costs, January 2013 to {end}", box=(0.03, 0.09, 0.94, 0.66))
    step = 0.0025                                               # a quarter of a point for each bar
    edges = np.arange(np.floor(pickers.min() / step), pickers.max() / step + 1) * step
    heights = np.histogram(pickers, edges)[0]
    ax.bar(edges[:-1], heights / heights.max(), width=0.9 * step, align="edge", color=AXIS)

    # The lowest strategy's label goes left of its line, the highest one's right, and the middle one's on top
    lines = luck.sort_values("yearly_return")
    low, high = edges[0], edges[-1]
    for _ in range(50):                                         # widen until the outer labels fit
        room = 0.28 * (high - low)
        low, high = min(low, lines["yearly_return"].iloc[0] - room), max(high, lines["yearly_return"].iloc[-1] + room)
    for (name, line), side in zip(lines.iterrows(), ("right", "center", "left")):
        top, text_at, shift = (1.42, 1.45, 0) if side == "center" else (1.26, 1.04, 6 if side == "left" else -6)
        at = line["yearly_return"]
        ax.plot([at, at], [0, top], color=BLUE if name in MODELS else INK, lw=2.5)
        text = {"textcoords": "offset points", "ha": side, "va": "bottom", "fontsize": 14, "color": INK}
        ax.annotate(name, (at, text_at), (shift, 19), fontweight="bold", **text)
        ax.annotate(f"beat {line['pickers_beaten']:,.0f} of {len(pickers):,}", (at, text_at), (shift, 0), **text)
    ax.set(xlim=(low, high), ylim=(0, 1.75), yticks=[])
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def what_ridge_learned(weights: pd.DataFrame) -> Figure:
    """Ridge's weight on each input, every December: blue if it liked stocks that are high on it, orange if
    it avoided them, white if it ignored it."""
    fig, ax = new_chart("Ridge always avoided last month's winners",
                        "What ridge learned each December: stocks it liked are blue,\n"
                        "stocks it avoided are orange, and white means ignored", box=(0.355, 0.09, 0.615, 0.66))
    strongest = weights.abs().max().max()
    colors = LinearSegmentedColormap.from_list("avoided to liked", [ORANGE, "white", BLUE], N=257)   # 0 is white
    ax.pcolormesh(weights[list(INPUTS)].T, cmap=colors, vmin=-strongest, vmax=strongest)
    ax.set_ylim(len(INPUTS), 0)                                 # the first input on top
    ax.set_yticks(np.arange(len(INPUTS)) + 0.5, INPUTS.values(), color=INK)
    years = [day[:4] for day in weights.index]
    ax.set_xticks(np.arange(0, len(years), 3) + 0.5, years[::3])
    ax.spines[:].set_visible(True)
    ax.spines[:].set_color(AXIS)
    return fig


def winners_staircase(yearly_return: pd.Series) -> Figure:
    """What the industry groups in each fifth of ridge's ranking earned a year. The title follows the numbers:
    ridge's favourites rose most only if the last fifth earned more than every other one."""
    favourites_won = yearly_return.idxmax() == yearly_return.index[-1]
    fig, ax = new_chart("The industries ridge liked most rose most" if favourites_won else
                        "Ridge's favourite industries did not rise most",
                        "What US industries earned a year before trading costs, ranked by\n"
                        "ridge every month and split into five equal parts, 1950 to 1999", box=(0.03, 0.13, 0.94, 0.62))
    winner_bars(ax, yearly_return)
    return fig


def longer_momentum(sharpe: pd.Series, headline: str) -> Figure:
    """Ridge beside momentum over 12 and over 6 months on the industry groups: the Sharpe ratio, in plain words.
    The title is the headline of experiment 11, which the same ratios decide."""
    names = {"Ridge (20 bps)": "Ridge", "Momentum, 12 months (with costs)": "12-month\nmomentum",
             "Momentum (with costs)": "6-month\nmomentum", "Equal weight (with costs)": "Every group\nequally"}
    fig, ax = new_chart(headline.rstrip("."), "What each earned above cash for every 1% of ups and downs:\n"
                                              "US industries after trading costs, 1950 to 1999",
                        box=(0.03, 0.13, 0.94, 0.62))
    bars(ax, sharpe[list(names)].set_axis(list(names.values())), [BLUE, GREY, GREY, GREY], "{:.2f}%")
    return fig


def with_financials(sharpe: pd.Series, gap: pd.Series, headline: str, years: str) -> Figure:
    """Ridge without and with the company financials, momentum and equal weight: the Sharpe ratio, in plain words. The
    title is the headline of the run on those years. The note above the two ridges says whether luck could explain
    their gap: it could if the gap's 90% range includes zero."""
    names = {"Ridge (20 bps)": "Ridge", "Ridge + financials (20 bps)": "Ridge with\nfinancials",
             "Momentum (with costs)": "Momentum", "Equal weight (with costs)": "Every stock\nequally"}
    heights = sharpe[list(names)].set_axis(list(names.values()))
    fig, ax = new_chart(headline.rstrip("."), "What each earned above cash for every 1% of ups and downs:\n"
                                              f"S&P 500 stocks after trading costs, {years}",
                        box=(0.03, 0.13, 0.94, 0.62), size=19 if len(headline) < 45 else 16)
    bars(ax, heights, [GREY, BLUE, GREY, GREY], "{:.2f}%")
    low, high = ax.get_ylim()
    tall = high - low
    line = max(0, *heights.iloc[:2]) + 0.14 * tall              # above the numbers on the two bars
    ax.plot([0, 0, 1, 1], [line - 0.02 * tall, line, line, line - 0.02 * tall], color=SOFT_INK, lw=1.3)
    luck = gap["sharpe_low"] <= 0 <= gap["sharpe_high"]
    ax.annotate("Could be luck" if luck else "Likely more than luck", (0.5, line), (0, 4),
                textcoords="offset points", ha="center", va="bottom", fontsize=14, color=SOFT_INK)
    ax.set_ylim(low, max(high, line + 0.1 * tall))
    return fig


def by_decade(scores: pd.DataFrame, headline: str) -> Figure:
    """Ridge's average monthly score in each decade, with its 90% range. The title is the headline of the final
    run, which covers the decades from 2000 on."""
    fig, ax = new_chart(headline.rstrip("."), "How well ridge ranked US industries in each decade (0 = guessing).\n"
                                              "The thin lines show how far luck could move each score",
                        box=(0.03, 0.09, 0.94, 0.65))
    bars(ax, scores["score"], BLUE, "{:.2f}", scores["low"], scores["high"], size=15)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.13 * (high - low))                # room for the two notes
    border = sum(scores.index < "2000s") - 0.5
    ax.axvline(border, color=SOFT_INK, lw=1.3, ls=(0, (4, 3)))
    for note, side, shift in (("Looked at before", "right", -7), ("The real test", "left", 7)):
        ax.annotate(note, (border, 1), (shift, 0), xycoords=("data", "axes fraction"), textcoords="offset points",
                    ha=side, va="top", fontsize=14, color=SOFT_INK)
    return fig


def momentum_line(gap: pd.Series, periods: pd.DataFrame) -> Figure:
    """Large US winners minus large US losers, every month's gap added up. The title follows the numbers: the
    line went flat if the 90% range of the yearly gap since 2000 includes zero."""
    before, since = periods.loc["1927 to 1999"], periods.loc["since 2000"]
    flat = since["low"] <= 0 <= since["high"]
    fig, ax = new_chart("Momentum paid for decades, then went flat" if flat else "Momentum did not go flat after 2000",
                        "Big US companies that rose most over the last year, minus those\n"
                        "that rose least: every month's gap added up, in points", box=(0.09, 0.085, 0.88, 0.67))
    line = 100 * gap.cumsum()
    years = [int(month[:4]) + int(month[5:7]) / 12 for month in gap.index]                # the end of each month
    ax.plot([years[0] - 1 / 12, *years], [0, *line], color=BLUE, lw=2)
    ax.axvline(2000, color=SOFT_INK, lw=1.3, ls=(0, (4, 3)), zorder=1)
    for period, words, side, year, height in ((before, "a year,\n1927 to 1999", "right", 1963, 0.70),
                                              (since, "a year\nsince 2000", "left", 2001.5, 0.45)):
        note, at = {"textcoords": "offset points", "ha": side, "fontsize": 15}, (year, height * line.max())
        ax.annotate(f"{period['points']:+.1f} points", at, (0, 1), va="bottom", fontweight="bold", color=INK, **note)
        ax.annotate(words, at, (0, -1), va="top", color=SOFT_INK, **note)
    ax.set(xlim=(years[0] - 1 / 12, years[-1]), ylim=(min(0, line.min()), 1.06 * line.max()),
           xticks=range(1940, 2021, 20))
    ax.yaxis.set_major_locator(MultipleLocator(200))
    return fig


def snapshot(folder) -> dict:
    """The settings and the numbers that a run saved beside its tables."""
    return json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))


def main() -> None:
    after_costs = pd.read_csv(REPLAY / "after_costs.csv", index_col="date", parse_dates=True)
    fifths = pd.read_csv(DANGER / "fifths.csv", index_col="fifth")
    newest = pd.read_csv(DANGER_FINAL / "fifths.csv", index_col="fifth")
    pattern = pd.read_csv(DANGER / "three_month_pattern.csv", index_col="months_before")
    bets = pd.read_csv(EXPLAIN / "hidden_bet.csv", index_col=["model", "part"])
    pickers = pd.read_csv(EXPLAIN / "random_pickers.csv", index_col="picker")["yearly_return"]
    luck = pd.read_csv(EXPLAIN / "against_luck.csv", index_col="strategy")
    weights = pd.read_csv(EXPLAIN / "ridge_weights.csv", index_col="retrained")
    industries = pd.read_csv(INDUSTRIES / "fifths.csv", index_col="fifth")
    decades = pd.read_csv(INDUSTRIES_FINAL / "by_decade.csv", index_col=["model", "decade"])
    gap = pd.read_csv(INDUSTRIES_FINAL / "winners_minus_losers.csv", index_col="month")["gap"]
    periods = pd.read_csv(INDUSTRIES_FINAL / "momentum_by_period.csv", index_col="period")
    longer = pd.read_csv(INDUSTRIES_12 / "stats.csv", index_col="strategy")["sharpe"]
    about = snapshot(EXPLAIN)
    bets_end, pickers_end = (f"{pd.Timestamp(about[end]):%B %Y}" for end in ("bet_last_day", "last_month"))
    winners = [pd.Series(ridge["fifths_before_costs"])
               for ridge in (snapshot(RETURNS), snapshot(RETURNS_FINAL)["models"]["Ridge"])]
    pictures = {"main": main_picture(winners, [fifths["real_swing"], newest["real_swing"]]),
                "ten_thousand": ten_thousand(after_costs),
                "danger_2013_2023": danger_staircase(fifths["real_swing"]),
                "danger_two_periods": danger_two_periods(fifths["real_swing"], newest["real_swing"]),
                "three_month_pattern": three_month_pattern(pattern["link"]),
                "hidden_bet": hidden_bet(bets, bets_end),
                "random_pickers": random_pickers(pickers, luck, pickers_end),
                "what_ridge_learned": what_ridge_learned(weights),
                "winners_1950_1999": winners_staircase(industries["Ridge"]),
                "longer_momentum": longer_momentum(longer, snapshot(INDUSTRIES_12)["headline"]),
                "by_decade": by_decade(decades.loc["Ridge"], snapshot(INDUSTRIES_FINAL)["headline"]),
                "momentum_line": momentum_line(gap, periods)}
    for name, folder, years in (("with_financials", FINANCIALS, "2016 to 2023"),
                                ("with_financials_2024_2026", FINANCIALS_FINAL, "2024 to November 2026")):
        sharpe = pd.read_csv(folder / "stats.csv", index_col="strategy")["sharpe"]
        gaps = pd.read_csv(folder / "comparison.csv", index_col=["strategy", "versus"])
        pictures[name] = with_financials(sharpe, gaps.loc[("Ridge + financials (20 bps)", "Ridge (20 bps)")],
                                         snapshot(folder)["headline"], years)
    DOCS.mkdir(exist_ok=True)
    for name, fig in pictures.items():
        fig.savefig(DOCS / f"{name}.png", dpi=200)
    print(growth(after_costs).iloc[-1].map("${:,.0f}".format).to_string())
    print(f"Drew {', '.join(pictures)} in {DOCS}")


if __name__ == "__main__":
    main()
