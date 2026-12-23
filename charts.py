"""Draws the pictures in docs/ from the saved results, all in one style.

Every picture has one message, written as its title in plain words, on a white background with no
grid and with text that is large enough for a phone. The models are blue and what they are
compared with is grey.

Run: python charts.py       reads results/replay/ (from python replay.py); needs no prices or keys
"""
from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

import config as C

BLUE, GREY = "#257de0", "#8c8c8c"
INK, SOFT_INK, AXIS = "#191919", "#666666", "#c2c2c2"       # main text, other text, axis lines
DOCS = C.ROOT / "docs"
REPLAY = C.ROOT / "results" / "replay"

START_MONEY = 10_000
FINAL_CHECK = pd.Timestamp("2024-01-02")                     # the day between the two runs
MODELS = ["Ridge", "LightGBM"]
LABELS = {"SPY": "S&P 500 (SPY)", "Equal weight": "Equal weight", "Momentum": "Momentum",
          "Ridge": "Ridge", "LightGBM": "LightGBM"}


def new_chart(title: str, subtitle: str, box: tuple) -> tuple:
    """An empty chart in the shared style. box is the plot's (left, bottom, width, height), as
    shares of the picture."""
    fig = Figure(figsize=(7.2, 5.6), facecolor="white")
    fig.text(0.03, 0.965, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.89, subtitle, fontsize=14, color=SOFT_INK, va="top", linespacing=1.35)
    ax = fig.add_axes(box)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, labelsize=14, labelcolor=SOFT_INK, pad=6)
    return fig, ax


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


def main() -> None:
    after_costs = pd.read_csv(REPLAY / "after_costs.csv", index_col="date", parse_dates=True)
    DOCS.mkdir(exist_ok=True)
    ten_thousand(after_costs).savefig(DOCS / "ten_thousand.png", dpi=200)
    print(growth(after_costs).iloc[-1].map("${:,.0f}".format).to_string())
    print(f"Drew {DOCS / 'ten_thousand.png'}")


if __name__ == "__main__":
    main()
