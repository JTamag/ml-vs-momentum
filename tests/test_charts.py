"""Tests for the pictures: the amounts they show, their titles and where the labels go (made-up results)."""
import importlib
import itertools
import json

import matplotlib.colors
import matplotlib.text
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from mvm import charts as CH
from mvm.engine import features as F


def test_ten_thousand_dollars_grow_by_each_days_return():
    days = pd.DatetimeIndex(["2023-12-28", "2023-12-29", "2024-01-03"])
    after_costs = pd.DataFrame(0.0, index=days, columns=[*CH.LABELS, "RSP"])
    after_costs["Ridge"] = [0.10, -0.50, 0.20]
    money = CH.growth(after_costs)
    assert [str(day.date()) for day in money.index] == ["2023-12-27", "2023-12-28", "2023-12-29",
                                                        "2024-01-02", "2024-01-03"]
    assert money["Ridge"].tolist() == pytest.approx([10_000, 11_000, 5_500, 5_500, 6_600])   # 2 January: 0%
    assert list(money.columns) == list(CH.LABELS)


def test_labels_that_would_overlap_are_pushed_apart_equally():
    assert CH.spread([50, 10, 49], gap=5) == pytest.approx([10, 47, 52])
    crowded = CH.spread([1, 2, 3, 4], gap=10)
    assert np.diff(crowded) == pytest.approx([10, 10, 10]) and np.mean(crowded) == pytest.approx(2.5)


def numbers_on(fig):
    return [text.get_text() for text in fig.axes[0].texts]


def test_every_bar_carries_its_number_and_a_bar_below_zero_has_room():
    fig = CH.danger_staircase(pd.Series([0.191, 0.222, 0.249, 0.294, 0.388], index=range(1, 6)))
    assert numbers_on(fig) == ["19%", "22%", "25%", "29%", "39%"]
    link = pd.Series([0.2, -0.1, 0.3, 0.0, 0.1, 0.25] * 2, index=range(1, 13))
    fig = CH.three_month_pattern(link)
    assert numbers_on(fig)[:4] == ["0.20", "-0.10", "0.30", "0.00"]
    assert fig.axes[0].get_ylim()[0] < -0.1 and fig.axes[0].get_ylim()[1] > 0.3


def test_the_numbers_on_neighbouring_bars_do_not_touch():
    wide = pd.Series(0.44, index=range(1, 6))
    for fig in (CH.three_month_pattern(pd.Series(-0.02, index=range(1, 13))),   # a minus sign takes the most room
                CH.danger_two_periods(wide, wide)):
        FigureCanvasAgg(fig).draw()
        edges = [text.get_window_extent() for ax in fig.axes for text in ax.texts]
        gaps = [right.x0 - left.x1 for left, right in zip(edges, edges[1:])]
        assert min(gaps) * 72 / fig.dpi > 5                                     # points; a digit is about 8 wide


def test_two_periods_share_one_scale_and_the_title_follows_the_numbers():
    before = pd.Series([0.19, 0.22, 0.25, 0.29, 0.40], index=range(1, 6))
    fig = CH.danger_two_periods(before, 2 * before)
    left, right = fig.axes
    assert [text.get_text() for text in left.texts] == ["19%", "22%", "25%", "29%", "40%"]
    assert [text.get_text() for text in right.texts] == ["38%", "44%", "50%", "58%", "80%"]
    for taller in (fig, CH.danger_two_periods(2 * before, before)):              # the right half, then the left one
        scales = [ax.get_ylim() for ax in taller.axes]
        assert scales[0] == scales[1] and scales[0][0] == 0 and scales[0][1] > 0.80
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["2013 to 2023", "2024 to November 2026"]
    assert fig.texts[0].get_text() == "Both times, the feared stocks swung most"
    changed = CH.danger_two_periods(before, before.replace(0.22, 0.41))         # the second group swung most
    assert changed.texts[0].get_text() == "The feared stocks did not always swing most"


def test_the_main_picture_has_four_staircases_and_its_title_follows_the_numbers():
    flat, rising = pd.Series([0.155, 0.121, 0.106, 0.116, 0.114]), pd.Series([0.19, 0.22, 0.25, 0.29, 0.40])
    winners, swings = [flat, 1.5 * flat], [rising, 1.2 * rising]
    fig = CH.main_picture(winners, swings)
    assert [[text.get_text() for text in ax.texts] for ax in fig.axes] == [
        ["16%", "12%", "11%", "12%", "11%"], ["23%", "18%", "16%", "17%", "17%"],
        ["19%", "22%", "25%", "29%", "40%"], ["23%", "26%", "30%", "35%", "48%"]]
    colors = [{matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches} for ax in fig.axes]
    assert colors == [{CH.BLUE}, {CH.BLUE}, {CH.ORANGE}, {CH.ORANGE}]
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["2013 to 2023", "2024 to November 2026"] * 2
    assert [[ax.get_xticklabels()[k].get_text() for k in (0, 4)] for ax in fig.axes[1:3]] == [
        ["Liked\nleast", "Liked\nmost"], ["Least\nfeared", "Most\nfeared"]]
    places = [ax.get_position() for ax in fig.axes]
    assert places[0].y0 == places[1].y0 > places[2].y1 and places[0].x0 == places[2].x0 < places[1].x0   # two rows
    at = {text.get_text(): text.get_position()[1] for text in fig.texts}
    for row, name, meaning in ((places[0], "Picking winners", "What each group earned a year, before trading costs"),
                               (places[2], "Spotting danger", "How much prices swung, up or down, as a yearly rate")):
        assert at[name] > at[meaning] > row.y1                                      # each row under its own heading
        assert (at[name] - at[meaning]) * fig.get_figheight() * 72 > 1.4 * 16       # room for a taller font
    assert places[0].y0 > at["Spotting danger"]
    for left, right in (fig.axes[:2], fig.axes[2:]):
        assert left.get_ylim() == right.get_ylim() and left.get_ylim()[0] == 0      # each row has one scale
    assert_readable(fig, [text for text in fig.findobj(matplotlib.text.Text) if text.get_visible()])

    def title(winners, swings):
        return CH.main_picture(winners, swings).texts[0].get_text()

    assert title(winners, swings) == "The model can spot danger, but not winners"
    almost = pd.Series([0.19, 0.22, 0.25, 0.40, 0.29])                           # the fourth group is the highest
    assert title([flat, almost], swings) == "The model can spot danger, but not winners"
    for other in ((winners, [rising, almost]), (winners, [flat, rising]),        # danger missed once
                  ([flat, rising], swings), ([rising, flat], swings)):           # winners found once
        assert title(*other) == "What the stocks did after the model ranked them"


def test_every_third_month_is_orange():
    fig = CH.three_month_pattern(pd.Series(0.1, index=range(1, 13)))
    colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in fig.axes[0].patches]
    assert [month for month, color in enumerate(colors, 1) if color == CH.ORANGE] == [3, 6, 9, 12]
    assert set(colors) == {CH.ORANGE, CH.GREY}


PARTS = ["Whole market", "Small companies", "Cheap companies", "Profitable companies", "Companies that invest little",
         "Recent winners", "Unexplained", "Extra trading costs", "Total"]


def made_up_bets(ridge_low=-3.0, lightgbm_low=-4.0):
    """Two models' parts in points a year. Both unexplained parts start at the given low ends."""
    models = [("Ridge", [2.1, -0.4, 0.3, -0.04, 0.0, -1.4, -1.1, -2.9, -3.4], ridge_low),
              ("LightGBM", [1.2, -0.3, -0.1, -0.9, 0.2, -0.4, -2.3, -3.5, -6.1], lightgbm_low)]
    tables = {}
    for model, points, low in models:
        table = pd.DataFrame({"points": points, "points_low": np.subtract(points, 1.0)}, index=PARTS)
        table.loc["Unexplained", "points_low"] = low
        tables[model] = table.assign(real=[k % 2 == 0 for k in range(9)])
    return pd.concat(tables, names=["model", "part"])


def boxes(fig, texts):
    """Where each text ends up in the picture, after drawing it."""
    FigureCanvasAgg(fig).draw()
    return [text.get_window_extent() for text in texts if text.get_text()]


def assert_readable(fig, texts):
    """Every text lies inside the picture and none touches another."""
    places = boxes(fig, texts)
    assert all(fig.bbox.contains(p.x0, p.y0) and fig.bbox.contains(p.x1, p.y1) for p in places)
    assert not any(a.overlaps(b) for a, b in itertools.combinations(places, 2))


def test_every_computer_draws_with_the_same_font():
    """Even if its own settings name another one: a taller font made the headings of the main picture touch."""
    with matplotlib.rc_context({"font.family": "DejaVu Serif"}):
        importlib.reload(CH)
        assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]


def test_the_hidden_bets_carry_their_numbers_and_a_real_one_is_blue():
    fig = CH.hidden_bet(made_up_bets(), "October 2026")
    left, right = fig.axes
    assert [text.get_text() for text in left.texts] == ["+2.1", "-0.4", "+0.3", "0.0", "0.0", "-1.4", "-1.1", "-2.9",
                                                        "-3.4"]
    assert [ax.get_title() for ax in fig.axes] == ["Ridge", "LightGBM"]
    for ax in fig.axes:
        colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches]
        assert colors == [CH.BLUE, CH.GREY] * 4 + [CH.BLUE]
        assert [text.get_color() for text in ax.texts] == [CH.BLUE, CH.SOFT_INK] * 4 + [CH.BLUE]
        assert ax.get_ylim()[0] > ax.get_ylim()[1]                              # the first part is on top
        zero = ax.transData.transform((0, 0))[0]
        assert not any(box.x0 <= zero <= box.x1 for box in boxes(fig, ax.texts))   # no number on the zero line
    assert left.get_xlim() == right.get_xlim()
    names = left.get_yticklabels()
    assert [name.get_text().replace("\n", " ") for name in names] == PARTS
    assert_readable(fig, [*names, *left.texts, *right.texts, *fig.texts, left.title, right.title])
    assert "January 2013 to October 2026" in fig.texts[1].get_text()


def test_only_an_unexplained_part_surely_above_zero_counts_as_skill():
    title = lambda *lows: CH.hidden_bet(made_up_bets(*lows), "October 2026").texts[0].get_text()
    assert title(-0.1, -0.1) == "Neither model shows skill of its own"
    assert title(0.1, -0.1) == "Only Ridge shows skill of its own"
    assert title(-0.1, 0.1) == "Only LightGBM shows skill of its own"
    assert title(0.1, 0.1) == "Both models show skill of their own"


PICKERS = pd.Series(np.random.default_rng(5).normal(0.125, 0.010, 1000))


def hill(**yearly_returns):
    """The made-up pickers, around 12.5% a year, and strategies with the given yearly returns."""
    luck = pd.DataFrame({"yearly_return": yearly_returns})
    luck["pickers_beaten"] = [int((PICKERS < own).sum()) for own in luck["yearly_return"]]
    return CH.random_pickers(PICKERS, luck, "October 2026")


def test_the_hill_holds_every_picker_and_each_line_says_how_many_it_beat():
    fig = hill(Ridge=0.114, LightGBM=0.090, Momentum=0.170)
    ax = fig.axes[0]
    inside = [((PICKERS >= bar.get_x()) & (PICKERS < bar.get_x() + 0.0025)).sum() for bar in ax.patches]
    assert sum(inside) == 1000
    assert [bar.get_height() for bar in ax.patches] == pytest.approx(np.divide(inside, max(inside)))
    assert {name.get_text(): beat.get_text() for name, beat in zip(ax.texts[::2], ax.texts[1::2])} == {
        "Ridge": f"beat {(PICKERS < 0.114).sum()} of 1,000", "LightGBM": "beat 0 of 1,000",
        "Momentum": "beat 1,000 of 1,000"}
    lines = {line.get_xdata()[0]: line.get_color() for line in ax.lines}
    assert lines == {0.114: CH.BLUE, 0.090: CH.BLUE, 0.170: CH.INK}


def test_the_labels_beside_the_lines_never_touch_whatever_the_order():
    for returns in itertools.permutations((0.100, 0.114, 0.144)):
        fig = hill(**dict(zip(("Ridge", "LightGBM", "Momentum"), returns)))
        assert_readable(fig, [*fig.axes[0].texts, *fig.texts, *fig.axes[0].get_xticklabels()[1:-1]])
    close = hill(Ridge=0.1250, LightGBM=0.1251, Momentum=0.1252)                # all three at the top of the hill
    assert_readable(close, [*close.axes[0].texts, *close.texts])
    top_of_the_hill = close.axes[0].transData.transform((0, 1))[1]
    assert all(box.y0 > top_of_the_hill for box in boxes(close, close.axes[0].texts))


def test_the_title_of_the_hill_follows_the_numbers():
    title = lambda ridge, lightgbm: hill(Ridge=ridge, LightGBM=lightgbm, Momentum=0.13).texts[0].get_text()
    assert title(0.11, 0.10) == "Most random pickers beat both models"
    assert title(0.14, 0.10) == "Most random pickers beat only LightGBM"
    assert title(0.11, 0.14) == "Most random pickers beat only Ridge"
    assert title(0.14, 0.15) == "Both models beat most random pickers"


def test_ridge_likes_in_blue_avoids_in_orange_and_ignores_in_white():
    assert list(CH.INPUTS) == F.INPUTS                                          # every input has a plain name
    weights = pd.DataFrame(0.0, index=[f"{year}-12-31" for year in range(2012, 2026)], columns=F.INPUTS)
    weights.loc["2012-12-31", "ret_12m"] = 0.02
    weights.loc["2025-12-31", "volume_trend"] = -0.04
    fig = CH.what_ridge_learned(weights)
    ax = fig.axes[0]
    FigureCanvasAgg(fig).draw()
    colors = ax.collections[0].get_facecolor().reshape(10, 14, 4)
    halfway_to_blue = (1 + np.array(matplotlib.colors.to_rgba(CH.BLUE))) / 2    # half as strong as the strongest
    assert colors[9, 13] == pytest.approx(matplotlib.colors.to_rgba(CH.ORANGE), abs=0.005)
    assert colors[0, 0] == pytest.approx(halfway_to_blue, abs=0.005)
    colors[0, 0] = colors[9, 13] = 1
    assert (colors == 1).all()                                                  # everything else is pure white
    assert ax.get_ylim() == (10, 0) and ax.get_yticklabels()[0].get_text() == "Up over 12 months"
    assert [label.get_text() for label in ax.get_xticklabels()] == ["2012", "2015", "2018", "2021", "2024"]
    assert_readable(fig, [*fig.texts, *ax.get_yticklabels(), *ax.get_xticklabels()])


def test_the_industry_staircase_is_blue_and_its_title_follows_the_numbers():
    rising = pd.Series([0.06, 0.10, 0.13, 0.16, 0.20], index=range(1, 6))
    title = {}
    for name, numbers in {"rising": rising, "not rising": rising.replace(0.10, 0.21), "falling": -rising}.items():
        fig = CH.winners_staircase(numbers)
        ax = fig.axes[0]
        assert numbers_on(fig) == [f"{100 * number:.0f}%" for number in numbers]
        assert {matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches} == {CH.BLUE}
        assert_readable(fig, [*fig.texts, *ax.texts, *ax.get_xticklabels()])
        title[name] = fig.texts[0].get_text()
    assert title["rising"] == "The industries ridge liked most rose most"
    assert title["not rising"] == title["falling"] == "Ridge's favourite industries did not rise most"


@pytest.mark.parametrize("headline", ["Ridge beat 12-month momentum too.", "12-month momentum kept up with ridge.",
                                      "12-month momentum beat ridge."])
def test_ridge_stands_beside_both_kinds_of_momentum_and_the_title_is_the_headline(headline):
    sharpe = pd.Series({"Equal weight (with costs)": 0.65, "Momentum, 12 months (no costs)": 0.99,
                        "Ridge (20 bps)": 0.93, "LightGBM (20 bps)": 0.87, "Momentum (with costs)": 0.67,
                        "Momentum, 12 months (with costs)": 0.7})
    fig = CH.longer_momentum(sharpe, headline)
    ax = fig.axes[0]
    assert fig.texts[0].get_text() + "." == headline
    assert numbers_on(fig) == ["0.93%", "0.70%", "0.67%", "0.65%"]                    # after costs, ridge first
    assert [name.get_text() for name in ax.get_xticklabels()] == ["Ridge", "12-month\nmomentum", "6-month\nmomentum",
                                                                  "Every group\nequally"]
    assert [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches] == [CH.BLUE] + 3 * [CH.GREY]
    assert_readable(fig, [*fig.texts, *ax.texts, *ax.get_xticklabels()])


@pytest.mark.parametrize("ridges, low, high, headline, note", [
    ((0.45, 0.51), -0.10, 0.22, "No sign that company financials help.", "Could be luck"),
    ((0.45, 0.45), 0.0, 0.20, "No sign that company financials help.", "Could be luck"),
    ((0.95, 1.02), 0.01, 0.20, "Ridge picks winners once it sees company financials.", "Likely more than luck"),
    ((0.21, 0.55), 0.10, 0.50, "Company financials helped ridge, but not enough.", "Likely more than luck"),
    ((0.15, -0.12), -0.40, -0.01, "Company financials made ridge worse.", "Likely more than luck"),
    ((-0.31, -0.24), -0.20, 0.35, "No sign that company financials help.", "Could be luck")])
def test_ridge_with_financials_stands_beside_ridge_and_the_note_says_whether_luck_could_do_it(ridges, low, high,
                                                                                              headline, note):
    sharpe = pd.Series({"Equal weight (with costs)": 0.65, "Ridge + financials (no costs)": 0.99,
                        "Ridge + financials (20 bps)": ridges[1], "Ridge (20 bps)": ridges[0],
                        "LightGBM (20 bps)": 0.33, "Momentum (with costs)": 0.57})
    fig = CH.with_financials(sharpe, pd.Series({"sharpe_low": low, "sharpe_high": high}), headline,
                             "2024 to November 2026")
    ax = fig.axes[0]
    assert fig.texts[0].get_text() + "." == headline
    assert fig.texts[1].get_text().endswith("after trading costs, 2024 to November 2026")
    assert numbers_on(fig) == [f"{ridges[0]:.2f}%", f"{ridges[1]:.2f}%", "0.57%", "0.65%", note]
    assert [name.get_text() for name in ax.get_xticklabels()] == ["Ridge", "Ridge with\nfinancials", "Momentum",
                                                                  "Every stock\nequally"]
    assert [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches] == [CH.GREY, CH.BLUE] + 2 * [CH.GREY]
    assert_readable(fig, [*fig.texts, *ax.texts, *ax.get_xticklabels()])
    bracket = ax.transData.transform(np.column_stack(ax.lines[-1].get_data()))[:, 1].min()
    assert all(box.y1 < bracket for box in boxes(fig, ax.texts)[:2]) and boxes(fig, ax.texts)[4].y0 > bracket


def made_up_decades(scores=(0.05, 0.13, 0.12, 0.07, 0.08, 0.03, 0.01, -0.02)):
    scores = pd.Series(scores, index=pd.Index([f"{year}s" for year in range(1950, 2030, 10)], name="decade"))
    return pd.DataFrame({"months": 120, "score": scores, "low": scores - 0.05, "high": scores + 0.04})


@pytest.mark.parametrize("headline", ["The edge is still there.", "The edge is weaker, but not gone.",
                                      "The edge is gone."])
def test_every_decade_has_its_score_and_range_and_the_title_is_the_headline(headline):
    fig = CH.by_decade(made_up_decades(), headline)
    ax = fig.axes[0]
    assert fig.texts[0].get_text() + "." == headline
    assert numbers_on(fig) == ["0.05", "0.13", "0.12", "0.07", "0.08", "0.03", "0.01", "-0.02",
                               "Looked at before", "The real test"]
    assert {matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches} == {CH.BLUE}
    ranges = [line[:, 1].tolist() for line in ax.collections[0].get_segments()]
    assert ranges[0] == pytest.approx([0.00, 0.09]) and ranges[-1] == pytest.approx([-0.07, 0.02])
    assert [name.get_text() for name in ax.get_xticklabels()][4:6] == ["1990s", "2000s"]
    assert ax.lines[-1].get_xdata()[0] == 4.5                   # the real test starts between them
    assert_readable(fig, [*fig.texts, *ax.texts, *ax.get_xticklabels()])
    ends = ax.transData.transform([(0, 0.09), (7, -0.07)])[:, 1]
    first, last = boxes(fig, ax.texts)[0], boxes(fig, ax.texts)[7]
    assert first.y0 > ends[0] and last.y1 < ends[1]             # the numbers stand beyond the thin lines


def test_momentums_line_adds_up_every_months_gap_and_its_title_follows_the_numbers():
    months = pd.period_range("1927-01", "2026-10", freq="M").astype(str)
    gap = pd.Series(np.where(months < "2000", 0.0065, 0.0005), index=months)
    periods = pd.DataFrame({"points": [7.8, 0.6], "low": [4.0, -5.0], "high": [11.0, 6.0]},
                           index=["1927 to 1999", "since 2000"])
    fig = CH.momentum_line(gap, periods)
    ax = fig.axes[0]
    x, y = ax.lines[0].get_data()
    assert (x[0], y[0], len(x)) == (1927, 0, 1199) and x[-1] == pytest.approx(2026 + 10 / 12)
    assert y[-1] == pytest.approx(876 * 0.65 + 322 * 0.05) and y[list(x).index(2000)] == pytest.approx(876 * 0.65)
    assert numbers_on(fig) == ["+7.8 points", "a year,\n1927 to 1999", "+0.6 points", "a year\nsince 2000"]
    assert fig.texts[0].get_text() == "Momentum paid for decades, then went flat"
    assert_readable(fig, [*fig.texts, *ax.get_xticklabels(), *ax.texts])
    periods.loc["since 2000", "low"] = 0.1
    assert CH.momentum_line(gap, periods).texts[0].get_text() == "Momentum did not go flat after 2000"


def test_the_pictures_are_drawn_from_the_saved_results(tmp_path, monkeypatch, capsys):
    for name in ("RETURNS", "RETURNS_FINAL", "REPLAY", "DANGER", "DANGER_FINAL", "EXPLAIN", "INDUSTRIES",
                 "INDUSTRIES_FINAL", "INDUSTRIES_12", "FINANCIALS", "FINANCIALS_FINAL"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(CH, name, tmp_path / name)
    monkeypatch.setattr(CH, "DOCS", tmp_path / "docs")
    days = pd.bdate_range("2013-01-03", "2026-11-30").drop("2024-01-02")
    rng = np.random.default_rng(0)
    after_costs = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), 6)), index=days, columns=[*CH.LABELS, "RSP"])
    after_costs.to_csv(tmp_path / "REPLAY" / "after_costs.csv", index_label="date")
    old, new, other = ({"fifths_before_costs": {f"fifth {k}": earned for k in range(1, 6)}}
                       for earned in (0.11, 0.12, 0.13))
    for name, saved in {"RETURNS": old, "RETURNS_FINAL": {"models": {"LightGBM": other, "Ridge": new}}}.items():
        (tmp_path / name / "config_snapshot.json").write_text(json.dumps(saved), encoding="utf-8")
    for name, real_swing in {"DANGER": 0.2, "DANGER_FINAL": 0.3}.items():
        fifths = pd.DataFrame({"fifth": range(1, 6), "real_swing": real_swing, "big_falls": 0.01})
        fifths.to_csv(tmp_path / name / "fifths.csv", index=False)
    pattern = pd.DataFrame({"months_before": range(1, 13), "link": 0.1})
    pattern.to_csv(tmp_path / "DANGER" / "three_month_pattern.csv", index=False)
    made_up_bets().to_csv(tmp_path / "EXPLAIN" / "hidden_bet.csv")
    pd.Series(rng.normal(0.125, 0.01, 1000), index=pd.RangeIndex(1, 1001, name="picker"), name="yearly_return").to_csv(
        tmp_path / "EXPLAIN" / "random_pickers.csv")
    luck = pd.DataFrame({"yearly_return": [0.11, 0.10, 0.14], "pickers_beaten": [70, 6, 930]},
                        index=pd.Index(["Ridge", "LightGBM", "Momentum"], name="strategy"))
    luck.to_csv(tmp_path / "EXPLAIN" / "against_luck.csv")
    pd.DataFrame(0.01, index=pd.Index(["2012-12-31", "2013-12-31"], name="retrained"), columns=F.INPUTS).to_csv(
        tmp_path / "EXPLAIN" / "ridge_weights.csv")
    (tmp_path / "EXPLAIN" / "config_snapshot.json").write_text(
        json.dumps({"bet_last_day": "2026-10-30", "last_month": "2026-09"}), encoding="utf-8")
    pd.DataFrame({"fifth": range(1, 6), "Ridge": 0.1, "LightGBM": 0.4}).to_csv(
        tmp_path / "INDUSTRIES" / "fifths.csv", index=False)
    decades = pd.concat({"LightGBM": made_up_decades([0.4] * 8), "Ridge": made_up_decades([0.1] * 8)}, names=["model"])
    decades.to_csv(tmp_path / "INDUSTRIES_FINAL" / "by_decade.csv")
    (tmp_path / "INDUSTRIES_FINAL" / "config_snapshot.json").write_text('{"headline": "The edge is gone."}', "utf-8")
    strategies = ["Ridge (20 bps)", "Momentum, 12 months (with costs)", "Momentum (with costs)",
                  "Equal weight (with costs)"]
    pd.DataFrame({"strategy": strategies, "cagr": 0.9, "sharpe": [0.4, 0.3, 0.2, 0.1]}).to_csv(
        tmp_path / "INDUSTRIES_12" / "stats.csv", index=False)
    (tmp_path / "INDUSTRIES_12" / "config_snapshot.json").write_text('{"headline": "Ridge beat it."}', "utf-8")
    strategies = ["Ridge (20 bps)", "Ridge + financials (20 bps)", *strategies[2:]]
    for name, more, headline in (("FINANCIALS", 0, "They help."), ("FINANCIALS_FINAL", 1, "Not any more.")):
        pd.DataFrame({"strategy": strategies, "cagr": 0.9, "sharpe": np.add([0.5, 0.6, 0.7, 0.8], more)}).to_csv(
            tmp_path / name / "stats.csv", index=False)
        pd.DataFrame({"strategy": strategies[1], "versus": [strategies[2], strategies[0]], "sharpe_low": -0.3,
                      "sharpe_high": [0.2, 0.1 + more]}).to_csv(tmp_path / name / "comparison.csv", index=False)
        (tmp_path / name / "config_snapshot.json").write_text(json.dumps({"headline": headline}), "utf-8")
    gap = pd.DataFrame({"month": ["1999-11", "1999-12", "2000-01"], "gap": [0.03, 0.01, 0.02]})
    gap.to_csv(tmp_path / "INDUSTRIES_FINAL" / "winners_minus_losers.csv", index=False)
    pd.DataFrame({"period": ["1927 to 1999", "since 2000"], "points": 1.0, "low": -1.0, "high": 2.0}).to_csv(
        tmp_path / "INDUSTRIES_FINAL" / "momentum_by_period.csv", index=False)
    drawn_from, two_periods = [], CH.danger_two_periods
    monkeypatch.setattr(CH, "danger_two_periods", lambda *both: drawn_from.extend(both) or two_periods(*both))
    staircase = CH.winners_staircase
    monkeypatch.setattr(CH, "winners_staircase", lambda one: drawn_from.append(one) or staircase(one))
    decade_bars, given = CH.by_decade, []
    monkeypatch.setattr(CH, "by_decade", lambda *both: given.extend(both) or decade_bars(*both))
    longer, eleven = CH.longer_momentum, []
    monkeypatch.setattr(CH, "longer_momentum", lambda *both: eleven.extend(both) or longer(*both))
    two_ridges, twelve = CH.with_financials, []
    monkeypatch.setattr(CH, "with_financials", lambda *four: twelve.append(four) or two_ridges(*four))
    main_picture, four = CH.main_picture, []
    monkeypatch.setattr(CH, "main_picture", lambda *both: four.extend(itertools.chain(*both)) or main_picture(*both))
    ends = {}
    for name in ("hidden_bet", "random_pickers"):
        draw = getattr(CH, name)
        monkeypatch.setattr(CH, name, lambda *args, name=name, draw=draw: ends.update({name: args[-1]}) or draw(*args))

    CH.main()
    drawn = sorted((tmp_path / "docs").iterdir())
    assert [p.name for p in drawn] == ["by_decade.png", "danger_2013_2023.png", "danger_two_periods.png",
                                       "hidden_bet.png", "longer_momentum.png", "main.png", "momentum_line.png",
                                       "random_pickers.png", "ten_thousand.png", "three_month_pattern.png",
                                       "what_ridge_learned.png", "winners_1950_1999.png", "with_financials.png",
                                       "with_financials_2024_2026.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in drawn)
    assert [set(shown) for shown in four] == [{0.11}, {0.12}, {0.2}, {0.3}]      # ridge's winners, then danger
    assert [set(shown) for shown in drawn_from] == [{0.2}, {0.3}, {0.1}]         # old years, newest years, ridge
    assert ends == {"hidden_bet": "October 2026", "random_pickers": "September 2026"}
    assert set(given[0]["score"]) == {0.1} and given[1] == "The edge is gone."   # ridge's decades
    assert eleven[0].tolist() == [0.4, 0.3, 0.2, 0.1] and eleven[1] == "Ridge beat it."
    for (sharpe, against_ridge, *words), more, expected in zip(twelve, (0, 1), (
            ["They help.", "2016 to 2023"], ["Not any more.", "2024 to November 2026"]), strict=True):
        assert sharpe[strategies].tolist() == pytest.approx([0.5 + more, 0.6 + more, 0.7 + more, 0.8 + more])
        assert against_ridge["sharpe_high"] == 0.1 + more and words == expected  # against ridge, not momentum
    ridge = 10_000 * (1 + after_costs["Ridge"]).prod()
    assert f"${ridge:,.0f}" in capsys.readouterr().out
