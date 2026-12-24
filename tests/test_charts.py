"""Tests for the pictures: the amounts they show and where the labels go (made-up returns)."""
import matplotlib.colors
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

import charts as CH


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
    fig = CH.three_month_pattern(pd.Series(-0.02, index=range(1, 13)))          # a minus sign takes the most room
    FigureCanvasAgg(fig).draw()
    edges = [text.get_window_extent() for text in fig.axes[0].texts]
    gaps = [right.x0 - left.x1 for left, right in zip(edges, edges[1:])]
    assert min(gaps) * 72 / fig.dpi > 5                                         # points; a digit is about 8 wide


def test_every_third_month_is_orange():
    fig = CH.three_month_pattern(pd.Series(0.1, index=range(1, 13)))
    colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in fig.axes[0].patches]
    assert [month for month, color in enumerate(colors, 1) if color == CH.ORANGE] == [3, 6, 9, 12]
    assert set(colors) == {CH.ORANGE, CH.GREY}


def test_the_pictures_are_drawn_from_the_saved_results(tmp_path, monkeypatch, capsys):
    days = pd.bdate_range("2013-01-03", "2026-11-30").drop("2024-01-02")
    rng = np.random.default_rng(0)
    after_costs = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), 6)), index=days, columns=[*CH.LABELS, "RSP"])
    after_costs.to_csv(tmp_path / "after_costs.csv", index_label="date")
    pd.DataFrame({"fifth": range(1, 6), "real_swing": 0.2, "big_falls": 0.01}).to_csv(tmp_path / "fifths.csv", index=False)
    pd.DataFrame({"months_before": range(1, 13), "link": 0.1}).to_csv(tmp_path / "three_month_pattern.csv", index=False)
    for folder in ("REPLAY", "DANGER"):
        monkeypatch.setattr(CH, folder, tmp_path)
    monkeypatch.setattr(CH, "DOCS", tmp_path / "docs")
    CH.main()
    drawn = sorted((tmp_path / "docs").iterdir())
    assert [p.name for p in drawn] == ["danger_2013_2023.png", "ten_thousand.png", "three_month_pattern.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in drawn)
    ridge = 10_000 * (1 + after_costs["Ridge"]).prod()
    assert f"${ridge:,.0f}" in capsys.readouterr().out
