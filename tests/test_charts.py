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


def test_every_third_month_is_orange():
    fig = CH.three_month_pattern(pd.Series(0.1, index=range(1, 13)))
    colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in fig.axes[0].patches]
    assert [month for month, color in enumerate(colors, 1) if color == CH.ORANGE] == [3, 6, 9, 12]
    assert set(colors) == {CH.ORANGE, CH.GREY}


def test_the_pictures_are_drawn_from_the_saved_results(tmp_path, monkeypatch, capsys):
    for name in ("REPLAY", "DANGER", "DANGER_FINAL"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(CH, name, tmp_path / name)
    monkeypatch.setattr(CH, "DOCS", tmp_path / "docs")
    days = pd.bdate_range("2013-01-03", "2026-11-30").drop("2024-01-02")
    rng = np.random.default_rng(0)
    after_costs = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), 6)), index=days, columns=[*CH.LABELS, "RSP"])
    after_costs.to_csv(tmp_path / "REPLAY" / "after_costs.csv", index_label="date")
    for name, real_swing in {"DANGER": 0.2, "DANGER_FINAL": 0.3}.items():
        fifths = pd.DataFrame({"fifth": range(1, 6), "real_swing": real_swing, "big_falls": 0.01})
        fifths.to_csv(tmp_path / name / "fifths.csv", index=False)
    pattern = pd.DataFrame({"months_before": range(1, 13), "link": 0.1})
    pattern.to_csv(tmp_path / "DANGER" / "three_month_pattern.csv", index=False)
    drawn_from, two_periods = [], CH.danger_two_periods
    monkeypatch.setattr(CH, "danger_two_periods", lambda *both: drawn_from.extend(both) or two_periods(*both))

    CH.main()
    drawn = sorted((tmp_path / "docs").iterdir())
    assert [p.name for p in drawn] == ["danger_2013_2023.png", "danger_two_periods.png", "ten_thousand.png",
                                       "three_month_pattern.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in drawn)
    assert [set(swing) for swing in drawn_from] == [{0.2}, {0.3}]                # the older years, then the newest
    ridge = 10_000 * (1 + after_costs["Ridge"]).prod()
    assert f"${ridge:,.0f}" in capsys.readouterr().out
