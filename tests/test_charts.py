"""Tests for the pictures: the amounts they show and where the labels go (made-up returns)."""
import numpy as np
import pandas as pd
import pytest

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


def test_the_pictures_are_drawn_from_the_saved_replay(tmp_path, monkeypatch, capsys):
    days = pd.bdate_range("2013-01-03", "2026-11-30").drop("2024-01-02")
    rng = np.random.default_rng(0)
    after_costs = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), 6)), index=days, columns=[*CH.LABELS, "RSP"])
    after_costs.to_csv(tmp_path / "after_costs.csv", index_label="date")
    monkeypatch.setattr(CH, "REPLAY", tmp_path)
    monkeypatch.setattr(CH, "DOCS", tmp_path / "docs")
    CH.main()
    assert (tmp_path / "docs" / "ten_thousand.png").read_bytes().startswith(b"\x89PNG")
    ridge = 10_000 * (1 + after_costs["Ridge"]).prod()
    assert f"${ridge:,.0f}" in capsys.readouterr().out
