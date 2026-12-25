"""Tests for the coverage count: missing member-days by year."""
import pandas as pd

from mvm.sources import coverage as V


def test_missing_member_days_are_counted_by_year():
    days = pd.bdate_range("2012-12-24", "2013-01-04")   # 6 weekdays in 2012, 4 in 2013
    members = pd.DataFrame({"A": True, "B": True, "C": False}, index=days)
    dates = {"A": days, "B": days[days.year == 2012], "C": days}
    available = V.availability(dates, days, ["A", "B", "C"])
    out = V.coverage_by_year(available, members)
    assert out.loc[2012, ["member_days", "missing"]].tolist() == [12, 0]
    assert out.loc[2013, ["member_days", "missing"]].tolist() == [8, 4]   # B has no 2013 prices
    assert out.loc[2013, "passes"] == "NO" and out.loc[2012, "passes"] == "yes"


def test_limits_follow_the_plan():
    assert V.limit_for(2010) == 0.10
    assert V.limit_for(2013) == 0.02 and V.limit_for(2023) == 0.02
    assert pd.isna(V.limit_for(2025))


def test_two_members_with_one_price_history_are_found():
    import numpy as np
    days = pd.bdate_range("2010-01-04", "2011-12-30")
    rng = np.random.default_rng(0)
    base = 50 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
    other = 50 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
    share_class = base * np.cumprod(1 + rng.normal(0, 0.004, len(days)))   # GOOG and GOOGL
    adj = pd.DataFrame({"OLD": base, "NEW": base * 3, "CLASS_C": share_class, "OTHER": other,
                        "LATER": base}, index=days)
    members = pd.DataFrame(True, index=days, columns=adj.columns)
    members["LATER"] = days >= "2012-01-01"          # never a member while OLD was
    out = V.same_histories(adj, members)
    assert out[["company_a", "company_b"]].values.tolist() == [["OLD", "NEW"]]
    assert out["same_share"].iloc[0] == 1.0


def test_the_coverage_chart_is_saved(tmp_path):
    by_year = pd.DataFrame({"missing_share": [0.08, 0.01, 0.001], "limit": [0.10, 0.02, float("nan")]},
                           index=pd.Index([2008, 2013, 2024], name="year"))
    V.save_chart(by_year, tmp_path / "docs" / "chart.png")
    assert (tmp_path / "docs" / "chart.png").stat().st_size > 10_000
