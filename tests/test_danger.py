"""Tests for danger: what a swing is, which days it covers, no peeking, a planted pattern and the
saved run (made-up prices)."""
import functools
import json

import numpy as np
import pandas as pd
import pytest

import danger as DG
import features as F
import model as M
import walkforward as WF

DAYS = pd.bdate_range("2019-01-01", "2020-12-31")
WINDOW = dict(first="2010-12-31", last="2012-11-30")            # the test years of the made-up study


def made_up():
    """60 stocks, each with its own usual swing. Every third month, not the same one for all, a stock
    swings three times as much."""
    days = pd.bdate_range("2006-12-01", "2012-12-31")
    rng = np.random.default_rng(0)
    usual = rng.uniform(0.008, 0.025, 60)
    wild = ((days.year * 12 + days.month).to_numpy()[:, None] + np.arange(60)) % 3 == 0
    returns = rng.normal(0, 1, (len(days), 60)) * usual * np.where(wild, 3.0, 1.0)
    return pd.DataFrame(100 * np.cumprod(1 + returns.clip(-0.5, 0.5), axis=0), index=days,
                        columns=[f"S{i:02d}" for i in range(60)])


def study(prices, members=None, market=None, **exits):
    volume = pd.DataFrame(1e6, index=prices.index, columns=prices.columns)
    market = prices.mean(axis=1) if market is None else market
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                       # quick
        return DG.study(prices, volume, members, market, **exits, **WINDOW)


@pytest.fixture(scope="module")
def planted():
    prices = made_up()
    return prices, study(prices)


# Swings

def test_a_swing_is_the_root_of_the_average_squared_move_as_a_yearly_rate():
    moves = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.01, np.nan, -0.01]})
    out = DG.swing(moves, min_days=2)
    assert out["A"] == pytest.approx(np.sqrt((0.0001 + 0.0004 + 0.0009) / 3 * 252))
    assert out["B"] == pytest.approx(0.01 * np.sqrt(252))            # a day without a price is not a 0% day
    assert DG.swing(moves, min_days=3).isna().tolist() == [False, True]


def test_only_days_with_a_price_count_and_the_day_a_bankruptcy_loses_everything():
    days = pd.bdate_range("2020-01-01", periods=6)
    gone = np.nan
    prices = pd.DataFrame({"GAP": [100, gone, 110, 110, 121, 121], "NEW": [gone, gone, 100, 102, 102, 102],
                           "BUST": [100, 90, gone, gone, gone, gone], "BOUGHT": [100, 101, 101, 150, 150, 150]},
                          index=days)
    moves = DG.daily_moves(prices, last_day={"BOUGHT": days[2]}, bankrupt={"BUST"})
    expected = {"GAP": [gone, gone, 0.10, 0, 0.10, 0], "NEW": [gone, gone, gone, 0.02, 0, 0],
                "BUST": [gone, -0.10, -1.0, gone, gone, gone], "BOUGHT": [gone, 0.01, 0, gone, gone, gone]}
    pd.testing.assert_frame_equal(moves, pd.DataFrame(expected, index=days))


def test_next_months_swing_covers_the_same_days_as_next_months_return():
    decisions = WF.decision_days(DAYS, start="2019-01-31")
    for jump in DAYS[20:70]:                                         # one jump, tried on 50 days in a row
        prices = pd.DataFrame({"A": np.where(DAYS >= jump, 110.0, 100.0)}, index=DAYS)
        swings = DG.next_swings(DG.daily_moves(prices), decisions)["A"]
        returns = WF.forward_returns(prices, decisions)["A"]
        assert swings.index.equals(returns.index)
        assert ((swings > 0) == (returns > 1e-9)).all()


def test_a_month_with_fewer_than_15_prices_has_no_swing():
    decisions = WF.decision_days(DAYS, start="2019-01-31")
    rows = np.flatnonzero((DAYS > "2019-02-01") & (DAYS <= "2019-03-01"))     # the first decision's month
    prices = pd.DataFrame(100 * np.cumprod(np.full((len(DAYS), 2), 1.01), axis=0), index=DAYS, columns=["A", "B"])
    prices.iloc[rows[15:], 0] = np.nan
    prices.iloc[rows[14:], 1] = np.nan
    first = DG.next_swings(DG.daily_moves(prices), decisions).iloc[0]
    assert first["A"] == pytest.approx(0.01 * np.sqrt(252)) and np.isnan(first["B"])


def test_past_swings_run_from_one_month_end_to_the_next_and_over_the_last_days():
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (len(DAYS), 2)), axis=0), index=DAYS,
                          columns=["OLD", "NEW"])
    prices.loc[:"2020-11-18", "NEW"] = np.nan                        # 8 prices by the end of November
    moves = DG.daily_moves(prices)
    day = pd.Timestamp("2020-11-30")
    past = pd.DataFrame({name: table.loc[day] for name, table in DG.past_swings(moves, [day]).items()})
    assert list(past.columns) == [*DG.MONTHS, *DG.WINDOWS]

    squares = moves["OLD"].loc[:day] ** 2
    for name, days in {"swing_m1": squares.loc["2020-11"], "swing_m2": squares.loc["2020-10"],
                       "swing_m12": squares.loc["2019-12"], "swing_63d": squares.iloc[-63:]}.items():
        assert past.loc["OLD", name] == pytest.approx(np.sqrt(days.mean() * 252))
    assert past.loc["NEW"].dropna().index.tolist() == ["swing_5d"]   # too few prices for all the others


# The test

def test_the_model_finds_a_pattern_the_simple_guesses_miss(planted):
    prices, out = planted
    scores = out["scores"].mean()
    assert len(out["scores"]) == 23                                  # the last decision has no result yet
    assert scores[DG.MAIN] > scores[DG.FORMULA] + 0.05 and scores[DG.MAIN] > scores[DG.LAST_YEAR] + 0.05
    assert DG.headline(out["ranges"]) == "The model ranks next month's danger a little better than the simple guesses do."
    assert out["ranges"]["score_diff"].tolist() == pytest.approx(
        [scores[DG.MAIN] - scores[DG.LAST_YEAR], scores[DG.MAIN] - scores[DG.FORMULA]])
    assert (out["pattern"].loc[[3, 6, 9, 12]] > 0.3).all() and (out["pattern"].drop([3, 6, 9, 12]) < 0).all()
    assert (np.diff(out["fifths"]["real_swing"]) > 0).all()          # a staircase
    returns = WF.forward_returns(prices, WF.decision_days(prices.index)).loc[out["scores"].index]
    falls = out["fifths"]["big_falls"]                               # shares of five equal groups
    assert falls.mean() == pytest.approx((returns <= -0.20).mean(axis=None)) and falls[5] > 0.1 > falls[1]


def test_the_five_rankings_use_their_own_inputs_on_the_same_stocks(planted):
    prices, out = planted
    weights = {name: list(models[0].index) for name, models in out["models"].items() if isinstance(models[0], pd.Series)}
    assert weights == {DG.MAIN: [*F.INPUTS, *DG.MONTHS], "Ridge (10 old inputs)": F.INPUTS, DG.FORMULA: list(DG.WINDOWS)}
    assert out["models"][DG.LGB][0].columns == [*F.INPUTS, *DG.MONTHS] and out["models"][DG.LAST_YEAR] == [None, None]
    for predictions in out["predictions"].values():
        assert predictions.shape == (24, 60) and predictions.notna().all(axis=None)
    day = pd.Timestamp("2011-06-30")
    last_year = (prices.pct_change() ** 2).loc[:day].iloc[-252:].mean()
    assert out["predictions"][DG.LAST_YEAR].loc[day].rank().equals(last_year.rank())


def test_changing_later_prices_changes_no_earlier_ranking(planted):
    prices, before = planted
    cut = pd.Timestamp("2011-12-15")
    changed = prices.copy()
    later = changed.index > cut
    changed.loc[later] *= 1 + np.random.default_rng(9).uniform(-0.3, 0.3, (later.sum(), 60))
    after = study(changed)
    for name, predictions in before["predictions"].items():
        early = predictions.index < cut
        assert early.sum() == 12
        pd.testing.assert_frame_equal(predictions[early], after["predictions"][name][early])
        assert not predictions[~early].equals(after["predictions"][name][~early])


def test_companies_outside_the_index_change_nothing(planted):
    prices, alone = planted
    outside = prices.iloc[::-1, :20].set_axis(prices.index).add_prefix("OUT")
    both = pd.concat([outside, prices], axis=1)
    members = pd.DataFrame(True, index=both.index, columns=both.columns)
    members[outside.columns] = False
    out = study(both, members, prices.mean(axis=1))
    for name, predictions in alone["predictions"].items():
        pd.testing.assert_frame_equal(out["predictions"][name], predictions)
    for table in ("scores", "ranges", "fifths", "feared"):
        pd.testing.assert_frame_equal(out[table], alone[table])
    pd.testing.assert_series_equal(out["pattern"], alone["pattern"])


def test_a_bankruptcy_counts_as_a_loss_of_everything_and_a_company_bought_out_stops():
    prices = made_up()
    prices.loc["2012-05-25":, "S58"] = np.nan                        # bankrupt: -100% on 25 May
    prices.loc["2012-05-25":, "S59"] *= 10                           # bought out: this never happened
    out = study(prices, last_day={"S59": pd.Timestamp("2012-05-24")}, bankrupt={"S58"})
    april = out["real"].loc["2012-04-30"]                            # results from 2 May to 1 June
    moves = prices.pct_change().loc["2012-05-02":"2012-05-24"]
    assert len(moves) == 17
    assert april["S58"] == pytest.approx(np.sqrt(((moves["S58"] ** 2).sum() + 1) / 18 * 252))
    assert april["S59"] == pytest.approx(np.sqrt((moves["S59"] ** 2).mean() * 252))
    assert np.isnan(out["real"].loc["2012-05-31", "S58"])            # no price in June: nothing to score


def test_the_headline_follows_the_ranges():
    def ranges(lows):
        return pd.DataFrame({"versus": [DG.LAST_YEAR, DG.FORMULA], "score_low": lows})
    assert DG.headline(ranges([0.01, 0.01])).endswith("a little better than the simple guesses do.")
    assert DG.headline(ranges([0.01, -0.01])) == ("The model ranks next month's danger better than 'Same as last year', "
                                                  "but not better than 'Standard formula (HAR)'.")
    assert "better than 'Standard formula (HAR)', but not" in DG.headline(ranges([0.0, 0.01]))   # 0 is not above it
    assert DG.headline(ranges([-0.01, 0.0])) == "Danger can be predicted, but a simple guess does it just as well."


def test_fifths_average_what_happened_and_leave_out_missing_values():
    day, later = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")
    names = list("ABCDEFGHIJK")
    predictions = pd.DataFrame([[*range(10), np.nan]] * 2, index=[day, later], columns=names, dtype=float)
    real = pd.DataFrame([[0.1, 0.3, 0.2, np.nan, 0.4, 0.4, 0.5, 0.5, 0.6, 0.8, 9.9]], index=[day], columns=names)
    out = DG.by_fifth(predictions, real)                              # K has no score; February has no result
    assert out.index.tolist() == [day] and out.columns.tolist() == [1, 2, 3, 4, 5]
    assert out.loc[day].tolist() == pytest.approx([0.2, 0.2, 0.4, 0.5, 0.7])


def test_the_most_feared_stock_each_december_beside_the_typical_one():
    days = pd.DatetimeIndex(["2020-11-30", "2020-12-31", "2021-12-31"])
    predictions = pd.DataFrame({"A": [9.0, 0.1, 0.9], "B": [0.0, 0.3, 0.1], "C": [0.0, 0.2, 0.2]}, index=days)
    real = pd.DataFrame({"A": [0.1, 0.2, np.nan], "B": [0.1, 0.9, 0.3], "C": [0.1, 0.4, 0.5]}, index=days)
    out = DG.most_feared(predictions, real)
    assert out.index.tolist() == [days[1], days[2]] and out["stock"].tolist() == ["B", "A"]
    assert out["typical_swing"].tolist() == pytest.approx([0.4, 0.4])
    assert out["real_swing"].iloc[0] == 0.9 and np.isnan(out["real_swing"].iloc[1])


# The experiment

def test_a_run_is_saved_as_a_numbered_experiment_with_nothing_from_2024(member_history, monkeypatch, capsys):
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                       # quick
    DG.main(["--note", "made-up prices"])
    folder = member_history / "results" / "exp_001_danger"
    assert {p.name for p in folder.iterdir()} == {
        "config_snapshot.json", "output.txt", "stats.csv", "comparison.csv", "monthly_scores.csv",
        "fifths.csv", "feared.csv", "three_month_pattern.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and "Period: 2013-01-02 to 2023-12-01, 131 months" in saved  # 1 January is a day here
    assert "exp_001_danger" in (member_history / "results" / "runs.csv").read_text(encoding="utf-8")

    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["data_end"] == "2023-12-29"                      # the made-up prices run to June 2024
    assert snapshot["headline"] in saved and snapshot["headline_model"] == DG.MAIN
    assert len(snapshot["ridge_weights"]) == len(snapshot["lightgbm_choices"]) == 11
    assert "cost_bps_per_side" not in snapshot and "top_n" not in snapshot       # no portfolio here

    scores = pd.read_csv(folder / "monthly_scores.csv", index_col="decision")
    assert list(scores.columns) == list(DG.RANKINGS)
    assert (scores.index[0], scores.index[-1], len(scores)) == ("2012-12-31", "2023-10-31", 131)
    stats = pd.read_csv(folder / "stats.csv", index_col="ranking")
    assert np.allclose(stats["score"], scores.mean()) and (stats["months"] == 131).all()
    comparison = pd.read_csv(folder / "comparison.csv")
    assert comparison["versus"].tolist() == [DG.LAST_YEAR, DG.FORMULA] and (comparison["block_months"] == 6).all()
    feared = pd.read_csv(folder / "feared.csv", index_col="decision")
    assert (feared.index[0], feared.index[-1], len(feared)) == ("2012-12-31", "2022-12-30", 11)
    assert feared["name"].notna().all()
    assert pd.read_csv(folder / "fifths.csv")["fifth"].tolist() == [1, 2, 3, 4, 5]
    assert pd.read_csv(folder / "three_month_pattern.csv")["months_before"].tolist() == list(range(1, 13))
