"""Tests for picking winners among industries: the lock on the years after January 2000, what is built from
the file, what is held and when, no peeking, the saved run, the one-off final run and the demo (made-up returns)."""
import functools
import hashlib
import json
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

import demo
from mvm import charts as CH
from mvm.engine import baseline as B
from mvm.engine import experiment as E
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import report as R
from mvm.engine import walkforward as WF
from mvm.experiments import industries as IND
from mvm.sources import data as D

DAYS = pd.bdate_range("1990-01-01", "2000-02-29")
CASH = pd.Series(0.0002, index=DAYS)
SHORT = ("1997-12-31", "1999-11-30", "1999-12-31")          # the last two years of the real test
GROUPS = [f"G{k:02d}" for k in range(20)]


def made_up(decimals=4, days=DAYS):
    """20 groups that each keep drifting up or down at their own speed, so the past tells the future. The worst
    one starts in 1992 and the best one in June 1998. G18 has no return on the last day of March 1998. The
    returns are rounded to 0.01%, like the real ones."""
    rng = np.random.default_rng(0)
    returns = np.linspace(-0.0015, 0.0015, 20) + rng.normal(0, 0.008, (len(days), 20))
    returns = pd.DataFrame(returns, index=days, columns=GROUPS).round(decimals)
    returns.loc[:"1991-12-31", "G00"] = np.nan
    returns.loc[:"1998-06-14", "G19"] = np.nan
    returns.loc["1998-03-31", "G18"] = np.nan
    return returns


def as_french_file(first, second, titles=(IND.TABLE, "Average Equal Weighted Returns -- Daily")):
    """Two tables of daily returns as Kenneth French writes them: in percent, -99.99 for a missing day."""
    lines = ["This file was created using the 209901 CRSP database.", ""]
    for title, table in zip(titles, (first, second)):
        lines += [f"  {title}", "," + ",".join(f"{name:<5}" for name in table.columns)]
        lines += [f"{day:%Y%m%d}," + ",".join(f"{100 * value:7.2f}" for value in row)
                  for day, row in zip(table.index, table.fillna(-0.9999).to_numpy())] + ["", ""]
    return "\n".join(lines)


@pytest.fixture
def downloaded(tmp_path, monkeypatch):
    """Puts a text where the one download would have saved it. A new download would fail."""
    monkeypatch.setattr(D, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setitem(sys.modules, "requests", None)

    def save(text):
        (tmp_path / "raw" / "french").mkdir(parents=True)
        with zipfile.ZipFile(tmp_path / "raw" / "french" / "49_Industry_Portfolios_daily_CSV.zip", "w") as z:
            z.writestr("49_Industry_Portfolios_Daily.csv", text)
    return save


def study(returns, models=("ridge",)):
    """The study on the short test years, with nothing after the lock."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))            # quick
        patch.setattr(I, "RESAMPLES", 100)
        return IND.study(returns.loc[:IND.OPEN_UNTIL], CASH, *SHORT, models=models)


@pytest.fixture(scope="module")
def planted():
    """The study of returns with all their decimals: two rounded ones can tie, and a tie is broken by chance."""
    returns = made_up(decimals=12)
    return returns, study(returns, models=("ridge", "lightgbm"))


# The lock

def test_nothing_after_january_2000_comes_out_unless_the_final_run_asks_for_it(downloaded):
    downloaded(as_french_file(made_up(), -made_up()))
    locked, everything = IND.load_groups(), IND.load_groups(final=True)
    assert (str(locked.index[0].date()), str(locked.index[-1].date())) == ("1990-01-01", "2000-01-31")
    assert str(everything.index[-1].date()) == "2000-02-29"
    pd.testing.assert_frame_equal(everything.loc[:"2000-01-31"], locked)
    with pytest.raises(TypeError):
        IND.load_groups(True)                                   # it has to be written out: final=True


def test_only_the_final_run_and_the_papers_simple_rules_open_the_locked_years(scripts):
    asks = re.compile(r"load_groups\([^)]*final\s*=(?!\s*False)")
    asking = {name: len(asks.findall(code)) for name, code in scripts().items() if asks.search(code)}
    assert asking == {"mvm/experiments/industries.py": 1,       # only with --final
                      "mvm/experiments/paper_numbers.py": 1}    # with no model: test_paper_numbers.py checks that
    reads_the_file = [name for name, code in scripts().items() if "49_Industry" in code or "GROUPS_URL" in code]
    assert reads_the_file == ["mvm/experiments/industries.py"]  # nobody goes around the lock


# The file

def test_the_value_weighted_table_is_read_in_decimals_and_a_missing_day_stays_missing(downloaded):
    downloaded(as_french_file(made_up(), -made_up()))
    pd.testing.assert_frame_equal(IND.load_groups(final=True), made_up(), check_freq=False, check_names=False)


def test_a_file_that_starts_with_another_table_is_refused(downloaded):
    downloaded(as_french_file(made_up(), -made_up(), titles=("Average Equal Weighted Returns -- Daily", IND.TABLE)))
    with pytest.raises(ValueError, match="is not 'Average Value Weighted Returns -- Daily'"):
        IND.load_groups()


# The study

def prices_by_hand(returns):
    """A missing day counts as 0%, and a group has no price before its first return."""
    return (1 + returns.fillna(0)).cumprod().where(returns.notna().cumsum() > 0)


def by_hand(prices, picks):
    """Daily returns after costs of ten equal slices, bought on the close after each decision and kept until
    the close after the next one. The first day pays 20 bps on everything that was bought or sold."""
    out, weights = [], pd.Series(0.0, index=prices.columns)
    rows = [DAYS.get_loc(d) for d in [*picks, pd.Timestamp("1999-12-31")]]
    for ten, i, j in zip(picks.values(), rows, rows[1:]):
        assert len(ten) == 10
        target = pd.Series(0.0, index=prices.columns)
        target[ten] = 0.1
        worth = prices.iloc[i + 1:j + 2] / prices.iloc[i + 1] * target
        total = worth.sum(axis=1)
        earned = total.pct_change().iloc[1:]
        earned.iloc[0] -= 0.0020 * (target - weights).abs().sum()
        weights = worth.iloc[-1].fillna(0) / total.iloc[-1]
        out.append(earned)
    return pd.concat(out).loc[:"1999-12-31"]


def test_ten_groups_are_bought_the_day_after_each_decision_and_kept_until_the_day_after_the_next(planted):
    returns, out = planted
    prices = prices_by_hand(returns)
    rankings = {f"{label} (20 bps)": m["predictions"] for label, m in out["models"].items()}
    rankings[B.MOMENTUM] = (prices.shift(21) / prices.shift(147) - 1).loc[rankings["Ridge (20 bps)"].index]
    held = {name: by_hand(prices, {d: ranking.loc[d].nlargest(10).index for d in ranking.index})
            for name, ranking in rankings.items()}
    for name, expected in held.items():
        pd.testing.assert_series_equal(out["daily"][name], expected, check_names=False, check_freq=False)
    assert (str(expected.index[0].date()), len(rankings[name])) == ("1998-01-02", 24)  # 1 January is a day here

    ridge = out["models"]["Ridge"]                              # and once more without the group that added the most
    others = ridge["predictions"].drop(columns=ridge["best"])
    without = by_hand(prices, {d: others.loc[d].nlargest(10).index for d in others.index})
    assert out["stats"].loc[f"Ridge without {ridge['best']} (20 bps)", "CAGR"] == pytest.approx(
        (1 + without).prod() ** (252 / len(without)) - 1)


def test_the_last_decision_is_scored_with_january_2000_but_nothing_is_held_after_december_1999(planted):
    returns, out = planted
    assert out["daily"].index[-1] == pd.Timestamp("1999-12-31")
    assert [str(d.date()) for d in out["scores"].index[[0, -1]]] == ["1997-12-31", "1999-11-30"]
    prices = prices_by_hand(returns)
    earned = prices.loc["2000-01-03"] / prices.loc["1999-12-01"]
    for label, m in out["models"].items():
        assert out["scores"][label].iloc[-1] == pytest.approx(
            earned.rank().corr(m["predictions"].loc["1999-11-30"].rank()))


def test_there_is_no_volume_and_the_market_is_the_plain_average_of_the_groups(planted):
    returns, out = planted
    average = returns.mean(axis=1)
    bought_once = average.loc["1998-01-02":"1999-12-31"].copy()
    bought_once.iloc[0] -= 0.0020
    assert np.allclose(out["daily"][IND.MARKET], bought_once)

    ridge = out["models"]["Ridge"]
    weights, day = ridge["fitted"][0], pd.Timestamp("1998-03-31")
    assert weights[["trading_value", "volume_trend"]].tolist() == [0, 0] and (weights != 0).sum() == 8
    there = pd.DataFrame(True, index=[day], columns=GROUPS[:19])                     # G19 had not started
    inputs = F.Features(prices_by_hand(returns)[GROUPS[:19]], returns * np.nan, (1 + average).cumprod(), there)(day)
    assert ridge["predictions"].loc[day].dropna().to_dict() == pytest.approx((inputs @ weights).to_dict())


def test_ridge_learns_from_every_month_already_known_and_only_from_groups_that_exist(planted):
    returns, out = planted
    prices = prices_by_hand(returns)
    ends = WF.decision_days(DAYS[DAYS <= "1997-12-31"], "1990-01-31")
    there = prices.loc[ends].notna()                            # G00 starts in 1992
    inputs = F.Features(prices, returns * np.nan, (1 + returns.mean(axis=1)).cumprod(), there)
    X, y, day_after = [], [], prices.shift(-1)
    for d, e in zip(ends[:-2], ends[1:]):                       # November's result is only known on 1 January
        earned = (day_after.loc[e] / day_after.loc[d])[there.loc[d]]
        X.append(inputs(d))
        y.append((earned.rank() - 1) / (len(earned) - 1) - 0.5)
    X, y = pd.concat(X).to_numpy(), pd.concat(y).to_numpy()
    by_hand_too = np.linalg.solve(X.T @ X + np.eye(10), X.T @ y)
    assert out["models"]["Ridge"]["fitted"][0].tolist() == pytest.approx(by_hand_too.tolist())


def test_a_group_is_ranked_from_its_first_month_end_on_and_through_a_missing_day(planted):
    _, out = planted
    for m in out["models"].values():
        ranked = m["predictions"].notna()
        assert ranked["G19"].idxmax() == pd.Timestamp("1998-06-30") and ranked["G19"].sum() == 18
        assert ranked.drop(columns="G19").all(axis=None)                             # G18 in March 1998 too
    assert out["groups"] == (19, 20)                            # in the test years; before 1992 there were 18


def test_a_missing_month_end_counts_the_same_whether_or_not_the_group_ever_comes_back(planted):
    returns, back = planted
    day = pd.Timestamp("1998-03-31")                            # G18 has no return that day
    gone = returns.copy()
    gone.loc[day:, "G18"] = np.nan
    before, after = (out["models"]["Ridge"]["predictions"].loc[:day] for out in (back, study(gone)))
    assert len(before) == 4 and before["G18"].notna().all()
    pd.testing.assert_frame_equal(after, before)


def test_a_pattern_that_lasts_gives_a_staircase_and_both_models_are_shown(planted):
    _, out = planted
    assert list(out["fifths"].columns) == list(out["scores"].columns) == ["Ridge", "LightGBM"]
    assert (np.diff(out["fifths"]["Ridge"]) > 0).all() and out["fifths"].index.tolist() == [1, 2, 3, 4, 5]
    assert out["scores"]["Ridge"].mean() > 0.3                   # knowing every drift would score about 0.44
    rows = []
    for label, m in out["models"].items():
        rows += [f"{label} ({cost})" for cost in ("no costs", "10 bps", "20 bps", "40 bps")]
        rows += [f"{label} without {m['best']} (20 bps)"]
    assert out["stats"].index.tolist() == [*rows, B.MOMENTUM, B.EQUAL_WEIGHT, IND.MARKET]
    assert out["ranges"][["strategy", "versus"]].to_numpy().tolist() == [
        [f"{model} (20 bps)", versus] for model in ("Ridge", "LightGBM") for versus in (B.EQUAL_WEIGHT, B.MOMENTUM)]
    for label, m in out["models"].items():
        assert m["verdict"] == R.verdict(out["ranges"][out["ranges"]["strategy"] == f"{label} (20 bps)"])


def test_every_sharpe_ratio_subtracts_cash(planted):
    _, out = planted
    over = out["daily"].sub(CASH.loc[out["daily"].index], axis=0)
    sharpe = over.mean() / over.std() * np.sqrt(252)
    assert len(sharpe) == 5 and out["stats"].loc[sharpe.index, "Sharpe"].tolist() == pytest.approx(sharpe.tolist())
    for r in out["ranges"].itertuples():
        assert r.sharpe_diff == pytest.approx(sharpe[r.strategy] - sharpe[r.versus])


def test_changing_later_returns_changes_no_earlier_ranking_or_result(planted):
    returns, before = planted
    cut = pd.Timestamp("1998-12-15")
    changed, later = returns.copy(), returns.index > cut
    changed.loc[later] = np.random.default_rng(9).normal(0, 0.02, (later.sum(), 20))
    after = study(changed)
    old, new = (out["models"]["Ridge"]["predictions"] for out in (before, after))
    early = old.index < cut
    assert early.sum() == 12
    pd.testing.assert_frame_equal(new[early], old[early])
    assert not new[~early].equals(old[~early])
    same = [B.MOMENTUM, B.EQUAL_WEIGHT, IND.MARKET, "Ridge (20 bps)"]
    pd.testing.assert_frame_equal(after["daily"].loc[:cut, same], before["daily"].loc[:cut, same])


# The experiment

LONGER = pd.bdate_range(DAYS[0], "2000-08-31")               # a file that goes on after the lock
MOMENTUM = pd.Series(np.arange(80) / 1e4, index=pd.period_range("1994-01", "2000-08", freq="M"))


@pytest.fixture
def project(downloaded, tmp_path, monkeypatch):
    """The made-up file, a clean git tree, quick settings and an empty folder for the results. Returns the folder
    and the list of what the loaders were asked for."""
    downloaded(as_french_file(made_up(days=LONGER), -made_up(days=LONGER)))
    asked, load_groups = [], IND.load_groups

    def groups(*, final=False):
        asked.append(("groups", final))
        return load_groups(final=final)

    def momentum(final=False, minus_losers=False):
        asked.append(("momentum", final, minus_losers))
        return MOMENTUM

    monkeypatch.setattr(IND, "load_groups", groups)
    monkeypatch.setattr(D, "french_momentum", momentum)
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.0002, index=days))   # no download in tests
    monkeypatch.setattr(IND, "TEST", SHORT)
    monkeypatch.setattr(IND, "FINAL", ("1999-12-31", "2000-07-31", "2000-08-31"))
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))          # quick
    monkeypatch.setattr(I, "RESAMPLES", 100)
    monkeypatch.setattr(E.C, "ROOT", tmp_path)
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(E, "_git", lambda *args: "" if args[0] == "status" else "abc1234")
    monkeypatch.setattr(E, "_data_fingerprint", lambda: "not these files")
    return tmp_path / "results", asked


def test_a_run_is_saved_as_a_numbered_experiment_on_industries_with_nothing_from_the_locked_years(
        project, monkeypatch, capsys):
    results, asked = project
    monkeypatch.setattr(R, "verdict", lambda ranges: f"the verdict on {' '.join(ranges['strategy'].unique())}")
    IND.main(["--note", "made-up returns"])
    assert asked == [("groups", False)]

    folder = results / "exp_001_industries"
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "output.txt", "stats.csv", "comparison.csv",
                                                   "monthly_scores.csv", "fifths.csv", "daily_returns.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and "Period: 1998-01-02 to 1999-12-31, 24 decisions; models" in saved
    assert "Held: the top 10 of the 19 to 20 groups there were" in saved
    assert "Ridge, which decides the headline: the verdict on Ridge (20 bps)" in saved
    assert "LightGBM, shown beside it: the verdict on LightGBM (20 bps)" in saved

    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["headline"] == "the verdict on Ridge (20 bps)" and snapshot["headline_model"] == "Ridge"
    assert (snapshot["data_start"], snapshot["data_end"]) == ("1990-01-01", "2000-01-31")
    assert (snapshot["top_n"], snapshot["delay_days"], snapshot["cost_bps_per_side"]) == (10, 2, 20)
    assert snapshot["universe"].startswith("49 industry groups") and snapshot["membership_commit"] is None
    assert snapshot["data_file_version"] == "This file was created using the 209901 CRSP database."
    assert snapshot["retrain_days"] == ["1997-12-31", "1998-12-31"]
    assert list(snapshot["ridge_weights"]) == list(snapshot["lightgbm_choices"]) == snapshot["retrain_days"]
    for file in folder.iterdir():                                                    # nothing about the stocks
        assert not re.search(r"SPY|S&P|890 index", file.read_text(encoding="utf-8")), file.name

    run, text = pd.read_csv(results / "runs.csv").iloc[0], D.french_text(IND.GROUPS_URL)
    assert run["data_fingerprint"] == snapshot["data_fingerprint"] == hashlib.sha256(text.encode()).hexdigest()[:12]
    assert (run["name"], run["note"], bool(run["dirty"])) == ("exp_001_industries", "made-up returns", False)

    scores, fifths, daily = (pd.read_csv(folder / f"{file}.csv", index_col=0)
                             for file in ("monthly_scores", "fifths", "daily_returns"))
    assert (scores.index[0], scores.index[-1], len(scores)) == ("1997-12-31", "1999-11-30", 24)
    assert (scores.index.name, fifths.index.name, daily.index.name) == ("decision", "fifth", "date")
    assert fifths.index.tolist() == [1, 2, 3, 4, 5] and list(fifths.columns) == ["Ridge", "LightGBM"]
    assert (daily.index[0], daily.index[-1]) == ("1998-01-02", "1999-12-31")
    assert list(daily.columns) == ["Ridge (20 bps)", "LightGBM (20 bps)", B.MOMENTUM, B.EQUAL_WEIGHT, IND.MARKET]
    stats = pd.read_csv(folder / "stats.csv", index_col="strategy")
    grown = (1 + daily).prod() ** (252 / len(daily)) - 1
    assert stats.loc[daily.columns, "cagr"].tolist() == pytest.approx(grown.tolist(), abs=0.0006)


def test_the_test_years_are_those_fixed_in_the_plan():
    assert IND.TRAIN_START == "1928-01-31" and IND.TEST == ("1949-12-31", "1999-11-30", "1999-12-31")
    assert (IND.TOP_N, IND.OPEN_UNTIL, IND.MAIN) == (10, "2000-01-31", "Ridge")
    assert list(WF.MODELS) == ["ridge", "lightgbm"] and M.RIDGE_PENALTY == 1.0
    assert IND.FINAL == ("1999-12-31", "2026-09-30", "2026-10-30")         # the next month, up to the file's last day
    assert IND.REHEARSAL == ("1997-12-31", "1999-11-30", "1999-12-31") and IND.BLOCK_MONTHS == 6


# Experiment 11: momentum over 12 months against experiment 9

def eleven(returns, nine):
    """Experiment 11 on the short test years, against a made-up experiment 9."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(I, "RESAMPLES", 100)
        return IND.momentum_12(returns.loc[:IND.OPEN_UNTIL], CASH, *SHORT, nine["daily"], nine["scores"])


@pytest.fixture(scope="module")
def longer(planted):
    return eleven(*planted)


def test_12_month_momentum_holds_the_ten_that_rose_most_up_to_a_month_ago_beside_the_saved_returns(planted, longer):
    returns, nine = planted
    prices = prices_by_hand(returns)
    rose = (prices.shift(21) / prices.shift(252) - 1).loc[nine["scores"].index]
    expected = by_hand(prices, {d: rose.loc[d].nlargest(10).index for d in rose.index})
    daily = longer["daily"]
    assert list(daily.columns) == ["Ridge (20 bps)", "LightGBM (20 bps)", IND.LONGER, B.MOMENTUM, B.EQUAL_WEIGHT]
    pd.testing.assert_series_equal(daily[IND.LONGER], expected, check_names=False, check_freq=False)
    assert not np.allclose(daily[IND.LONGER], daily[B.MOMENTUM])
    others = daily.columns.drop(IND.LONGER)
    pd.testing.assert_frame_equal(daily[others], nine["daily"][others])
    inputs = F.raw_inputs(prices, returns * np.nan, prices["G01"], rose.index)      # it is one of the models' inputs
    np.testing.assert_allclose(inputs["ret_12m"], B.momentum_signal(prices, IND.LOOKBACK_12, 21).loc[rose.index])


def test_its_score_uses_the_groups_and_months_of_the_models_and_a_new_group_sits_in_the_middle(planted, longer):
    returns, nine = planted
    prices, scores = prices_by_hand(returns), longer["scores"]
    assert list(scores.columns) == ["Ridge", "LightGBM", "12-month momentum"] and len(scores) == 24
    pd.testing.assert_frame_equal(scores[["Ridge", "LightGBM"]], nine["scores"])
    d, e = pd.Timestamp("1998-12-31"), pd.Timestamp("1999-01-29")
    rose = (prices.shift(21) / prices.shift(252) - 1).loc[d]
    assert rose.isna().sum() == 1                               # G19 started in June 1998
    places = ((rose.rank() - 1) / (len(rose) - 2) - 0.5).fillna(0)
    earned = prices.shift(-1).loc[e] / prices.shift(-1).loc[d]
    assert scores.loc[d, "12-month momentum"] == pytest.approx(places.rank().corr(earned.rank()))
    for label in ("Ridge", "LightGBM"):
        ahead = longer["ahead"].loc[label]
        assert ahead["ahead"] == pytest.approx((scores[label] - scores["12-month momentum"]).mean())
        assert ahead["low"] < ahead["ahead"] < ahead["high"]


def test_its_table_and_ranges_compare_after_costs_and_over_cash(longer):
    daily, stats, ranges = (longer[name] for name in ("daily", "stats", "ranges"))
    assert stats.index.tolist() == ["Ridge (20 bps)", "LightGBM (20 bps)", "Momentum, 12 months (no costs)", IND.LONGER,
                                    B.MOMENTUM, B.EQUAL_WEIGHT]
    over = daily.sub(CASH.loc[daily.index], axis=0)
    sharpe = over.mean() / over.std() * np.sqrt(252)
    assert stats.loc[sharpe.index, "Sharpe"].tolist() == pytest.approx(sharpe.tolist())
    assert stats.loc["Momentum, 12 months (no costs)", "CAGR"] > stats.loc[IND.LONGER, "CAGR"]
    assert stats.loc[[IND.LONGER, B.MOMENTUM], "Turnover/yr"].gt(0).all() and np.isnan(stats["Turnover/yr"].iloc[0])
    assert ranges[["strategy", "versus"]].to_numpy().tolist() == [
        ["Ridge (20 bps)", IND.LONGER], ["LightGBM (20 bps)", IND.LONGER], [IND.LONGER, B.MOMENTUM],
        [IND.LONGER, B.EQUAL_WEIGHT]]
    for r in ranges.itertuples():
        assert r.sharpe_diff == pytest.approx(sharpe[r.strategy] - sharpe[r.versus])
    assert longer["headline"] == IND.headline_12(ranges)


@pytest.mark.parametrize("low, high, sentence", [
    (0.01, 0.30, "Ridge beat 12-month momentum too."), (0.0, 0.30, "12-month momentum kept up with ridge."),
    (-0.10, 0.20, "12-month momentum kept up with ridge."), (-0.20, 0.0, "12-month momentum kept up with ridge."),
    (-0.20, -0.01, "12-month momentum beat ridge.")])
def test_ridge_against_12_month_momentum_alone_decides_the_sentence_written_before_the_run(low, high, sentence):
    ranges = pd.DataFrame([["LightGBM (20 bps)", IND.LONGER, 0.5, 0.9], ["Ridge (20 bps)", B.MOMENTUM, -0.9, -0.5],
                           ["Ridge (20 bps)", IND.LONGER, low, high], [IND.LONGER, B.MOMENTUM, 0.5, 0.9]],
                          columns=["strategy", "versus", "sharpe_low", "sharpe_high"])
    assert IND.headline_12(ranges) == sentence


def test_other_saved_returns_than_those_of_the_same_file_and_code_are_refused(planted):
    returns, nine = planted
    for name in (B.MOMENTUM, B.EQUAL_WEIGHT):
        other = nine["daily"].copy()
        other.loc["1999-03-01", name] += 1e-5
        with pytest.raises(ValueError, match="the file or the code has changed"):
            eleven(returns, nine | {"daily": other})
    with pytest.raises(ValueError, match="the file or the code has changed"):
        eleven(returns, nine | {"daily": nine["daily"].drop(pd.Timestamp("1999-03-01"))})


def test_experiment_11_is_saved_from_the_open_years_and_the_saved_run_before_it_is_shown(project, monkeypatch, capsys):
    results, asked = project
    monkeypatch.setattr(IND, "EXPERIMENT", "exp_001_industries")
    IND.main(["--note", "stands for experiment 9"])
    before = {p.name: p.read_bytes() for p in (results / "exp_001_industries").iterdir()}
    capsys.readouterr()
    save_run, shown = E.save_run, []

    def save_and_note_what_was_shown(*args, **kwargs):
        save_run(*args, **kwargs)
        shown.append(capsys.readouterr().out)

    monkeypatch.setattr(E, "save_run", save_and_note_what_was_shown)
    IND.main(["--momentum-12"])
    folder = results / "exp_002_industries_momentum_12"
    assert asked == [("groups", False)] * 2 and len(shown) == 1 and "Headline" not in shown[0]
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "output.txt", "stats.csv", "comparison.csv",
                                                   "daily_returns.csv", "monthly_scores.csv", "score_differences.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and "Period: 1998-01-02 to 1999-12-31, 24 decisions | top 10 | cost 20 bps" in saved
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert [snapshot[k] for k in ("lookback_days", "skip_days", "top_n", "delay_days")] == [231, 21, 10, 2]
    assert (snapshot["compared_with"], snapshot["data_end"]) == ("exp_001_industries", "2000-01-31")
    assert f"Headline, worded before the run: {snapshot['headline']}" in saved
    runs = pd.read_csv(results / "runs.csv")
    assert runs["name"].tolist() == ["exp_001_industries", "exp_002_industries_momentum_12"]
    assert runs["data_fingerprint"].nunique() == 1 and "12 months instead of 6" in runs["note"].iloc[1]
    for file in folder.iterdir():                                                    # nothing about the stocks
        assert not re.search(r"SPY|S&P|890 index", file.read_text(encoding="utf-8")), file.name
    assert {p.name: p.read_bytes() for p in (results / "exp_001_industries").iterdir()} == before
    with pytest.raises(SystemExit):
        IND.main(["--momentum-12", "--final"])                                       # one or the other


# The final run and its rehearsal

@pytest.mark.parametrize("lows, t_stat, sentence", [
    ([0.01, 0.02], 0.5, "The edge is still there."),
    ([0.01, -0.01], 5.0, "The edge is weaker, but not gone."),
    ([-0.01, -0.02], 2.0, "The edge is weaker, but not gone."),
    ([-0.01, 0.01], 1.99, "The edge is gone."),
    ([-0.01, -0.01], -3.0, "The edge is gone."),
    ([-0.01, -0.01], np.nan, "The edge is gone."),
    ([0.0, 0.01], 5.0, "The edge is weaker, but not gone."), ([], 0.0, "The edge is gone.")])
def test_the_headline_follows_the_rule_written_before_the_run(lows, t_stat, sentence):
    assert IND.headline(pd.DataFrame({"sharpe_low": lows}), t_stat) == sentence


def test_ridge_alone_decides_the_headline(project):
    save_the_experiment(project[0])
    ranges = pd.DataFrame({"strategy": ["Ridge (20 bps)"] * 2 + ["LightGBM (20 bps)"] * 2,
                           "sharpe_low": [0.1, -0.1, 0.1, 0.1]})
    out = {"ranges": ranges, "scores": pd.DataFrame({"Ridge": [0.1], "LightGBM": [0.1]}, index=[DAYS[-1]]),
           "models": {"Ridge": {"ic": {"t_stat": 2.5}}, "LightGBM": {"ic": {"t_stat": 1.0}}}}
    assert IND.final_part(out, "1999-12-31", MOMENTUM)["headline"] == "The edge is weaker, but not gone."


def test_a_month_counts_in_the_decade_in_which_its_result_was_earned():
    ends = pd.DatetimeIndex(["1959-10-30", "1959-11-30", "1959-12-31", "1960-01-29", "1999-11-30", "1999-12-31"])
    scores = pd.DataFrame({"Ridge": [0.1, 0.3, -0.2, 0.4, 0.5, 0.6], "LightGBM": 0.0}, index=ends)
    out = IND.by_decade(scores)
    ridge = out.loc["Ridge"]
    assert ridge.index.tolist() == ["1950s", "1960s", "1990s", "2000s"]               # December 1959 earns in 1960
    assert ridge["months"].tolist() == [2, 2, 1, 1]
    assert ridge["score"].tolist() == pytest.approx([0.2, 0.1, 0.5, 0.6])
    assert ridge.loc["1960s", ["score", "low", "high"]].tolist() == pytest.approx(
        I.mean_range(scores["Ridge"].iloc[2:4], 6, 10_000, 0))
    assert (out.loc["LightGBM"][["score", "low", "high"]] == 0).all(axis=None)


def test_momentum_is_measured_before_and_since_2000():
    gap = pd.Series([0.01] * 24 + [-0.002] * 12, index=pd.period_range("1998-01", "2000-12", freq="M"))
    out = IND.momentum_by_period(gap)
    assert out.index.tolist() == ["1927 to 1999", "since 2000"] and out["months"].tolist() == [24, 12]
    for column in ("points", "low", "high"):                    # the same gap every month, so no range around it
        assert out[column].tolist() == pytest.approx([12.0, -2.4])
    assert IND.momentum_by_period(gap.iloc[:24]).index.tolist() == ["1927 to 1999"]


def test_returns_that_stop_on_the_last_day_held_only_lose_the_last_score(planted):
    returns, whole = planted
    cut = study(returns.loc[:"1999-12-31"])                     # as in the final run and its rehearsal
    pd.testing.assert_frame_equal(cut["models"]["Ridge"]["predictions"], whole["models"]["Ridge"]["predictions"])
    pd.testing.assert_series_equal(cut["scores"]["Ridge"], whole["scores"]["Ridge"].iloc[:-1])
    pd.testing.assert_frame_equal(cut["daily"], whole["daily"][cut["daily"].columns])


TABLES = {"config_snapshot.json", "output.txt", "stats.csv", "comparison.csv", "monthly_scores.csv", "fifths.csv",
          "daily_returns.csv", "by_decade.csv", "winners_minus_losers.csv", "momentum_by_period.csv"}


def save_the_experiment(results):
    """The scores of experiment 9, made up: 0.1 for ridge and 0.2 for LightGBM every month."""
    folder, ends = results / "exp_009_industries", pd.date_range("1949-12-31", "1999-11-30", freq="ME", name="decision")
    folder.mkdir(parents=True)
    pd.DataFrame({"Ridge": 0.1, "LightGBM": 0.2}, index=ends).to_csv(folder / "monthly_scores.csv")


def test_the_final_run_is_saved_before_it_is_shown_and_then_refused(project, monkeypatch, capsys):
    (results, asked), save_run, shown = project, E.save_run, []
    save_the_experiment(results)

    def save_and_note_what_was_shown(*args, **kwargs):
        save_run(*args, **kwargs)
        shown.append(capsys.readouterr().out)

    monkeypatch.setattr(E, "save_run", save_and_note_what_was_shown)
    IND.main(["--final"])
    folder = results / "industries_final"
    assert len(shown) == 1 and "t-statistic" not in shown[0]        # the report is not on the screen until it is saved
    assert asked == [("groups", True), ("momentum", True, True)]
    assert {p.name for p in folder.iterdir()} == TABLES
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and saved.startswith("FINAL RUN, done once. No industry return after January 2000 had been")
    assert "Period: 2000-01-04 to 2000-08-31, 8 decisions (the last one not scored); models" in saved

    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["final"] is True and snapshot["experiment"] == "industries_final"
    assert (snapshot["data_end"], snapshot["last_decision"]) == ("2000-08-31", "2000-07-31")
    assert snapshot["months_scored"] == 7
    assert snapshot["retrain_days"] == ["1999-12-31"] and "2000-07-31 is held" in snapshot["known_limitations"][-1]
    scores, ranges = (pd.read_csv(folder / f"{file}.csv") for file in ("monthly_scores", "comparison"))
    assert (scores["decision"].iloc[0], scores["decision"].iloc[-1], len(scores)) == ("1999-12-31", "2000-06-30", 7)
    ridge = ranges[ranges["strategy"] == "Ridge (20 bps)"]
    t_stat = scores["Ridge"].mean() / scores["Ridge"].std() * np.sqrt(7)
    assert snapshot["headline"] == IND.headline(ridge, t_stat) and f"before the run: {snapshot['headline']}" in saved

    decades = pd.read_csv(folder / "by_decade.csv", index_col=["model", "decade"])
    assert decades.loc["Ridge", "months"].to_dict() == {f"{y}s": 120 for y in range(1950, 2000, 10)} | {"2000s": 7}
    assert decades.loc["LightGBM", "score"].tolist() == pytest.approx([0.2] * 5 + [scores["LightGBM"].mean()])
    gap = pd.read_csv(folder / "winners_minus_losers.csv", index_col="month")["gap"]
    assert (gap.index[0], gap.index[-1], len(gap)) == ("1994-01", "2000-08", 80) and gap.tolist() == MOMENTUM.tolist()
    assert pd.read_csv(folder / "momentum_by_period.csv")["months"].tolist() == [72, 8]
    runs = (results / "runs.csv").read_text(encoding="utf-8")
    assert runs.count("10,") == 1 and runs.count("industries_final,abc1234,False") == 1

    with pytest.raises(SystemExit, match="runs only once"):
        IND.main(["--final"])
    assert (results / "runs.csv").read_text(encoding="utf-8") == runs and len(asked) == 2


def test_the_final_run_refuses_uncommitted_changes_before_opening_the_file(project, monkeypatch):
    results, asked = project
    monkeypatch.setattr(E, "_git", lambda *args: " M industries.py" if args[0] == "status" else "abc1234")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        IND.main(["--final"])
    assert asked == [] and not (results / "industries_final").exists()


def test_a_file_that_stops_too_early_is_refused(project, monkeypatch):
    results, _ = project
    monkeypatch.setattr(IND, "FINAL", ("1999-12-31", "2000-08-31", "2000-09-29"))
    with pytest.raises(ValueError, match="stops on 2000-08-31, before 2000-09-29"):
        IND.main(["--final"])
    assert not results.exists()                                 # nothing was saved, so the real run is still allowed


def test_the_rehearsal_opens_nothing_and_is_not_a_run(project, capsys):
    results, asked = project
    save_the_experiment(results)
    IND.main(["--rehearsal"])
    assert asked == [("groups", False), ("momentum", False, True)]
    folder = results / "industries_final_rehearsal"
    assert {p.name for p in folder.iterdir()} == TABLES
    out = capsys.readouterr().out
    assert "REHEARSAL of the final run, on 1998 and 1999" in out and "Paste into log.md" not in out
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert snapshot["final"] is False and snapshot["data_end"] == "1999-12-31" and snapshot["months_scored"] == 23
    decades = pd.read_csv(folder / "by_decade.csv", index_col=["model", "decade"])
    assert decades.loc["Ridge", "months"].tolist() == [120] * 4 + [119]       # its own scores take over in 1998
    momentum = pd.read_csv(folder / "momentum_by_period.csv", index_col="period")
    assert momentum["months"].to_dict() == {"1927 to 1999": 72}               # and momentum stops with 1999
    assert not (results / "runs.csv").exists() and not (results / "industries_final").exists()
    with pytest.raises(SystemExit):
        IND.main(["--final", "--rehearsal"])                        # one or the other


# The demo

def test_the_demo_runs_ridge_on_the_open_years_and_leaves_the_results_alone(project, tmp_path, monkeypatch, capsys):
    results, asked = project
    monkeypatch.setattr(M, "fit_lgb", lambda *args, **settings: pytest.fail("the demo trains only ridge"))
    monkeypatch.setattr(E.C, "FIG_DIR", tmp_path / "figures")
    for name, earned in (("INDUSTRIES", 0.111), ("INDUSTRIES_FINAL", 0.055)):       # the saved runs, made up
        (tmp_path / name).mkdir()
        monkeypatch.setattr(CH, name, tmp_path / name)
        table = pd.DataFrame({"strategy": ["Buy & hold", "Ridge (20 bps)", "Momentum (with costs)",
                                           "Equal weight (with costs)"],
                              "cagr": [0.9, earned, earned + 0.001, earned + 0.002]})
        table.to_csv(tmp_path / name / "stats.csv", index=False)
    (tmp_path / "INDUSTRIES_FINAL" / "config_snapshot.json").write_text('{"headline": "The edge is gone."}', "utf-8")
    drawn, staircase = [], CH.winners_staircase
    monkeypatch.setattr(CH, "winners_staircase", lambda fifths: drawn.append(fifths) or staircase(fifths))
    given, real_study = [], IND.study
    monkeypatch.setattr(IND, "study", lambda *args, **settings: given.append(args) or real_study(*args, **settings))
    demo.main()

    assert asked == [("groups", False)] and not results.exists()    # the later years stay locked, nothing is saved
    assert (given[0][1] == 0.0002).all()                            # the Sharpe behind the verdict subtracts cash
    expected, printed = study(IND.load_groups()), capsys.readouterr().out
    pd.testing.assert_series_equal(drawn[0], expected["fifths"]["Ridge"])
    assert "  ".join(f"{earned:.0%}" for earned in expected["fifths"]["Ridge"]) in printed
    lines = [line.split() for line in printed.splitlines()]
    for name, row, saved, final in (("Ridge,", "Ridge (20 bps)", "11.1%", "5.5%"),
                                    ("Momentum,", "Momentum (with costs)", "11.2%", "5.6%"),
                                    ("Equal", "Equal weight (with costs)", "11.3%", "5.7%")):
        now = f"{expected['stats'].loc[row, 'CAGR']:.1%}"
        assert [line[-3:] for line in lines if line and line[0] == name] == [[now, saved, final]]
    assert f"Verdict for 1950 to 1999: {expected['models']['Ridge']['verdict']}" in printed
    assert "Since 2000, tested once: The edge is gone." in printed
    assert (tmp_path / "figures" / "demo.png").read_bytes().startswith(b"\x89PNG")
