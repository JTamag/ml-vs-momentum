"""Tests for picking winners among industries: the lock on the years after January 2000, what is built from
the file, what is held and when, no peeking, and the saved run (made-up returns)."""
import functools
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import baseline as B
import data as D
import experiment as E
import features as F
import industries as IND
import inference as I
import model as M
import report as R
import walkforward as WF

DAYS = pd.bdate_range("1990-01-01", "2000-02-29")
CASH = pd.Series(0.0002, index=DAYS)
SHORT = ("1997-12-31", "1999-11-30", "1999-12-31")          # the last two years of the real test
GROUPS = [f"G{k:02d}" for k in range(20)]


def made_up(decimals=4):
    """20 groups that each keep drifting up or down at their own speed, so the past tells the future. The worst
    one starts in 1992 and the best one in June 1998. G18 has no return on the last day of March 1998. The
    returns are rounded to 0.01%, like the real ones."""
    rng = np.random.default_rng(0)
    returns = np.linspace(-0.0015, 0.0015, 20) + rng.normal(0, 0.008, (len(DAYS), 20))
    returns = pd.DataFrame(returns, index=DAYS, columns=GROUPS).round(decimals)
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


def test_no_script_asks_for_the_locked_years_yet():
    scripts = {p.name: p.read_text(encoding="utf-8") for p in Path(IND.__file__).parent.glob("*.py")}
    asks = re.compile(r"load_groups\([^)]*final\s*=(?!\s*False)")
    assert [name for name, code in scripts.items() if asks.search(code)] == []
    reads_the_file = [name for name, code in scripts.items() if "49_Industry" in code or "GROUPS_URL" in code]
    assert reads_the_file == ["industries.py"]                  # nobody goes around the lock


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

def test_a_run_is_saved_as_a_numbered_experiment_on_industries_with_nothing_from_the_locked_years(
        downloaded, tmp_path, monkeypatch, capsys):
    text = as_french_file(made_up(), -made_up())
    downloaded(text)
    monkeypatch.setattr(D, "daily_cash", lambda days: CASH.loc[days])                # no download in tests
    monkeypatch.setattr(IND, "TEST", SHORT)
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))          # quick
    monkeypatch.setattr(I, "RESAMPLES", 100)
    monkeypatch.setattr(E.C, "ROOT", tmp_path)
    monkeypatch.setattr(E, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(E, "RUNS_LOG", tmp_path / "results" / "runs.csv")
    monkeypatch.setattr(E, "_git", lambda *args: "" if args[0] == "status" else "abc1234")
    monkeypatch.setattr(E, "_data_fingerprint", lambda: "not these files")
    monkeypatch.setattr(R, "verdict", lambda ranges: f"the verdict on {' '.join(ranges['strategy'].unique())}")
    IND.main(["--note", "made-up returns"])

    folder = tmp_path / "results" / "exp_001_industries"
    assert {p.name for p in folder.iterdir()} == {"config_snapshot.json", "output.txt", "stats.csv", "comparison.csv",
                                                   "monthly_scores.csv", "fifths.csv", "daily_returns.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and "Period: 1998-01-02 to 1999-12-31, 24 decisions" in saved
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

    run = pd.read_csv(tmp_path / "results" / "runs.csv").iloc[0]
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
