"""Tests for the models with company financials against the same models without them (made-up prices and reports)."""
import functools
import gzip
import json

import numpy as np
import pandas as pd
import pytest

import baseline as B
import config as C
import experiment as E
import features as F
import financials as FIN
import inference as I
import model as M
import walkforward as WF
import with_financials as W

NAMES = [f"S{i:02d}" for i in range(40)]
WINDOW = dict(first="2015-12-31", last="2017-11-30")            # the test years of the made-up study
GBM = "LightGBM + financials"


def made_up():
    """Prices of 40 companies that each file a report on the 15th of every month. The more profit it shows, the more
    the price rises in the next month. The other four figures mean nothing."""
    days = pd.bdate_range("2010-06-01", "2017-12-29")
    rng = np.random.default_rng(0)
    filed = pd.date_range("2010-06-01", "2017-12-01", freq="MS") + pd.Timedelta(days=14)
    profit = pd.DataFrame(rng.uniform(-1, 1, (len(filed), 40)), index=filed, columns=NAMES)
    month_before = profit.set_axis(filed.to_period("M") + 1).reindex(days.to_period("M")).fillna(0).to_numpy()
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, (len(days), 40)) + 0.002 * month_before, axis=0)
    return pd.DataFrame(prices, index=days, columns=NAMES), as_reports(profit, rng)


def as_reports(profit, rng):
    """The table of financials.py: one row for each company and filing day."""
    table = profit.rename_axis(index="filed", columns="company_id").stack().rename("profit").reset_index()
    figures = pd.DataFrame(rng.normal(size=(len(table), 4)), columns=FIN.INPUTS[1:])
    days = {name: table["filed"] for name in ("year_end", "sheet_end", "profit_filed", "revenue_filed", "sheet_filed")}
    return table.join(figures).assign(**days).reindex(columns=FIN.COLUMNS)


def funds(prices):
    """What stands for SPY and RSP."""
    return prices.mean(axis=1), prices.iloc[:, :20].mean(axis=1)


def volume(prices):
    return pd.DataFrame(1e6, index=prices.index, columns=prices.columns)


def study(prices, reports, folder, members=None, **exits):
    cash = pd.Series(0.0001, index=prices.index)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FIN, "FILE", folder / "financials.csv.gz")
        reports.to_csv(FIN.FILE, index=False)
        patch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                       # quick
        patch.setattr(C, "TOP_N", 5)
        patch.setattr(I, "RESAMPLES", 100)
        return W.study(prices, volume(prices), members, *funds(prices), cash, **exits, **WINDOW)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    prices, reports = made_up()
    return prices, reports, study(prices, reports, tmp_path_factory.mktemp("planted"))


@pytest.fixture
def learnt_from(monkeypatch):
    """What ridge is given each time it learns: (its inputs, what happened next)."""
    given, fit = [], M.fit_ridge
    monkeypatch.setattr(M, "fit_ridge", lambda X, y: given.append((X, y)) or fit(X, y))
    return given


def test_the_months_the_versions_and_the_deciding_pair_are_those_fixed_in_the_plan():
    assert (W.TRAIN_START, W.TEST) == ("2011-12-30", ("2015-12-31", "2023-11-30"))
    assert {name: (len(inputs), kind, without) for name, (inputs, kind, without) in W.VERSIONS.items()} == {
        "Ridge": (10, "ridge", None), "Ridge + financials": (15, "ridge", "Ridge"),
        "LightGBM": (10, "lgb", None), "LightGBM + financials": (15, "lgb", "LightGBM")}
    assert W.ALL == [*F.INPUTS, "profit", "profit_change", "revenue_growth", "asset_growth", "debt"]
    assert (W.MAIN, W.PLAIN) == ("Ridge + financials", "Ridge")


def test_what_the_reports_tell_is_found_only_by_the_versions_that_see_them(planted):
    _, _, out = planted
    scores = out["scores"].mean()
    assert list(out["scores"].columns) == list(W.VERSIONS) and len(out["scores"]) == 23    # the last one has no result
    assert min(scores[W.MAIN], scores[GBM]) > 0.3 and scores[["Ridge", "LightGBM"]].abs().max() < 0.1
    assert W.headline(out["ranges"]) == "Ridge picks winners once it sees company financials."
    for weights in out["versions"][W.MAIN]["fitted"]:
        assert list(weights.index) == W.ALL and weights.idxmax() == "profit"
    assert list(out["versions"]["Ridge"]["fitted"][0].index) == F.INPUTS
    assert (out["versions"][GBM]["fitted"][0].columns, out["versions"]["LightGBM"]["fitted"][0].columns) == (
        W.ALL, F.INPUTS)
    for name, without in ((W.MAIN, "Ridge"), (GBM, "LightGBM")):
        row = out["ahead"].loc[name]
        assert row["ahead"] == pytest.approx(scores[name] - scores[without])
        assert 0 < row["low"] < row["ahead"] < row["high"]
    earned = out["fifths"]
    assert earned.loc[5, W.MAIN] > earned.loc[1, W.MAIN] + 0.3 and earned.index.tolist() == [1, 2, 3, 4, 5]


def test_both_versions_learn_from_the_same_months_and_a_missing_figure_sits_in_the_middle(tmp_path, learnt_from):
    prices, reports = made_up()
    out = study(prices, reports[reports["company_id"] != "S07"], tmp_path)
    assert len(learnt_from) == 4                                                 # two versions, two Decembers
    for (X, y), (X_all, y_all), last in zip(learnt_from[:2], learnt_from[2:], ("2015-10-30", "2016-10-31")):
        pd.testing.assert_frame_equal(X_all[F.INPUTS], X)
        pd.testing.assert_series_equal(y_all, y)
        months = X.index.get_level_values("decision")
        assert (str(months.min().date()), str(months.max().date())) == ("2011-12-30", last)
        assert (X_all.xs("S07", level="stock")[FIN.INPUTS] == 0).all(axis=None)
        assert X_all.xs("S08", level="stock")["profit"].std() > 0.2
    day = months[-1]
    allowed = WF.eligible(prices, None, [day])
    pd.testing.assert_frame_equal(X.xs(day), F.Features(prices, volume(prices), funds(prices)[0], allowed)(day),
                                  check_names=False)                             # the ten inputs of experiments 4 and 5
    assert out["versions"][W.MAIN]["predictions"]["S07"].notna().all()           # ranked all the same
    assert out["known"] == pytest.approx(dict.fromkeys(FIN.INPUTS, 39 / 40))


def test_reports_filed_later_change_no_earlier_ranking_and_never_the_versions_without_them(planted, tmp_path):
    prices, reports, before = planted
    cut = pd.Timestamp("2016-12-30")                                             # a decision day
    later = reports["filed"] > cut
    changed = reports.copy()
    changed.loc[later, FIN.INPUTS] = np.random.default_rng(9).normal(size=(later.sum(), 5))
    after = study(prices, changed, tmp_path)
    for name, version in before["versions"].items():
        old, new = version["predictions"], after["versions"][name]["predictions"]
        early = old.index <= cut
        assert early.sum() == 13
        pd.testing.assert_frame_equal(old[early], new[early])
        assert old[~early].equals(new[~early]) == (name in ("Ridge", "LightGBM"))


def test_every_version_holds_its_own_top_stocks_and_leavers_follow_the_backtests_rules(tmp_path, learnt_from):
    prices, reports = made_up()
    prices.loc["2016-05-20":, "S38"] *= 10                                       # bought out: this never happened
    prices.loc["2016-05-20":, "S39"] = np.nan                                    # bankrupt
    members = pd.DataFrame(True, index=prices.index, columns=NAMES)
    members.loc[:"2016-03-15", "S00"] = False
    members.loc["2016-05-20":, ["S38", "S39"]] = False
    exits = dict(last_day={"S38": pd.Timestamp("2016-05-19")}, bankrupt={"S39"})
    out = study(prices, reports, tmp_path, members, **exits)
    decisions = WF.decision_days(prices.index, "2011-12-30")
    allowed = WF.eligible(prices, members, decisions)
    start = prices.index[prices.index.get_loc(pd.Timestamp("2015-12-31")) + 2]
    for name, version in out["versions"].items():
        predictions = version["predictions"]
        assert len(predictions) == 24
        assert (predictions.reindex(columns=NAMES).notna() == allowed.loc[predictions.index]).all(axis=None)
        held = WF.top_weights(predictions, allowed, prices.index, 5)
        daily = B.backtest(prices, held, 20, 2, **exits)["net"].loc[start:]
        pd.testing.assert_series_equal(out["daily"][f"{name} (20 bps)"], daily, check_names=False, check_freq=False)
    simple = B.run(prices, members, *funds(prices), **exits, top_n=5, first_decision="2015-12-31")[0].iloc[:, 1:]
    pd.testing.assert_frame_equal(out["daily"][simple.columns], simple, check_freq=False, check_names=False)
    assert out["known"] == pytest.approx(dict.fromkeys(FIN.INPUTS, 1.0))         # only of the stocks it could pick
    _, y = learnt_from[1]                                                        # what the second December learns from
    assert y[(pd.Timestamp("2016-04-29"), "S39")] == -0.5                        # it lost everything
    assert y[(pd.Timestamp("2016-04-29"), "S38")] < 0.5                          # and not ten times its price


def test_the_table_and_the_ranges_compare_what_they_say_over_cash(planted):
    _, _, out = planted
    daily, stats, ranges = out["daily"], out["stats"], out["ranges"]
    sharpe = (daily - 0.0001).mean() / daily.std() * np.sqrt(252)
    assert [name for name in stats.index if name in daily] == list(daily.columns) == [
        *(f"{name} (20 bps)" for name in W.VERSIONS), B.MOMENTUM, B.EQUAL_WEIGHT, "Buy & hold SPY", "Buy & hold RSP"]
    assert stats.loc[daily.columns, "Sharpe"].tolist() == pytest.approx(sharpe.tolist())
    for name, version in out["versions"].items():
        at_cost = [f"{name} ({cost})" for cost in ("no costs", "10 bps", "20 bps", "40 bps")]
        assert stats.loc[at_cost, "CAGR"].is_monotonic_decreasing
        assert f"{name} without {version['best_stock']} (20 bps)" in stats.index
    simple = [B.EQUAL_WEIGHT, B.MOMENTUM]
    assert ranges.groupby("strategy", sort=False)["versus"].agg(list).to_dict() == {
        "Ridge (20 bps)": simple, "Ridge + financials (20 bps)": ["Ridge (20 bps)", *simple],
        "LightGBM (20 bps)": simple, "LightGBM + financials (20 bps)": ["LightGBM (20 bps)", *simple]}
    for r in ranges.itertuples():
        assert r.sharpe_diff == pytest.approx(sharpe[r.strategy] - sharpe[r.versus])


@pytest.mark.parametrize("without, equal, momentum, sentence", [
    ((-0.1, 0.2), 0.1, 0.1, "No sign that company financials help."),
    ((0.0, 0.2), 0.1, 0.1, "No sign that company financials help."),
    ((-0.2, 0.0), -0.1, -0.1, "No sign that company financials help."),
    ((-0.2, -0.01), 0.1, 0.1, "Company financials made ridge worse."),
    ((0.01, 0.2), 0.0, 0.1, "Company financials helped ridge, but not enough."),
    ((0.01, 0.2), 0.1, -0.1, "Company financials helped ridge, but not enough."),
    ((0.01, 0.2), 0.01, 0.01, "Ridge picks winners once it sees company financials.")])
def test_only_the_ranges_of_ridge_with_financials_decide_the_sentence(without, equal, momentum, sentence):
    main, plain = "Ridge + financials (20 bps)", "Ridge (20 bps)"
    ranges = pd.DataFrame([[plain, B.EQUAL_WEIGHT, -0.9, -0.5], [plain, B.MOMENTUM, 0.5, 0.9],
                           [main, plain, *without], [main, B.EQUAL_WEIGHT, equal, 0.9],
                           [main, B.MOMENTUM, momentum, 0.9],
                           ["LightGBM + financials (20 bps)", "LightGBM (20 bps)", 0.5, 0.9]],
                          columns=["strategy", "versus", "sharpe_low", "sharpe_high"])
    assert W.headline(ranges) == sentence


def test_the_fingerprint_is_that_of_the_figures_and_not_of_the_packing(tmp_path, monkeypatch):
    monkeypatch.setattr(FIN, "FILE", tmp_path / "f.gz")
    marks = []
    for text, packed_at in ((b"a", 1), (b"a", 2), (b"b", 2)):
        FIN.FILE.write_bytes(gzip.compress(text, mtime=packed_at))
        marks.append(W.fingerprint())
    assert marks[0] == marks[1] != marks[2] and len(marks[0]) == 12


def test_a_run_is_saved_as_a_numbered_experiment_before_it_is_shown_with_nothing_from_2024(
        member_history, monkeypatch, capsys):
    monkeypatch.setattr(M, "fit_lgb", functools.partial(M.fit_lgb, rounds=5))                       # quick
    rng = np.random.default_rng(1)
    filed = pd.date_range("2011-03-01", "2024-06-01", freq="QS") + pd.Timedelta(days=30)
    names = [f"C{i:02d}" for i in range(25)]
    monkeypatch.setattr(FIN, "FILE", member_history / "financials.csv.gz")
    profit = pd.DataFrame(rng.normal(size=(len(filed), 25)), index=filed, columns=names)
    as_reports(profit, rng).to_csv(FIN.FILE, index=False)
    left, given, run_study = ({"C03": pd.Timestamp("2019-05-15")}, {"C04"}), [], W.study
    monkeypatch.setattr(B, "departures", lambda members, reasons: left)
    monkeypatch.setattr(W, "study", lambda *args: given.extend(args) or run_study(*args))
    asked, shown, save_run = [], [], E.save_run
    for module, name in ((W.D, "load_panel"), (W.D, "benchmark_prices"), (FIN, "load")):
        def loader(*args, load=getattr(module, name), **kwargs):
            answer = load(*args, **kwargs)
            asked.append((load.__name__, max(answer["filed"] if load.__name__ == "load" else
                                             answer[0].index if isinstance(answer, tuple) else answer.index)))
            return answer
        monkeypatch.setattr(module, name, loader)

    def save_and_note_what_was_shown(*args, **kwargs):
        save_run(*args, **kwargs)
        shown.append(capsys.readouterr().out)

    monkeypatch.setattr(E, "save_run", save_and_note_what_was_shown)
    W.main(["--note", "made-up prices and reports"])
    assert [name for name, _ in asked] == ["load_panel", "benchmark_prices", "benchmark_prices", "load"]
    assert max(day for _, day in asked) < pd.Timestamp("2024-01-01")             # both files run to June 2024
    assert tuple(given[6:]) == (*left, *W.TEST)
    assert len(shown) == 1 and "Headline" not in shown[0]

    folder = member_history / "results" / "exp_001_with_financials"
    assert {p.name for p in folder.iterdir()} == {
        "config_snapshot.json", "output.txt", "stats.csv", "comparison.csv", "daily_returns.csv", "monthly_scores.csv",
        "score_differences.csv", "fifths.csv"}
    printed, saved = capsys.readouterr().out, (folder / "output.txt").read_text(encoding="utf-8")
    assert saved in printed and "Period: 2016-01-04 to 2023-12-29, 96 decisions; models retrained each December from " \
                                "2015-12-31 to 2022-12-30, on earlier months only and none before 2011-12-30" in saved
    snapshot = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(folder / "comparison.csv")
    assert snapshot["headline"] == W.headline(comparison) and snapshot["headline_model"] == W.MAIN
    assert f"Headline, worded before the run: {snapshot['headline']}" in saved
    assert snapshot["financials_fingerprint"] == W.fingerprint() and snapshot["data_fingerprint"] == "made-up"
    assert (snapshot["top_n"], snapshot["delay_days"], snapshot["cost_bps_per_side"]) == (5, 2, 20)
    weights, choices = snapshot["ridge_weights"], snapshot["lightgbm_choices"]
    assert list(weights) == ["Ridge", W.MAIN] and list(choices) == ["LightGBM", GBM]
    assert len(snapshot["retrain_days"]) == 8
    assert all(list(learnt) == snapshot["retrain_days"] for learnt in (*weights.values(), *choices.values()))
    assert list(weights["Ridge"]["2015-12-31"]) == F.INPUTS and list(weights[W.MAIN]["2022-12-30"]) == W.ALL
    assert snapshot["inputs"] == {name: inputs for name, (inputs, _, _) in W.VERSIONS.items()}
    assert snapshot["share_known"] == dict.fromkeys(FIN.INPUTS, 1.0)
    daily = pd.read_csv(folder / "daily_returns.csv", index_col="date")
    assert daily.shape[1] == 8 and (daily.index[0], daily.index[-1]) == ("2016-01-04", "2023-12-29")
    assert not np.allclose(daily["Buy & hold SPY"], daily["Buy & hold RSP"])
    assert len(pd.read_csv(folder / "monthly_scores.csv", index_col="decision")) == 95
    assert "exp_001_with_financials" in (member_history / "results" / "runs.csv").read_text(encoding="utf-8")
