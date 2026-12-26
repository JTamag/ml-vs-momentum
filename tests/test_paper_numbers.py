"""Tests for paper_numbers.py: the published file against the paper and the real saved results, and the whole run on
made-up ones."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from test_industries import LONGER, SHORT, as_french_file, downloaded, made_up, prices_by_hand

from mvm.engine import baseline as B
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import model as M
from mvm.engine import walkforward as WF
from mvm.experiments import danger as DG
from mvm.experiments import industries as IND
from mvm.experiments import paper_numbers as P
from mvm.experiments import replay as RP
from mvm.sources import data as D

ABOUT = ["part", "period", "name", "minus", "measure"]              # what a number is
NUMBERS = ["value", "low", "high", "low_95", "high_95"]             # the number, its 90% range and its 95% range

# Numbers of the paper as it prints them, in the order of NUMBERS. A dot skips one that is not given
PAPER = """
danger; 2013 to 2023; LightGBM (22 inputs); Ridge (22 inputs); score; +0.0068 +0.0050 +0.0087
danger; 2024 to 2026; LightGBM (22 inputs); Ridge (22 inputs); score; +0.0080 +0.0063 +0.0099
after costs; 2013 to 2023; Ridge; Equal weight; Sharpe; . . . -0.476 -0.072
after costs; 2013 to 2023; LightGBM; Equal weight; Sharpe; . . . -0.582 -0.166
after costs; 2024 to 2026; Ridge; Equal weight; Sharpe; . . . -0.974 +0.131
after costs; 2024 to 2026; LightGBM; Equal weight; Sharpe; . . . -0.875 +0.117
industries before costs; 1950 to 1999; Ridge; ; yearly return; 19.5%
industries before costs; 1950 to 1999; LightGBM; ; yearly return; 19.6%
industries before costs; 1950 to 1999; Momentum over 6 months; ; yearly return; 16.1%
industries before costs; 1950 to 1999; Momentum over 12 months; ; yearly return; 19.0%
industries before costs; 1950 to 1999; Equal weight; ; yearly return; 13.0%
industries before costs; 2000 to 2026; Ridge; ; yearly return; 11.5%
industries before costs; 2000 to 2026; LightGBM; ; yearly return; 10.9%
industries before costs; 2000 to 2026; Momentum over 6 months; ; yearly return; 11.9%
industries before costs; 2000 to 2026; Momentum over 12 months (added later); ; yearly return; 12.4%
industries before costs; 2000 to 2026; Equal weight; ; yearly return; 10.3%
industries after costs; 1950 to 1999; Ridge; Equal weight; Sharpe; . . . +0.146 +0.429
industries after costs; 2000 to 2026; Ridge; Equal weight; Sharpe; . . . -0.221 +0.136
industries after costs; 2000 to 2026; Momentum over 12 months (added later); ; yearly return; 11.1%
industries after costs; 2000 to 2026; Momentum over 12 months (added later); ; Sharpe; +0.51
industries after costs; 2000 to 2026; Momentum over 12 months (added later); ; worst fall; -56.8%
industries after costs; 2000 to 2026; Momentum over 12 months (added later); Equal weight; Sharpe; +0.01 -0.15 +0.16
"""


def published(results):
    """The saved file, with one line for each number."""
    return pd.read_csv(results / "paper_numbers.csv", keep_default_na=False,
                       converters=dict.fromkeys(NUMBERS, lambda x: float(x or "nan"))).set_index(ABOUT)


# The published file

def test_the_published_file_has_the_numbers_of_the_paper():
    saved, given = published(P.E.RESULTS), 0
    for line in PAPER.strip().splitlines():
        *about, numbers = (part.strip() for part in line.split(";"))
        for column, printed in zip(NUMBERS, numbers.split()):
            if printed != ".":
                decimals = len(printed.strip("%").split(".")[1])
                style = f"{{:.{decimals}%}}" if printed.endswith("%") else f"{{:+.{decimals}f}}"
                assert style.format(saved.loc[tuple(about), column]) == printed, line
                given += 1
    assert given == 34
    ranged = saved[saved["low"].notna()]
    assert len(ranged) == 41 and saved["low_95"].notna().equals(saved["low"].notna())
    assert (ranged[["low_95", "low", "value", "high", "high_95"]].diff(axis=1).iloc[:, 1:] > 0).all(axis=None)
    since_2000 = [name for _, period, name, *_ in saved.index if period == "2000 to 2026" and "12 months" in name]
    assert set(since_2000) == {"Momentum over 12 months (added later)"} and len(since_2000) == 5


def test_the_published_numbers_are_those_of_the_saved_results(monkeypatch):
    """The real files. The prices, the industry returns and the cash rate are not in the repo, so what needs them is
    held against the tables that the runs saved, or only has to fit together."""
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.0, index=days))
    monkeypatch.setattr(P, "minus_equal_weight", lambda part, period, name, strategy, *others: P.row(
        part, period, name, "Sharpe", np.nan, strategy.index, P.EQUAL))
    saved = published(P.E.RESULTS)
    again = pd.DataFrame(P.from_the_saved_files()).astype({"first": str, "last": str}).set_index(ABOUT)
    training = saved.loc["training"]
    assert saved.index.is_unique and list(again.index) == list(saved.index[:len(again)])
    assert len(saved) == len(again) + 16 + len(training)                    # 16 on the industry groups' returns
    behind = ["first", "last", "count"]
    pd.testing.assert_frame_equal(again[behind], saved.loc[again.index, behind])
    checked = again.index[again.index.get_level_values("measure") != "Sharpe"]
    assert len(checked) == 42
    np.testing.assert_allclose(saved.loc[checked, NUMBERS], again.loc[checked, NUMBERS].astype(float), rtol=1e-6)

    # After costs: the Sharpe ratios minus equal weight's, with four decimals in the runs' own tables
    replay = pd.read_csv(P.E.RESULTS / "replay" / "comparison.csv", index_col="run")
    old, new = "2013 to 2023", "2024 to 2026"
    runs = {("after costs", old, "Ridge"): replay.loc["exp_004_ridge"],
            ("after costs", old, "LightGBM"): replay.loc["exp_005_lightgbm"],
            ("after costs", new, "Ridge"): replay.loc["final_check"],
            ("after costs", new, "LightGBM"): replay.loc["final_check"]}
    for period, folder in zip(P.INDUSTRIES, P.INDUSTRY_RUNS):
        runs["industries after costs", period, "Ridge"] = pd.read_csv(P.E.RESULTS / folder / "comparison.csv")
        stats = pd.read_csv(P.E.RESULTS / folder / "stats.csv", index_col="strategy")["cagr"]
        for model in ("Ridge", "LightGBM"):
            about = "industries before costs", period, model, "", "yearly return"
            assert saved.loc[about, "value"] == stats[f"{model} (no costs)"]
    for about, table in runs.items():
        own = table.set_index(["strategy", "versus"]).loc[(f"{about[2]} (20 bps)", B.EQUAL_WEIGHT)]
        found = saved.loc[(*about, "Equal weight", "Sharpe"), ["value", "low", "high"]].tolist()
        assert found == pytest.approx(own[["sharpe_diff", "sharpe_low", "sharpe_high"]].tolist(), abs=5.1e-5), about
    eleven = pd.read_csv(P.E.RESULTS / "exp_011_industries_momentum_12" / "stats.csv", index_col="strategy")["cagr"]
    longer = saved.loc[("industries before costs", "1950 to 1999", "Momentum over 12 months", "", "yearly return")]
    assert longer["value"] == pytest.approx(eleven["Momentum, 12 months (no costs)"], abs=5.1e-4)

    average, models = training.iloc[0], training.iloc[1:]
    assert len(models) == 11 and average["value"] == pytest.approx(models["value"].mean(), abs=1e-8)
    assert models["count"].tolist() == list(range(58, 179, 12)) and average["last"] == "2022-10-31"


# The whole run, on made-up tables, prices and industry groups

NEWEST = ("1999-12-31", "2000-07-31", "2000-08-31")                 # stands for 2000 to 2026


@pytest.fixture
def results(member_history, downloaded, monkeypatch):
    """A results folder with made-up scores and returns, and a made-up file of industry groups. As in the real folder,
    momentum and equal weight on the groups are those of baseline.run."""
    rng, models = np.random.default_rng(5), ["Ridge", "LightGBM"]
    months = pd.bdate_range("2012-12-31", "2024-03-29", freq="BME").drop("2023-11-30")       # it has no score
    days = pd.bdate_range("2013-01-03", "2024-04-30")
    everyone = [*models, "Momentum", "Equal weight"]
    tables = {"replay/monthly_scores": (months, models),
              "replay/before_costs": (days, everyone), "replay/after_costs": (days, everyone),
              "exp_007_danger/monthly_scores": (months[:131], DG.RANKINGS),
              "danger_final/monthly_scores": (months[131:], DG.RANKINGS),
              "exp_009_industries/monthly_scores": (pd.bdate_range("1949-12-30", periods=80, freq="BME"), models),
              "industries_final/monthly_scores": (pd.bdate_range("1999-12-31", periods=40, freq="BME"), models)}

    def save(file, table):
        path = member_history / "results" / f"{file}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, float_format="%.8g")

    for file, (index, names) in tables.items():
        size = 0.01 if index is days else 0.1
        numbers = rng.normal(size / 10, size, (len(index), len(names)))
        save(file, pd.DataFrame(numbers, index=index, columns=list(names)))

    returns = made_up(days=LONGER)                                  # 20 groups, 1990 to August 2000
    downloaded(as_french_file(returns, -returns))
    monkeypatch.setattr(IND, "TEST", SHORT)                         # stands for 1950 to 1999
    monkeypatch.setattr(IND, "FINAL", NEWEST)
    prices, market = IND.as_prices(returns)
    for folder, (first, _, end) in zip(P.INDUSTRY_RUNS, (SHORT, NEWEST)):
        daily, _ = B.run(prices.loc[:end], None, market, first_decision=first, top_n=10)
        daily["Ridge (20 bps)"] = rng.normal(0.001, 0.01, len(daily))
        save(f"{folder}/daily_returns", daily)
        save(f"{folder}/stats", pd.DataFrame({"cagr": rng.uniform(0.1, 0.2, 2).round(3)}, index=pd.Index(
            [f"{model} (no costs)" for model in models], name="strategy")))
    return member_history / "results"


@pytest.fixture
def ridge_run(results, monkeypatch):
    """The folder of a real ridge run on made-up prices, which stands in for experiment 4."""
    WF.run_model("ridge", save="ridge")
    monkeypatch.setattr(RP, "FINGERPRINT", "made-up")
    monkeypatch.setattr(RP, "MODEL_RUNS", {"Ridge": "exp_010_ridge", "LightGBM": "not needed"})
    return results / "exp_010_ridge"


def resamples(n, block, seed=0):
    """The rows of each resample, one at a time: blocks that go on from the start after the end."""
    for starts in np.random.default_rng(seed).integers(0, n, size=(I.RESAMPLES, -(-n // block))):
        yield np.concatenate([np.arange(s, s + block) % n for s in starts])[:n]


def averages(monthly, seed=0):
    return np.array([monthly.to_numpy()[rows].mean() for rows in resamples(len(monthly), 6, seed)])


def sharpe(daily):
    return daily.mean() / daily.std(ddof=1) * np.sqrt(252)


def held_by_hand(prices, first, end, choose):
    """Daily returns before and after costs of equal slices of the groups that choose() gives for each month's last
    day, bought on the next close and kept until the close after the next month's last day. The first day pays 20
    bps on everything that was bought or sold."""
    days, before, after, had = prices.index, [], [], pd.Series(0.0, index=prices.columns)
    decisions = [d for d, later in zip(days, days[1:]) if d.month != later.month]
    decisions = [days.get_loc(d) for d in decisions if pd.Timestamp(first) <= d] + [len(days) - 1]
    for i, j in zip(decisions, decisions[1:]):
        chosen = choose(prices.iloc[:i + 1])
        target = pd.Series(1 / len(chosen), index=chosen).reindex(prices.columns, fill_value=0.0)
        worth = (prices.iloc[i + 1:j + 2] / prices.iloc[i + 1] * target).fillna(0)
        total = worth.sum(axis=1)
        earned = total.pct_change().iloc[1:]
        before.append(earned.copy())
        earned.iloc[0] -= 0.0020 * (target - had).abs().sum()
        after.append(earned)
        had = worth.iloc[-1] / total.iloc[-1]
    return [pd.concat(parts).loc[:end] for parts in (before, after)]


def test_every_number_comes_from_its_own_table_and_period(results, ridge_run, capsys):
    runs = (results / "runs.csv").read_bytes()
    P.main()
    saved = published(results)
    read = lambda file: pd.read_csv(results / f"{file}.csv", index_col=0, parse_dates=True)
    checked = set()

    def same(about, value, resampled=None):
        ends = [] if resampled is None else np.percentile(resampled, [5, 95, 2.5, 97.5]).tolist()
        assert saved.loc[about, NUMBERS].dropna().tolist() == pytest.approx([value, *ends], abs=1e-7), about
        checked.add(about)

    def same_score(about, monthly):
        same((*about, "score"), monthly.mean(), averages(monthly))

    def same_sharpe_gap(about, strategy, equal):
        over = [(daily - 0.0001).to_numpy() for daily in (strategy, equal)]
        gaps = [sharpe(over[0][rows]) - sharpe(over[1][rows]) for rows in resamples(len(strategy), 21)]
        same((*about, "Equal weight", "Sharpe"), sharpe(over[0]) - sharpe(over[1]), gaps)
        by_engine = I.compare(strategy, equal, resamples=I.RESAMPLES, cash=pd.Series(0.0001, index=strategy.index))
        assert saved.loc[(*about, "Equal weight", "Sharpe"), ["value", "low", "high"]].tolist() == pytest.approx(
            [by_engine[name] for name in ("sharpe_diff", "sharpe_low", "sharpe_high")], abs=1e-7)

    yearly = lambda returns: (1 + returns).prod() ** (252 / len(returns)) - 1

    scores = read("replay/monthly_scores")
    har, ridge, lgb = "Standard formula (HAR)", "Ridge (22 inputs)", "LightGBM (22 inputs)"
    for period, winners, danger in [("2013 to 2023", scores.iloc[:131], read("exp_007_danger/monthly_scores")),
                                    ("2024 to 2026", scores.iloc[131:], read("danger_final/monthly_scores"))]:
        for model in winners:
            same_score(("winners", period, model, ""), winners[model])
        for name in danger:
            same_score(("danger", period, name, ""), danger[name])
            if name != har:
                same_score(("danger", period, name, har), danger[name] - danger[har])
        same_score(("danger", period, lgb, ridge), danger[lgb] - danger[ridge])
    assert I.mean_range(winners[model], 6, I.RESAMPLES) == pytest.approx(
        saved.loc[("winners", period, model, "", "score"), ["value", "low", "high"]].tolist(), abs=1e-7)

    before, since = read("exp_009_industries/monthly_scores"), read("industries_final/monthly_scores")
    for model in before:
        same_score(("industries", "1950 to 1999", model, ""), before[model])
        same_score(("industries", "2000 to 2026", model, ""), since[model])
        same(("industries", "1950 to 1999 minus 2000 to 2026", model, "", "score"), before[model].mean()
             - since[model].mean(), averages(before[model], seed=0) - averages(since[model], seed=1))

    for part, daily in (("before costs", read("replay/before_costs")), ("after costs", read("replay/after_costs"))):
        for period, days in {"2013 to 2023": daily.loc[:"2023"], "2024 to 2026": daily.loc["2024":]}.items():
            for name in days if part == "before costs" else []:
                same((part, period, name, "", "yearly return"), yearly(days[name]))
            for model in ("Ridge", "LightGBM"):
                same_sharpe_gap((part, period, model), days[model], days["Equal weight"])

    # The industry groups: the models as saved, the simple rules by hand
    prices = prices_by_hand(made_up(days=LONGER))
    rose_most = lambda days: lambda past: (past.iloc[-22] / past.iloc[-22 - days] - 1).nlargest(10).index
    rules = {"Momentum over 6 months": rose_most(126), "Momentum over 12 months": rose_most(231),
             "Equal weight": lambda past: past.columns[past.iloc[-1].notna()]}
    for period, folder, (first, _, end) in zip(P.INDUSTRIES, P.INDUSTRY_RUNS, (SHORT, NEWEST)):
        stats = pd.read_csv(results / folder / "stats.csv", index_col="strategy")["cagr"]
        for model in ("Ridge", "LightGBM"):
            same(("industries before costs", period, model, "", "yearly return"), stats[f"{model} (no costs)"])
        held = {name: held_by_hand(prices, first, end, choose) for name, choose in rules.items()}
        later = "Momentum over 12 months" + (" (added later)" if first == "1999-12-31" else "")
        for name, (gross, _) in held.items():
            about = "industries before costs", period, later if "12 months" in name else name, "", "yearly return"
            same(about, yearly(gross))
            assert saved.loc[about, ["first", "last", "count"]].tolist() == [
                str(gross.index[0].date()), end, len(gross)]
        daily = read(f"{folder}/daily_returns")
        same_sharpe_gap(("industries after costs", period, "Ridge"), daily["Ridge (20 bps)"], daily[B.EQUAL_WEIGHT])
    twelve, equal = held["Momentum over 12 months"][1], held["Equal weight"][1]         # since 2000, after costs
    about, worth = ("industries after costs", period, later), (1 + twelve).cumprod()
    same((*about, "", "yearly return"), yearly(twelve))
    same((*about, "", "Sharpe"), sharpe(twelve - 0.0001))
    same((*about, "", "worst fall"), (worth / worth.cummax() - 1).min())
    same_sharpe_gap(about, twelve, equal)
    assert checked == {about for about in saved.index if about[0] != "training"}

    printed = capsys.readouterr().out
    r = saved.loc[("winners", "2013 to 2023", "Ridge", "", "score"), NUMBERS].map("{:+.3f}".format)
    assert f"{r['value']} [{r['low']}, {r['high']}]" in printed and f"[{r['low_95']}, {r['high_95']}]" in printed
    assert r["low"] != r["low_95"] and f"Saved {len(saved)} numbers" in printed
    assert (results / "runs.csv").read_bytes() == runs                      # not an experiment


def test_no_model_is_trained_or_asked_on_the_years_that_were_locked(results, monkeypatch):
    def stop(*args, **kwargs):
        pytest.fail("a model on the industry groups")
    for module, name in [(M, "fit_ridge"), (M, "fit_lgb"), (M, "predict_ridge"), (M, "predict_lgb"),
                         (WF, "walk_forward"), (IND, "study")]:
        monkeypatch.setattr(module, name, stop)
    opened, load = [], IND.load_groups
    monkeypatch.setattr(IND, "load_groups", lambda *, final=False: opened.append(final) or load(final=final))
    rows, same_file = P.industry_returns()
    assert opened == [True] and same_file and len(rows) == 16


def test_each_ridge_model_is_scored_on_the_months_it_learned_from_and_nothing_later(ridge_run, monkeypatch):
    opened, load = [], D.load_panel
    monkeypatch.setattr(D, "load_panel", lambda final=False: opened.append(final) or load(final))
    scores = P.training_scores()
    assert opened == [False] and [d.year for d in scores] == list(range(2012, 2023))

    # Each score again, from the weights that the run saved, rounded to four decimals
    prices, volume, members = load()
    decisions = WF.decision_days(prices.index)
    allowed = WF.eligible(prices, members, decisions)
    returns = WF.forward_returns(prices, decisions)
    features = F.Features(prices, volume, D.benchmark_prices("SPY"), allowed)
    snapshot = json.loads((ridge_run / "config_snapshot.json").read_text(encoding="utf-8"))
    for (day, monthly), weights in zip(scores.items(), snapshot["ridge_weights"].values()):
        months = decisions[decisions < f"{day.year}-11-01"]                 # November's result is not known yet
        assert list(monthly.index) == list(months)
        by_hand = [spearmanr(features(d) @ pd.Series(weights), returns.loc[d]).statistic for d in months]
        assert monthly.mean() == pytest.approx(np.mean(by_hand), abs=0.002)

    snapshot["ridge_weights"]["2022-12-30"]["beta"] += 0.0001
    (ridge_run / "config_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="not the ridge models that experiment 4 saved"):
        P.training_scores()


def test_without_our_price_files_it_prints_the_rest_and_saves_nothing(results, monkeypatch, capsys):
    monkeypatch.setattr(P, "training_scores", lambda: pytest.fail("no training without our price files"))
    P.main()
    printed = capsys.readouterr().out
    assert "Standard formula (HAR), score" in printed and "LightGBM minus Equal weight, Sharpe" in printed
    assert "Momentum over 12 months (added later), worst fall" in printed
    assert "Not saved: ridge's score on its own training months" in printed and "has changed" not in printed
    assert not (results / "paper_numbers.csv").exists()


@pytest.mark.parametrize("folder, name", [("exp_009_industries", B.MOMENTUM), ("industries_final", B.EQUAL_WEIGHT)])
def test_with_a_changed_industry_file_it_says_so_and_saves_nothing(folder, name, results, monkeypatch, capsys):
    file = results / folder / "daily_returns.csv"
    daily = pd.read_csv(file, index_col=0)
    daily.iloc[-1, daily.columns.get_loc(name)] += 1e-5
    daily.to_csv(file)
    monkeypatch.setattr(RP, "FINGERPRINT", "made-up")                       # the price files are ours
    monkeypatch.setattr(P, "training_scores", dict)
    monkeypatch.setattr(P, "training", lambda scores: [])
    P.main()
    printed = capsys.readouterr().out
    assert "Not saved: the industry file has changed since the saved runs" in printed and "price files" not in printed
    assert not (results / "paper_numbers.csv").exists()
