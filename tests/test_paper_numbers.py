"""Tests for paper_numbers.py: the published file against the real saved results, and the whole run on made-up ones."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.engine import walkforward as WF
from mvm.experiments import danger as DG
from mvm.experiments import paper_numbers as P
from mvm.experiments import replay as RP
from mvm.sources import data as D

ABOUT = ["part", "period", "name", "minus", "measure"]              # what a number is; the rest is the number


def published(results):
    """The saved file, with one line for each number."""
    return pd.read_csv(results / "paper_numbers.csv", keep_default_na=False,
                       converters=dict.fromkeys(["value", "low", "high"], lambda x: float(x or "nan"))).set_index(ABOUT)


def test_the_published_numbers_are_those_of_the_saved_results(monkeypatch):
    """The real files. The cash rate and the prices are not in the repo, so this leaves out the numbers of the
    Sharpe ratios and checks only that ridge's training scores fit together."""
    monkeypatch.setattr(D, "daily_cash", lambda days: pd.Series(0.0, index=days))
    saved = published(P.E.RESULTS)
    again = pd.DataFrame(P.from_the_saved_files()).astype({"first": str, "last": str}).set_index(ABOUT)
    training = saved.loc["training"]
    assert saved.index.is_unique and list(again.index) == list(saved.index[:-len(training)])
    behind, numbers = ["first", "last", "count"], ["value", "low", "high"]
    pd.testing.assert_frame_equal(again[behind], saved.loc[again.index, behind])
    checked = again.index[again.index.get_level_values("measure") != "Sharpe"]
    assert len(checked) == 40
    np.testing.assert_allclose(saved.loc[checked, numbers], again.loc[checked, numbers].astype(float), rtol=1e-6)
    average, models = training.iloc[0], training.iloc[1:]
    assert len(models) == 11 and average["value"] == pytest.approx(models["value"].mean(), abs=1e-8)
    assert models["count"].tolist() == list(range(58, 179, 12)) and average["last"] == "2022-10-31"


# The whole run, on made-up tables and prices

@pytest.fixture
def results(member_history):
    """A results folder with made-up scores and returns."""
    rng, models = np.random.default_rng(5), ["Ridge", "LightGBM"]
    months = pd.bdate_range("2012-12-31", "2024-03-29", freq="BME").drop("2023-11-30")       # it has no score
    days = pd.bdate_range("2013-01-03", "2024-04-30")
    tables = {"replay/monthly_scores": (months, models),
              "replay/before_costs": (days, [*models, "Momentum", "Equal weight"]),
              "exp_007_danger/monthly_scores": (months[:131], DG.RANKINGS),
              "danger_final/monthly_scores": (months[131:], DG.RANKINGS),
              "exp_009_industries/monthly_scores": (pd.bdate_range("1949-12-30", periods=80, freq="BME"), models),
              "industries_final/monthly_scores": (pd.bdate_range("1999-12-31", periods=40, freq="BME"), models)}
    for file, (index, names) in tables.items():
        path = member_history / "results" / f"{file}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 0.01 if index is days else 0.1
        made_up = rng.normal(size / 10, size, (len(index), len(names)))
        pd.DataFrame(made_up, index=index, columns=list(names)).to_csv(path)
    return member_history / "results"


@pytest.fixture
def ridge_run(results, monkeypatch):
    """The folder of a real ridge run on made-up prices, which stands in for experiment 4."""
    WF.run_model("ridge", save="ridge")
    monkeypatch.setattr(RP, "FINGERPRINT", "made-up")
    monkeypatch.setattr(RP, "MODEL_RUNS", {"Ridge": "exp_010_ridge", "LightGBM": "not needed"})
    return results / "exp_010_ridge"


def averages(monthly, seed=0):
    """The average of each resample, one at a time: blocks of 6 months that go on from the start after the end."""
    twice, n = np.tile(monthly, 2), len(monthly)
    starts = np.random.default_rng(seed).integers(0, n, size=(I.RESAMPLES, -(-n // 6)))
    return np.array([np.concatenate([twice[s:s + 6] for s in blocks])[:n].mean() for blocks in starts])


def test_every_number_comes_from_its_own_table_and_period(results, ridge_run, capsys):
    runs = (results / "runs.csv").read_bytes()
    P.main()
    saved = published(results)
    read = lambda file: pd.read_csv(results / f"{file}.csv", index_col=0, parse_dates=True)

    def same(about, *numbers):
        found = saved.loc[about, ["value", "low", "high"]].dropna().tolist()
        assert found == pytest.approx(numbers, abs=1e-7), about

    def same_score(about, monthly):
        same((*about, "score"), monthly.mean(), *np.percentile(averages(monthly), [5, 95]))

    scores = read("replay/monthly_scores")
    har = "Standard formula (HAR)"
    for period, winners, danger in [("2013 to 2023", scores.iloc[:131], read("exp_007_danger/monthly_scores")),
                                    ("2024 to 2026", scores.iloc[131:], read("danger_final/monthly_scores"))]:
        for model in winners:
            same_score(("winners", period, model, ""), winners[model])
        for name in danger:
            same_score(("danger", period, name, ""), danger[name])
            if name != har:
                same_score(("danger", period, name, har), danger[name] - danger[har])
    assert len(saved.loc["danger"]) == 2 * (5 + 4)

    before, since = read("exp_009_industries/monthly_scores"), read("industries_final/monthly_scores")
    for model in before:
        same_score(("industries", "2000 to 2026", model, ""), since[model])
        fell = averages(before[model], seed=0) - averages(since[model], seed=1)
        same(("industries", "1950 to 1999 minus 2000 to 2026", model, "", "score"),
             before[model].mean() - since[model].mean(), *np.percentile(fell, [5, 95]))

    daily = read("replay/before_costs")
    cash = pd.Series(0.0001, index=daily.index)
    for period, days in {"2013 to 2023": daily.loc[:"2023"], "2024 to 2026": daily.loc["2024":]}.items():
        for name, returns in days.items():
            same(("before costs", period, name, "", "yearly return"), (1 + returns).prod() ** (252 / len(days)) - 1)
        for model in ("Ridge", "LightGBM"):
            gap = I.compare(days[model], days["Equal weight"], resamples=I.RESAMPLES, cash=cash)
            same(("before costs", period, model, "Equal weight", "Sharpe"),
                 gap["sharpe_diff"], gap["sharpe_low"], gap["sharpe_high"])

    printed = capsys.readouterr().out
    value, low, high = saved.loc[("winners", "2024 to 2026", "Ridge", "", "score"), ["value", "low", "high"]]
    assert f"{value:+.3f} [{low:+.3f}, {high:+.3f}]" in printed and f"Saved {len(saved)} numbers" in printed
    assert (results / "runs.csv").read_bytes() == runs                      # not an experiment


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
    assert "Not saved: ridge's score on its own training months" in printed
    assert not (results / "paper_numbers.csv").exists()
