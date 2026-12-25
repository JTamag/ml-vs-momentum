"""Tests for explain.py: the hidden bets, the random pickers, ridge's saved weights and the saved run
(made-up prices and styles)."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from mvm.engine import experiment as E
from mvm.engine import features as F
from mvm.engine import inference as I
from mvm.experiments import explain as X
from mvm.experiments import replay as RP
from mvm.sources import data as D

DAYS = pd.bdate_range("2013-01-03", periods=600)


def french_file(table):
    """A table of daily returns as Kenneth French writes it: in percent, between other lines."""
    rows = [f"{day:%Y%m%d}," + ",".join(f"{100 * value:9.4f}" for value in row)
            for day, row in zip(table.index, table.to_numpy())]
    return "\n".join(["Made up", "", "," + ",".join(table.columns), *rows, "", "Copyright"])


def made_up_bet(days=DAYS, seed=0):
    """Styles, and a model that is half a market ahead, bets against recent winners and adds 0.04% a day."""
    rng = np.random.default_rng(seed)
    styles = pd.DataFrame(rng.normal(0.0002, 0.006, (len(days), 6)), index=days, columns=list(X.STYLES.values()))
    gap = 0.5 * styles["Whole market"] - 0.3 * styles["Recent winners"] + 0.0004 + rng.normal(0, 0.001, len(days))
    extra_costs = pd.Series(np.where(np.arange(len(days)) % 21 == 0, 0.002, 0.0), index=days)
    return gap, extra_costs, styles


# The hidden bet

@pytest.mark.filterwarnings("error")
def test_the_styles_come_from_both_files_on_the_days_they_share(monkeypatch):
    five = pd.DataFrame(0.01, index=DAYS[1:5], columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    momentum = pd.DataFrame({"Mom   ": [0.04, 0.02, -0.9999, 0.03]}, index=DAYS[:4])        # -99.99: missing
    files = dict(zip(X.FACTOR_FILES, (french_file(five), french_file(momentum))))
    monkeypatch.setattr(D, "french_text", lambda url: files[url.removeprefix(D.FRENCH_FOLDER)])
    styles = X.style_returns()
    assert list(styles.columns) == ["Whole market", "Small companies", "Cheap companies", "Profitable companies",
                                    "Companies that invest little", "Recent winners"]
    assert list(styles.index) == [DAYS[1], DAYS[3]]
    assert styles["Recent winners"].tolist() == pytest.approx([0.02, 0.03])
    assert styles["Whole market"].tolist() == pytest.approx([0.01, 0.01])


def test_planted_bets_are_found_and_the_parts_add_up_to_the_gap_after_costs():
    gap, extra_costs, styles = made_up_bet()
    out = X.hidden_bet(gap, extra_costs, styles)
    assert list(out.index) == [*X.STYLES.values(), "Unexplained", "Extra trading costs", "Total"]
    planted = [0.5, 0, 0, 0, 0, -0.3]
    assert out["weight"].dropna().tolist() == pytest.approx(planted, abs=0.02)
    year = 252 * 100
    assert out.loc["Whole market", "points"] == pytest.approx(
        out.loc["Whole market", "weight"] * styles["Whole market"].mean() * year)
    assert out.loc["Unexplained", "points"] == pytest.approx(0.0004 * year, abs=2)
    assert out.loc["Extra trading costs", "points"] == pytest.approx(-extra_costs.mean() * year)
    assert out.loc["Total", "points"] == pytest.approx((gap - extra_costs).mean() * year)
    assert out["points"].iloc[:-1].sum() == pytest.approx(out.loc["Total", "points"])


def test_a_bet_is_real_if_the_range_of_its_weight_leaves_out_zero_whatever_it_earned():
    gap, extra_costs, styles = made_up_bet()
    styles["Whole market"] -= styles["Whole market"].mean()                  # a real bet that earned nothing
    out = X.hidden_bet(gap - 0.0004, extra_costs, styles)
    assert out.loc["Whole market", "points_low"] < 0 < out.loc["Whole market", "points_high"]
    assert out.loc["Cheap companies", "weight_low"] < 0 < out.loc["Cheap companies", "weight_high"]
    assert out.loc["Unexplained", "points_low"] < 0 < out.loc["Unexplained", "points_high"]
    assert out["real"].drop("Total").to_dict() == {
        "Whole market": True, "Small companies": False, "Cheap companies": False, "Profitable companies": False,
        "Companies that invest little": False, "Recent winners": True, "Unexplained": False,
        "Extra trading costs": True}
    below = X.hidden_bet(gap - 0.0010, extra_costs, styles)                  # fully below zero is real too
    assert below.loc["Unexplained", "points_high"] < 0 and below.loc["Unexplained", "real"]


def test_the_ranges_repeat_the_whole_regression_on_the_resampled_days(monkeypatch):
    monkeypatch.setattr(I, "RESAMPLES", 40)
    gap, extra_costs, styles = made_up_bet(DAYS[:100])
    rows = []
    for days in I.resampled_days(I.block_starts(100, resamples=40), 100):
        x, y = styles.to_numpy()[days], gap.to_numpy()[days]
        constant, *weights = np.linalg.lstsq(np.column_stack([np.ones(100), x]), y, rcond=None)[0]
        costs = extra_costs.to_numpy()[days].mean()
        parts = [*(weights * x.mean(axis=0)), constant, -costs, y.mean() - costs]
        rows.append([*weights, *np.multiply(parts, 25_200)])
    low, high = np.percentile(rows, [5, 95], axis=0)
    out = X.hidden_bet(gap, extra_costs, styles, chunk=7)
    for end, slow in (("low", low), ("high", high)):
        assert [*out[f"weight_{end}"].dropna(), *out[f"points_{end}"]] == pytest.approx(slow)


def test_only_the_days_that_both_have_are_used():
    gap, extra_costs, styles = made_up_bet()
    shorter = X.hidden_bet(gap.iloc[10:], extra_costs.iloc[10:], styles.iloc[:-20])
    both = X.hidden_bet(gap.iloc[10:-20], extra_costs.iloc[10:-20], styles.iloc[10:-20])
    pd.testing.assert_frame_equal(shorter, both)


# The random pickers

def test_each_picker_draws_different_members_at_random_every_month():
    members = [0.01, 0.02, 0.04, 0.08, 0.16]                                 # the sum of three tells which three
    month = [*members[:2], np.nan, *members[2:]]                             # the third stock is not a member
    first = 1 + X.random_pickers(pd.DataFrame([month]), top_n=3)
    drawn = (first ** (1 / 12) - 1) * 3
    sums = np.array([sum(three) for three in itertools.combinations(members, 3)])
    which = np.abs(drawn.to_numpy()[:, None] - sums).argmin(axis=1)
    assert np.allclose(drawn, sums[which])
    assert len(drawn) == 1000 and np.bincount(which).min() > 70              # ten sets, about 100 times each

    both = 1 + X.random_pickers(pd.DataFrame([month, month]), top_n=3)
    second = both ** (2 / 12) / first ** (1 / 12)
    assert (np.abs(second - first ** (1 / 12)) > 1e-9).mean() > 0.8          # a new draw in the second month


def test_a_picker_who_holds_everything_earns_the_average_compounded_to_a_year():
    monthly = pd.DataFrame([[0.10, 0.20, 0.00], [-0.05, -0.10, 0.45]])
    assert X.random_pickers(monthly, top_n=3).tolist() == pytest.approx([(1.10 * 1.10) ** 6 - 1] * 1000)


def test_a_strategy_is_measured_by_its_own_stocks_and_counts_the_pickers_below_it():
    months = pd.DatetimeIndex(["2023-11-30", "2023-12-29"])
    monthly = pd.DataFrame({"A": [0.10, -0.05], "B": [0.20, 0.05], "C": [0.30, np.nan]}, index=months)
    picks = {"Model": pd.Series([["A", "B"], ["B"]], index=months),
             "Gone": pd.Series([["A", "C"], ["A", "C"]], index=months)}
    own = (1.15 * 1.05) ** 6 - 1
    pickers = pd.Series([own - 0.02, own - 0.01, own + 0.01, own + 0.02, own + 0.03])
    out = X.against_luck(monthly, picks, pickers)
    assert out.loc["Model", "yearly_return"] == pytest.approx(own)
    assert out.loc["Model", "pickers_beaten"] == 2
    assert np.isnan(out.loc["Gone", "yearly_return"])                        # a stock that was not a member shows


# What ridge learned

def test_ridge_avoided_last_months_winners_every_december_as_its_picture_says():
    weights = X.ridge_weights()                                              # the published snapshots
    assert [day[:7] for day in weights.index] == [f"{year}-12" for year in range(2012, 2026)]
    assert list(weights.columns) == F.INPUTS
    assert (weights["ret_1m"] < 0).all()


# The run

@pytest.fixture
def saved_runs(final_setup, monkeypatch):
    """What explain.py reads: the replay's tables, two snapshots with ridge's weights and the styles, for
    2023 to May 2024. LightGBM held the first five stocks, ridge the last five. C10 left the index in June
    2023, and its price has gone up 10% every day since."""
    monkeypatch.setattr(RP, "PERIODS", [("2022-12-30", "2023-12-29", False), ("2023-12-29", "2024-05-31", True)])
    monkeypatch.setattr(RP, "FINGERPRINT", "made-up")
    symbols = pd.read_csv(final_setup / "symbols.csv", dtype=str, keep_default_na=False)
    symbols.loc[symbols["company_id"] == "C10", "end_date"] = "2023-06-15"
    symbols.to_csv(final_setup / "symbols.csv", index=False)
    left = D.read_price_file("C10")
    left["adj_close"] *= 1.1 ** (left.index > "2023-07-05").cumsum()
    D.write_price_file("C10", left, "yahoo")
    results = final_setup / "results"
    for folder in ("replay", "exp_004_ridge", "final_check"):
        (results / folder).mkdir(parents=True)
    days = pd.bdate_range("2023-01-03", "2024-05-31")
    rng = np.random.default_rng(4)
    before = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), 3)), index=days,
                          columns=["Ridge", "LightGBM", "Equal weight"])
    paid = pd.DataFrame({"Ridge": 0.0003, "LightGBM": 0.0004, "Equal weight": 0.0001}, index=days)
    before.to_csv(results / "replay" / "before_costs.csv", index_label="date")
    (before - paid).to_csv(results / "replay" / "after_costs.csv", index_label="date")
    decisions = pd.bdate_range("2022-12-30", "2024-04-30", freq="BME")
    held = {"Ridge": " ".join(f"C{k}" for k in range(20, 25)), "LightGBM": " ".join(f"C0{k}" for k in range(5))}
    pd.DataFrame([{"decision": d.date(), "model": model, "stocks": stocks} for model, stocks in held.items()
                  for d in decisions]).to_csv(results / "replay" / "picks.csv", index=False)
    weights = dict.fromkeys(F.INPUTS, 0.01)
    for folder, saved in {"exp_004_ridge": {"ridge_weights": {"2022-12-30": weights}},
                          "final_check": {"models": {"Ridge": {"learnt": {"2023-12-29": weights}}}}}.items():
        (results / folder / "config_snapshot.json").write_text(json.dumps(saved), encoding="utf-8")
    factors = pd.DataFrame(rng.normal(0.0003, 0.008, (len(days) - 23, 7)), index=days[:-23],      # to 30 April
                           columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"])
    files = dict(zip(X.FACTOR_FILES, (french_file(factors.drop(columns="Mom")), french_file(factors[["Mom"]]))))
    monkeypatch.setattr(D, "french_text", lambda url: files[url.removeprefix(D.FRENCH_FOLDER)])
    return results


def test_the_run_measures_every_month_up_to_the_end_and_is_not_an_experiment(saved_runs, capsys):
    X.main()
    folder = saved_runs / "explain"
    assert {p.name for p in folder.iterdir()} == {"hidden_bet.csv", "random_pickers.csv", "against_luck.csv",
                                                   "ridge_weights.csv", "config_snapshot.json", "output.txt"}
    assert not (saved_runs / "runs.csv").exists()
    about = json.loads((folder / "config_snapshot.json").read_text(encoding="utf-8"))
    assert (about["bet_first_day"], about["bet_last_day"]) == ("2023-01-03", "2024-04-30")
    assert (about["first_decision"], about["last_decision"]) == ("2022-12-30", "2024-03-29")      # April is not over
    assert (about["months"], about["last_month"], about["git_commit"]) == (16, "2024-04", "abc1234")

    # Each strategy again from the price files: buy at the close after a decision, sell after the next one
    prices = pd.DataFrame({f"C{k:02d}": D.read_price_file(f"C{k:02d}")["adj_close"] for k in range(25)})
    rows = [prices.index.get_loc(d) for d in pd.bdate_range("2022-12-30", "2024-04-30", freq="BME")]
    signal = prices.shift(21) / prices.shift(147) - 1
    signal.loc["2023-06-15":, "C10"] = np.nan                                # no longer a member
    held = {"Ridge": lambda i: prices.columns[20:], "LightGBM": lambda i: prices.columns[:5],
            "Momentum": lambda i: signal.iloc[i].nlargest(5).index}
    luck = pd.read_csv(folder / "against_luck.csv", index_col="strategy")
    assert list(luck.index) == list(held)
    pickers = pd.read_csv(folder / "random_pickers.csv", index_col="picker")["yearly_return"]
    assert len(pickers) == 1000 and list(pickers.index[[0, -1]]) == [1, 1000]
    assert pickers.max() < 1                                                 # nobody drew C10 after it left
    for name, stocks in held.items():
        growth = np.prod([(prices[stocks(i)].iloc[j + 1] / prices[stocks(i)].iloc[i + 1]).mean()
                          for i, j in zip(rows, rows[1:])])
        assert luck.loc[name, "yearly_return"] == pytest.approx(growth ** (12 / 16) - 1, rel=1e-6)
        assert luck.loc[name, "pickers_beaten"] == (pickers < luck.loc[name, "yearly_return"]).sum()

    bets = pd.read_csv(folder / "hidden_bet.csv", index_col=["model", "part"])
    assert list(bets.index.unique("model")) == ["Ridge", "LightGBM"] and len(bets) == 18
    extra = bets["points"].xs("Extra trading costs", level="part")
    assert extra.tolist() == pytest.approx([-0.0002 * 25_200, -0.0003 * 25_200])      # beyond equal weight's
    after = pd.read_csv(saved_runs / "replay" / "after_costs.csv", index_col="date").loc[:"2024-04-30"].mean()
    total = bets["points"].xs("Total", level="part")
    assert total.tolist() == pytest.approx([(after[m] - after["Equal weight"]) * 25_200 for m in total.index])
    weights = pd.read_csv(folder / "ridge_weights.csv", index_col="retrained")
    assert list(weights.index) == ["2022-12-30", "2023-12-29"]
    text = capsys.readouterr().out
    assert "2. Against luck: 1,000 pickers draw 5 of each month's members" in text
    assert text.strip() == (folder / "output.txt").read_text(encoding="utf-8").strip()


def test_the_run_refuses_uncommitted_changes(saved_runs, monkeypatch):
    monkeypatch.setattr(E, "_git", lambda *args: " M model.py")
    with pytest.raises(SystemExit, match="commit your changes first"):
        X.main()
    assert not (saved_runs / "explain").exists()
