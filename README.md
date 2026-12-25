# Cross-sectional momentum: does ML beat a simple baseline after costs?

Research question: on S&P 500 stocks, does a machine-learning ranker add value over simple
momentum and over holding every stock equally, after realistic costs and with leakage-free
validation?

## Answer: no evidence that it does

Neither model beat equal weight or momentum after costs. Both did worse than simply holding
every member equally, in the 2013-2023 walk-forward test and again in a final check on
2024-2026 that was run once. The rule was fixed before any result: a model counts as better
only if its Sharpe ratio after costs beats both equal weight and momentum, with both 90%
ranges fully above zero. The Sharpe ratio is the yearly return on top of cash, divided by how much
that return swings.

**Walk-forward test, January 2013 to December 2023** (models retrained each December on
earlier months only; top 50 stocks, monthly, 20 bps per side):

| Strategy, after costs | CAGR | Sharpe | Max drawdown | Sharpe minus equal weight [90% range] | Sharpe minus momentum [90% range] |
|---|---:|---:|---:|---|---|
| Ridge | 8.1% | 0.41 | -46.8% | -0.26 [-0.44, -0.10] | -0.16 [-0.48, +0.17] |
| LightGBM | 5.7% | 0.32 | -43.5% | -0.35 [-0.54, -0.20] | -0.26 [-0.59, +0.09] |
| Momentum (6 months, skipping the last) | 11.1% | 0.57 | -34.1% | -0.10 [-0.39, +0.16] | |
| Equal weight | 12.2% | 0.67 | -39.7% | | |
| Buy & hold SPY | 13.4% | 0.76 | -33.7% | | |
| Buy & hold RSP (equal-weight S&P 500 fund) | 12.0% | 0.66 | -39.0% | | |

**Final check, 3 January 2024 to 30 November 2026**, run once with nothing changed
(models retrained in December 2023, 2024 and 2025):

| Strategy, after costs | CAGR | Sharpe | Max drawdown | Sharpe minus equal weight [90% range] | Sharpe minus momentum [90% range] |
|---|---:|---:|---:|---|---|
| Ridge | 8.0% | 0.26 | -20.5% | -0.37 [-0.87, +0.06] | -0.26 [-1.11, +0.55] |
| LightGBM | 8.2% | 0.28 | -22.0% | -0.35 [-0.79, +0.04] | -0.23 [-1.08, +0.59] |
| Momentum | 15.6% | 0.51 | -24.6% | -0.12 [-0.87, +0.61] | |
| Equal weight | 13.3% | 0.63 | -17.7% | | |
| Buy & hold SPY | 17.6% | 0.80 | -18.8% | | |
| Buy & hold RSP | 13.4% | 0.64 | -17.8% | | |

- **The models could not rank stocks.** Out of sample, the average monthly rank correlation
  between a model's scores and next month's returns was +0.001 for ridge (t-statistic 0.05)
  and +0.010 for LightGBM (t-statistic 0.97). On its own training months ridge scored +0.045:
  most of what looked like skill was fitted noise.
- **Their favourite stocks did not do best.** Split into fifths by score, the fifth ridge liked
  least returned the most (+15.5% a year before costs) and LightGBM's top fifth returned the
  least (+10.6%).
- **Costs made it worse.** The models changed about 60 to 75% of the portfolio each month,
  which cost 3 to 4 points a year at 20 bps. Before costs they still trailed equal weight.
- **Relationships changed between eras.** Ridge learnt from 2008-2012 to avoid recent winners
  and volatile stocks, and kept that tilt for years; the stocks it liked least did best.
- **Momentum showed no edge either.** Against equal weight its range includes zero in both periods.
- **The final check points the same way, but is not proof.** Both models trailed equal weight
  again, but over less than three years the ranges are wide and just include zero, so bad luck
  cannot be ruled out. The 2013-2023 ranges are fully below zero.
- **How small a gain could these tests see?** About 0.24 of Sharpe over 2013-2023 and 0.46 over
  2024-2026. A smaller real improvement would show up as "no evidence".

![Walk-forward: ridge against equal weight, momentum and SPY](results/exp_004_ridge/equity.png)

## How a hand-picked list flatters a strategy

The first version of this project tested top-10 momentum on 40 of today's large caps, picked
with hindsight, over 2010-2026: 20.1% a year, against 14.9% for SPY. On the companies that were
really in the S&P 500 each day, including the ones that later left, the same idea made 11.1% a
year over 2013-2023, against 13.4% for SPY. The periods differ a little, but most of the gap is
the list: stocks that are large today are the ones that went up.

## The data

The S&P 500 members of each day come from [fja05680/sp500](https://github.com/fja05680/sp500)
(MIT), pinned to one commit. Prices are merged from three free sources: Yahoo Finance, Tiingo
and Nasdaq's WIKI prices (which end in March 2018). 841 of the 890 companies that were members
from 2008 to 2026 have prices; most of the 49 without are companies that left in 2008-2010.
The share of member-days with no price stays within limits set in advance:

![Missing member-days by year](docs/coverage_by_year.png)

Checks on the data:
- **Our equal-weight portfolio tracks the RSP fund:** monthly correlation 0.9994 over
  2013-2023, 0.40 points a year apart before costs.
- **Our momentum tracks Kenneth French's large-company momentum portfolio:** monthly
  correlation 0.85, as expected for a portfolio built in a different way.
- **WIKI against Yahoo:** 99.65% of daily returns agree within 0.1 points.
- **Disputed days:** where two sources disagree by more than 10 points on a day (usually a
  spin-off one of them did not adjust for), a third source decides. 17 days were changed, 6 by
  that majority and 11 by hand, and 8 large moves after 2018 were checked by hand and kept.
  Every hand decision is listed with its reason in `data.py`.

## The method

- **Inputs:** ten measures from price and volume, ranked among each day's members: returns
  over 12, 6 and 3 months (skipping the last month), last month's return, volatility, beta
  against SPY, the largest one-day gain, distance from the yearly high, trading value, and
  recent against usual volume.
- **Labels:** each stock's return over the next month, ranked the same way.
- **Walk-forward:** each December the model is retrained on every month whose result was
  already known. A month's result counts only from the close after the next decision, so no
  model ever sees a result it would not have had. Tests check that later prices change no
  earlier prediction, that shuffled results score near zero, and that a planted answer is found.
- **Models:** ridge (a penalty of 1.0) and LightGBM (six combinations of leaves and leaf
  sizes, chosen each year on the last 24 months of training data only, five seeds averaged).
  Every setting was fixed before any test-year result.
- **Backtest:** the top 50 equally weighted, decided at a month-end close and traded at the
  next day's close. Weights drift between month-ends and costs are paid on the real trades. A company
  bought out becomes cash at its last price in the index, and a bankruptcy whose prices stop
  loses 100%.
- **Ranges:** 10,000 resamples of 21-day blocks of daily returns, the same days for both
  strategies, 5th to 95th percentile.
- **Cash:** the Sharpe ratio uses daily returns minus the Treasury bill rate in Kenneth French's
  daily factors. The saved tables of experiments 1 to 5 and the final check do not subtract it.
  The tables above do: they are the same runs, rebuilt exactly, from `results/replay/`.
- **Experiments tried:** ten runs in total, all in `results/runs.csv` and `log.md`. They cover
  five strategy versions on stocks (momentum on the 40 stocks, the same with a trend filter,
  momentum on the index members, ridge and LightGBM), the final check, two runs of the danger
  rankings (2013-2023, then once on 2024-2026), which are not a strategy, and two runs of ridge and
  LightGBM on industry groups (1950-1999, then once on 2000-2026).

## Reproduce it

Needs Python 3.11 or newer and free API keys from [Tiingo](https://www.tiingo.com) and
[Nasdaq Data Link](https://data.nasdaq.com). Run from this folder:

    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Put the keys in a `.env` file next to `config.py`:

    TIINGO_API_KEY=...
    NASDAQ_DATA_LINK_API_KEY=...

Then, in order:

```powershell
python data.py            # member prices into data/prices/; resumes, waits out Tiingo's limits (hours)
python coverage.py        # missing member-days by year, the chart and the checks above
python baseline.py --rsp-check                      # equal weight against the RSP fund
python baseline.py --save sp500_members             # experiment 3: momentum, equal weight, SPY, RSP
python walkforward.py --model ridge --save ridge    # experiment 4
python walkforward.py --model lightgbm --save lightgbm   # experiment 5
python final_check.py --rehearsal                   # the final check's code on 2022-2023
python final_check.py                               # once; refuses if results/final_check/ exists
python replay.py                                    # keeps the daily results of those four runs
python danger.py                                    # experiment 7: which stocks will swing the most next month
python danger.py --rehearsal                        # the danger final run's code on 2022-2023
python danger.py --final                            # once; refuses if results/danger_final/ exists
python explain.py                                   # why the models fell behind: hidden bets, luck, ridge's habits
python industries.py                                # experiment 9: the same models on industry groups, 1950-1999
python industries.py --rehearsal                    # the industry final run's code on 1998-1999
python industries.py --final                        # once; refuses if results/industries_final/ exists
python charts.py                                    # draws the pictures in docs/ from the saved results
```

Each saved run writes `results/exp_NNN_<name>/`: the printed report, the statistics, the
ranges, an equity chart (for strategies on stocks) and a snapshot of every setting, with the git commit
and a fingerprint of the data files. Free sources revise their prices from time to time, so a new
download may differ slightly from ours; compare its fingerprint with the one in each snapshot. The
price files themselves are not in this repo, because Tiingo's free data may not be shared. `replay.py`
and `explain.py` run only on our price files. The first rebuilds those four runs, checks that every line
of their saved tables comes out the same, and then keeps their daily results in `results/replay/`. The
second starts from those daily results, so it needs no training. `industries.py` needs no keys and no
price files: it downloads free files from Kenneth French's website and never refreshes them. They
grow every month, so its fingerprint will differ from ours too.

`python walkforward.py` with no options checks that momentum run through the walk-forward
code gives exactly the backtest's returns. `python explore.py` plots the 40-stock data.

## Tests

    pip install -r requirements-dev.txt
    pytest

The tests run on made-up prices, with no download. They cover the signals, the execution
delay, costs, drifting weights, companies that leave, the ranges, the inputs, the walk-forward
gap and leak tests, both models, the report, the one-run rule of the final runs, the replay, the
danger rankings, the hidden bets, the random pickers, the industry groups with their lock, and the
pictures.
GitHub Actions runs them on every push.

## Files
- `config.py`       all settings (universe, parameters, costs, the holdout start)
- `data.py`         member prices by company (Yahoo, Tiingo, WIKI), the hand decisions, the 40-stock prices
- `universe.py`     who was in the S&P 500 on each date, with one id per company across renames
- `coverage.py`     how many member-days have no price, by year, and the data checks
- `reference/`      membership files from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT) and `symbols.csv`
- `explore.py`      distribution, volatility, autocorrelation (40 stocks)
- `baseline.py`     monthly top-N momentum and the backtest (drift, costs, companies that leave)
- `inference.py`    90% ranges for differences between strategies and for monthly averages (block bootstrap)
- `features.py`     the model's ten inputs, ranked each day
- `model.py`        the models that rank stocks: ridge (a weighted sum of the inputs) and LightGBM (many small decision trees)
- `report.py`       a model's report: rank correlation, fifths, costs, without the best stock, 90% ranges, verdict
- `walkforward.py`  retrain each December on earlier months only; runs a model with its
                    report (`--model`), or checks that momentum through it matches the backtest
- `final_check.py`  every strategy once on January 2024 onwards (`--rehearsal` first); it
                    refuses a second run. Only it, its replay, `explain.py`, `danger.py --final` and
                    `industries.py --final` read data from 2024 on
- `replay.py`       rebuilds experiments 3 to 5 and the final check exactly, to keep their daily
                    results, picks and scores, and the same tables with cash subtracted
- `danger.py`       which stocks will swing the most next month: ridge and LightGBM against two simple
                    guesses, through the same walk-forward test, and once on January 2024 to November
                    2026 (`--final`)
- `explain.py`      why the two return models fell behind, from their saved results: their bets on known
                    styles, 1,000 random pickers to compare with, and what ridge learned each year
- `industries.py`   the same two models on 49 industry groups instead of stocks, 1950 to 1999, and once on
                    January 2000 to October 2026 (`--final`), years that no other run can open
- `charts.py`       draws the pictures from the saved results, all in one style (no prices needed)
- `experiment.py`   experiment tracking and snapshot saving
- `log.md`          every idea tried, its result and whether it was kept
- `results/`        saved runs, `runs.csv`, the final check, the final runs for danger and industries, the
                    replay's daily results and the three answers of `explain.py`
- `docs/`           the coverage chart and the pictures from `charts.py`: what $10,000 became with each
                    strategy, how much the stocks in each danger group swung, the three-month pattern,
                    the models' hidden bets, the 1,000 random pickers, what ridge learned, what the
                    industries it liked least and most earned from 1950 to 1999, how well it ranked
                    industries in each decade, and what momentum has paid since 1927

## Known limitations
- 49 of 890 member companies have no free price data, mostly ones that left in 2008-2010
  (8.0% of member-days missing in 2008, under 1% from 2013).
- Prices are merged from free sources by fixed rules; 17 days were changed and 8 more checked by hand.
- One flat cost per side for every stock and day (20 bps; 10 and 40 also reported), trades at
  the close, no market impact, no taxes.
- Only price and volume inputs: no company fundamentals, no industry or size adjustment.
- One portfolio design: monthly, top 50, equal weight.
- Eleven test years can only detect a fairly large improvement (about 0.24 of Sharpe).
- The first two experiments saw 2024-2026 for momentum and equal weight on the 40 stocks, so
  the final check is unseen for the models but not for those two ideas.
- The final run for danger is on years that were used once before, for the return models.
- On industry groups, 1950-1999, both models beat equal weight and momentum after 20 bps per side
  (experiment 9). That shows the method works, not that anyone could have got rich: trading cost far
  more back then, and nobody could easily buy a whole industry. Quick checks had already looked at
  those years. In the real test, run once on January 2000 to October 2026, neither model beat equal
  weight or momentum (experiment 10).
- SPY is a research benchmark only. EU retail trades a UCITS equivalent
  (see TRADING_MAP in config.py).

## Not done
Live paper trading and a nightly signal were in the original README and were not built. Any new
idea would be a new numbered experiment, and there are no unseen years left to test it on
until more data arrives.
