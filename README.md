# Cross-sectional momentum: does ML beat a simple baseline after costs?

Research question: on liquid large-cap stocks, does a machine-learning ranker add
value over a simple momentum baseline and over buy-and-hold, after realistic costs
and with leakage-free validation, and does it hold up in live paper trading?

## Findings so far

Monthly top-10 momentum on 40 large caps, 2010–2026, 20 bps per side:

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---:|---:|---:|
| Momentum (net of costs) | 20.1% | 1.03 | -30.2% |
| Momentum + 200-day trend filter (net) | 13.0% | 0.84 | -30.4% |
| Equal-weight universe* | 18.1% | 1.10 | -31.5% |
| Buy & hold SPY | 14.9% | 0.91 | -33.7% |

\*No costs applied.

These figures run to October 2026 and were made before the test period was locked. A run today stops at the end of 2023.

- Momentum does not beat simply holding all 40 stocks equally on a risk-adjusted basis.
- Most of the edge over SPY comes from the stock list: these are today's large caps, picked with hindsight.
- The trend filter was rejected: it cost about 7 points of CAGR and did not reduce drawdown.
- Next: an ML ranker has to beat equal-weight and plain momentum, net of costs, on data held out from 2024 onwards.

## Setup
Needs Python 3.11 or newer (pandas 3).

    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Tests
    pip install -r requirements-dev.txt
    pytest

The tests run on synthetic prices (no download) and cover the momentum signal,
month-end rebalancing, the execution delay that prevents look-ahead, trading
costs, drifting weights, companies that leave the index, performance metrics and
experiment tracking. GitHub Actions runs them on every push.

## Run (from this folder)

### 1. Explore data
Look at distribution, rolling volatility, and autocorrelation (generates 3 plots):
```powershell
python explore.py
```

### 2. Run the baseline backtest (interactive check)
Runs the monthly top-N momentum baseline, trend filter, and benchmarks without saving.
It picks from the S&P 500 members of each day, so it needs the member prices from
step 4 below. Weights drift between month-ends, costs are paid on the real trades, a
company bought out becomes cash at its last price in the index, and a bankruptcy
whose prices stop loses 100%:
```powershell
python baseline.py
python baseline.py --rsp-check   # our equal-weight S&P 500 against the RSP fund, 2013-2023
```

### 3. Record an experiment
Runs the backtest and automatically records the experiment into `results/exp_NNN_<name>/`:
```powershell
python baseline.py --save <name> --note "<what changed>"
```
Examples:
```powershell
# Save an experiment with notes:
python baseline.py --save shorter_lookback --note "Testing 63d lookback"

# Save an experiment without generating/saving the equity chart:
python baseline.py --save test_costs --note "Changed cost bps" --no-chart
```

It needs the member prices from step 4 below. The first run also downloads Kenneth
French's momentum portfolios into `data/raw/french/` for a cross-check.

When an experiment is saved:
1. It creates `results/exp_NNN_<name>/` containing:
   - `config_snapshot.json` (full parameters, git commit, and data fingerprint)
   - `stats.csv` (standardized performance metrics)
   - `comparison.csv` (momentum against each benchmark: differences in Sharpe and yearly
     return, with 90% ranges from 10,000 resamples of 21-day blocks)
   - `output.txt` (console report)
   - `equity.png` (equity curves and drawdowns chart)
2. Appends a tracking row to `results/runs.csv`.
3. Prints a markdown row to copy-paste into `log.md`.

### 4. Download S&P 500 member prices
Needs free API keys for Tiingo and Nasdaq Data Link in a `.env` file next to `config.py`
(`TIINGO_API_KEY=...` and `NASDAQ_DATA_LINK_API_KEY=...`). The download resumes where it
stopped and waits out Tiingo's hourly limit, so a first run takes several hours:
```powershell
python data.py        # one price file per company in data/prices/
python coverage.py    # missing member-days by year, and which companies are missing
```
Where our prices and WIKI disagree by more than 10 points on a day (often a spin-off a
source did not adjust for), a third source decides; three different answers are left for a
decision by hand. `coverage.py` also lists any two companies holding the same price
history, a sign that one was given the other's prices. Prices stay in `data/`, which git
ignores, because Tiingo's data may not be shared.

### 5. Run a model through the walk-forward test
Each December from 2012 to 2022 the model is retrained on earlier months only, then picks the
next twelve months' top 50. The report gives the monthly rank correlation, yearly returns by
fifth of the ranking, results at 10, 20 and 40 bps, results without the best stock, and 90%
ranges against equal weight and momentum over the same days:
```powershell
python walkforward.py                    # check: momentum through the test matches the backtest
python walkforward.py --model ridge      # or lightgbm; add --save <name> --note "..." to record it
```

## Files
- `config.py`       all settings (universe, parameters, costs)
- `data.py`         40-stock prices, and S&P 500 member prices by company (Yahoo, Tiingo, WIKI)
- `universe.py`     who was in the S&P 500 on each date, with one id per company across renames
- `coverage.py`     how many member-days have no price, by year
- `reference/`      membership files from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT) and `symbols.csv`
- `explore.py`      distribution, volatility, autocorrelation
- `baseline.py`     monthly top-N momentum and the backtest (drift, costs, companies that leave)
- `inference.py`    90% ranges for differences between strategies (block bootstrap)
- `features.py`     the model's ten inputs (returns, volatility, beta, volume...), ranked each day
- `model.py`        the models that rank stocks: ridge (a weighted sum of the inputs) and LightGBM (many small decision trees)
- `report.py`       the plan's report for a model: rank correlation, fifths, costs, without the best stock, 90% ranges
- `walkforward.py`  retrain each December on earlier months only; runs a model with its
                    report (`--model`), or checks that momentum through it matches the backtest
- `final_check.py`  step 7: every strategy once on January 2024 onwards (`--rehearsal` first);
                    the only script that reads prices from 2024 on, and it refuses a second run
- `experiment.py`   automatic experiment tracking and snapshot saving
- `log.md`          log of every idea tried and rejected
- `results/`        saved experiment runs and index

## Known limitations (keep this list honest and growing)
- The S&P 500 members of each day, including companies that left, but 49 of 890
  companies have no free price data (mostly companies that left in 2008-2010).
- Flat cost per side for every stock and day, no taxes.
- SPY is a research benchmark only. EU retail trades a UCITS equivalent
  (see TRADING_MAP in config.py; verify the ticker in Trading 212).

## Next
Labels (triple barrier), features, purged walk-forward validation, LightGBM ranker,
IC and quintile plots, nightly signal output.

IC and quintile plots, nightly signal output.