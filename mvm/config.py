"""Central settings"""
from pathlib import Path

ROOT = Path(__file__).parent.parent           # the top folder of the repo
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

START = "2010-01-01"

# Final test period. The price loaders in data.py drop every date from here on unless called with
# final=True, which only the one-off final runs (final_check.py, danger.py --final,
# industries.py --final and with_financials.py --final), the two scripts that look back at the
# first one (replay.py and explain.py) and report_days.py, an exploratory test run once on years
# already used, may do. The industry groups have a lock of their own, on the years after January
# 2000. Only industries.py --final opens it, and paper_numbers.py, which works out the simple rules
# on those years for the paper, with no model.
HOLDOUT_START = "2024-01-01"

# Test years for the strategies (step 4 on): the first decision is the close of this day and
# every strategy starts in cash, so returns run from 3 January 2013 to the last day before
# HOLDOUT_START.
FIRST_DECISION = "2012-12-31"

#Research benchmark, since spy is not available in EU we will watch it but map to VUAA

BENCHMARK = "SPY"
TRADING_MAP = { "SPY" : "VUAA.DE" }

# The 40 hand-picked stocks used before step 3 (get_prices, explore.py). They are companies
# that are big today, so they carry survivorship bias. The backtest now uses the S&P 500
# members of each day instead (universe.py, data.load_panel).
UNIVERSE = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "XOM", "PG",
    "V", "UNH", "HD", "KO", "PEP", "WMT", "CSCO", "INTC", "ORCL", "IBM",
    "MRK", "PFE", "T", "VZ", "BAC", "WFC", "CVX", "MCD", "NKE", "DIS",
    "ADBE", "CRM", "TXN", "QCOM", "COST", "ABT", "TMO", "HON", "CAT", "BA",
]

# Momentum baseline
LOOKBACK = 126 #trading days, 6 months
SKIP = 21 #trading days, skip most recent month
TOP_N = 50 #top N stocks to hold, about a tenth of the S&P 500 (10 of 500 would be the top 2%)
TREND_WINDOW = 200 #market trend filter, hold cash if benchmark < its 200 avg

# Execution model.
# Signal is computed at the close of day t. DELAY=2 means we trade at the close of
# t+1 and first earn the return of day t+2. Conservative on purpose.
DELAY = 2

# Cost per side (each buy or each sell), in basis points. 20 bps = 0.20%.
# Placeholder: spread + FX conversion. Replace with real numbers from your broker.
# If direct mapping is taken in place this value might be altered to 0 since ur trading in euros.
COST_BPS_PER_SIDE = 20