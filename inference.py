"""How sure is a difference? 90% ranges by circular block bootstrap.

Daily returns are resampled in blocks of BLOCK_DAYS consecutive trading days (wrapping
around the end), RESAMPLES times, with numpy.random.default_rng(SEED). Both strategies
use the same resampled days, so the range is for their difference, not for each one.
A range fully above zero means the first strategy did better in at least 95% of the
resamples; a range that includes zero is no evidence either way.

mean_range() does the same for the average of a monthly number, with blocks of months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BLOCK_DAYS = 21
RESAMPLES = 10_000
SEED = 0
LOW, HIGH = 5, 95                     # percentiles: a 90% range
COLUMNS = ["strategy", "versus", "sharpe_diff", "sharpe_low", "sharpe_high",
           "cagr_diff", "cagr_low", "cagr_high", "block_days", "resamples", "seed"]


def block_starts(n: int, block: int = BLOCK_DAYS, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    """The first day of each block in each resample: shape (resamples, number of blocks)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(resamples, -(-n // block)))


def resampled_days(starts: np.ndarray, n: int, block: int = BLOCK_DAYS) -> np.ndarray:
    """Day positions for each resample: blocks of consecutive days, wrapping around, cut to n."""
    days = (starts[:, :, None] + np.arange(block)) % n
    return days.reshape(len(starts), -1)[:, :n]


def mean_range(monthly: pd.Series, block: int, resamples: int = RESAMPLES,
               seed: int = SEED) -> tuple[float, float, float]:
    """The average of a monthly number and the two ends of its 90% range (block: in months)."""
    x = monthly.to_numpy()
    averages = x[resampled_days(block_starts(len(x), block, resamples, seed), len(x), block)].mean(axis=1)
    return float(x.mean()), float(np.percentile(averages, LOW)), float(np.percentile(averages, HIGH))


def over_cash(daily: pd.Series, cash: pd.Series | None) -> pd.Series:
    """Daily returns minus what cash paid on the same days; without cash, the plain returns."""
    if cash is None:
        return daily
    rate = cash.reindex(daily.index)
    if rate.isna().any():
        raise ValueError(f"no cash rate for {int(rate.isna().sum())} of the {len(rate)} days")
    return daily - rate


def sharpe(r: np.ndarray) -> np.ndarray:
    """Yearly Sharpe ratio along the last axis, as in baseline.perf_stats. Give it the returns
    over cash to count only what was earned on top of cash."""
    sd = r.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 1e-12, r.mean(axis=-1) / sd * np.sqrt(252), np.nan)


def cagr(r: np.ndarray) -> np.ndarray:
    """Yearly growth rate along the last axis, as in baseline.perf_stats."""
    return np.prod(1 + r, axis=-1) ** (252 / r.shape[-1]) - 1


def compare(a: pd.Series, b: pd.Series, block: int = BLOCK_DAYS, resamples: int = RESAMPLES,
            seed: int = SEED, chunk: int = 500, cash: pd.Series | None = None) -> dict:
    """Differences in Sharpe and yearly return (a minus b), with their 90% ranges.

    With cash (what cash paid each day), the Sharpe ratios use the returns minus cash; the
    yearly returns are always the plain ones.
    """
    both = pd.concat([a, b], axis=1).dropna()
    x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    x_over, y_over = (over_cash(both.iloc[:, k], cash).to_numpy() for k in (0, 1))
    n = len(x)
    starts = block_starts(n, block, resamples, seed)
    sharpe_d, cagr_d = np.empty(resamples), np.empty(resamples)
    for lo in range(0, resamples, chunk):
        days = resampled_days(starts[lo:lo + chunk], n, block)
        sharpe_d[lo:lo + chunk] = sharpe(x_over[days]) - sharpe(y_over[days])
        cagr_d[lo:lo + chunk] = cagr(x[days]) - cagr(y[days])
    return {
        "sharpe_diff": float(sharpe(x_over) - sharpe(y_over)),
        "sharpe_low": float(np.nanpercentile(sharpe_d, LOW)),
        "sharpe_high": float(np.nanpercentile(sharpe_d, HIGH)),
        "cagr_diff": float(cagr(x) - cagr(y)),
        "cagr_low": float(np.percentile(cagr_d, LOW)),
        "cagr_high": float(np.percentile(cagr_d, HIGH)),
        "block_days": block, "resamples": resamples, "seed": seed,
    }


def comparison_table(daily: pd.DataFrame, strategy: str, versus: list[str], **kwargs) -> pd.DataFrame:
    """One row per comparison of strategy against each of versus, in comparison.csv's columns."""
    rows = [{"strategy": strategy, "versus": v, **compare(daily[strategy], daily[v], **kwargs)} for v in versus]
    return pd.DataFrame(rows, columns=COLUMNS)
