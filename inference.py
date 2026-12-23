"""How sure is a difference between two strategies? 90% ranges by circular block bootstrap.

Daily returns are resampled in blocks of BLOCK_DAYS consecutive trading days (wrapping
around the end), RESAMPLES times, with numpy.random.default_rng(SEED). Both strategies
use the same resampled days, so the range is for their difference, not for each one.
A range fully above zero means the first strategy did better in at least 95% of the
resamples; a range that includes zero is no evidence either way.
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


def sharpe(r: np.ndarray) -> np.ndarray:
    """Yearly Sharpe ratio along the last axis, as in baseline.perf_stats (no risk-free rate)."""
    sd = r.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 1e-12, r.mean(axis=-1) / sd * np.sqrt(252), np.nan)


def cagr(r: np.ndarray) -> np.ndarray:
    """Yearly growth rate along the last axis, as in baseline.perf_stats."""
    return np.prod(1 + r, axis=-1) ** (252 / r.shape[-1]) - 1


def compare(a: pd.Series, b: pd.Series, block: int = BLOCK_DAYS, resamples: int = RESAMPLES,
            seed: int = SEED, chunk: int = 500) -> dict:
    """Differences in Sharpe and yearly return (a minus b), with their 90% ranges."""
    both = pd.concat([a, b], axis=1).dropna()
    x, y = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    n = len(x)
    starts = block_starts(n, block, resamples, seed)
    sharpe_d, cagr_d = np.empty(resamples), np.empty(resamples)
    for lo in range(0, resamples, chunk):
        days = resampled_days(starts[lo:lo + chunk], n, block)
        xa, yb = x[days], y[days]
        sharpe_d[lo:lo + chunk] = sharpe(xa) - sharpe(yb)
        cagr_d[lo:lo + chunk] = cagr(xa) - cagr(yb)
    return {
        "sharpe_diff": float(sharpe(x) - sharpe(y)),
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
