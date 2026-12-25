"""The models that rank stocks for the walk-forward test: ridge and LightGBM.

Each model is a pair of functions, the shape walkforward.walk_forward() takes:
  fit(X, y)          X: one row per stock and month, one column per input (ranks, -0.5 to 0.5),
                        indexed by (decision, stock)
                     y: that stock's next-month return, ranked the same way
  predict(model, X)  one score per stock for one decision; the highest are bought

Ridge is a linear model: a stock's score is a weighted sum of its inputs. It shows whether
LightGBM's extra complexity is worth anything. LightGBM adds up many small decision trees,
so it can learn effects that depend on more than one input at a time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mvm.engine import walkforward as WF

RIDGE_PENALTY = 1.0     # fixed in the plan; never tuned

# LightGBM, all fixed in the plan: six combinations of leaves and minimum rows per leaf,
# chosen on the last 24 months of each training set, then five seeds averaged
LEAVES = (7, 15, 31)
MIN_ROWS = (200, 1000)
SEEDS = (0, 1, 2, 3, 4)
ROUNDS = 300
VALIDATION_MONTHS = 24


def ridge_weights(X: np.ndarray, y: np.ndarray, penalty: float = RIDGE_PENALTY) -> np.ndarray:
    """The weights w that make sum((y - X @ w)**2) + penalty * sum(w**2) smallest.

    The first part is the usual least-squares error; the second charges for large weights.
    Where that total is smallest its slope is zero, which gives (X'X + penalty * I) w = X'y.
    np.linalg.solve finds w from that equation without inverting a matrix. There is no
    intercept: inputs and labels are ranks centred on 0 each month, so it would be about 0.
    With penalty 0 this is plain least squares.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X + penalty * np.eye(X.shape[1]), X.T @ y)


def fit_ridge(X: pd.DataFrame, y: pd.Series, penalty: float = RIDGE_PENALTY) -> pd.Series:
    """Ridge weights, one per input, learnt from the rows where every input and the label exist."""
    ok = X.notna().all(axis=1) & y.notna()
    return pd.Series(ridge_weights(X[ok].to_numpy(), y[ok].to_numpy(), penalty), index=X.columns)


def predict_ridge(model: pd.Series, X: pd.DataFrame) -> pd.Series:
    """Each stock's score: the weighted sum of its inputs, matched by input name."""
    return X[model.index] @ model


def lgb_params(leaves: int, min_rows: int, seed: int, **extra) -> dict:
    """The plan's LightGBM settings; only leaves, min_rows and seed change.

    learning_rate: each tree adds only 3% of its correction, so no single tree dominates
    num_leaves: the most end points a tree may have (more leaves, more detailed rules)
    min_data_in_leaf: each end point must hold at least this many rows (fewer, finer rules)
    bagging / feature_fraction: each tree sees a random 80% of rows and 80% of inputs
    lambda_l2: a ridge-like charge on large leaf values
    deterministic, force_row_wise: the same data always gives the same model
    """
    return dict(objective="regression", learning_rate=0.03,
                num_leaves=leaves, min_data_in_leaf=min_rows,
                bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                lambda_l2=1.0, deterministic=True, force_row_wise=True,
                seed=seed, verbose=-1, **extra)


def train_lgb(X: pd.DataFrame, y: pd.Series, leaves: int, min_rows: int, seed: int,
              rounds: int = ROUNDS, **extra):
    """One LightGBM model: rounds trees, each fitted to what the trees before it got wrong."""
    import lightgbm as lgb
    data = lgb.Dataset(X.to_numpy(), y.to_numpy(), feature_name=list(X.columns))
    return lgb.train(lgb_params(leaves, min_rows, seed, **extra), data, num_boost_round=rounds)


@dataclass
class LGBModel:
    boosters: list          # one per seed, all trained on every month with the chosen settings
    columns: list[str]
    choice: tuple[int, int]  # (leaves, min_rows)
    validation: pd.Series    # average monthly rank correlation of each combination


def fit_lgb(X: pd.DataFrame, y: pd.Series, leaves=LEAVES, min_rows=MIN_ROWS, seeds=SEEDS,
            rounds: int = ROUNDS, validation_months: int = VALIDATION_MONTHS) -> LGBModel:
    """Choose a combination on the last months of the training data, then train on all of it.

    The last validation_months months are held back. Each combination is trained with the
    first seed on the earlier months, leaving out the month just before the held-back ones:
    its result is only known after the first of them is decided. The one with the highest
    average monthly rank correlation on the held-back months wins (the first listed on a tie).
    It is then trained on every month once per seed.
    """
    ok = y.notna()
    X, y = X[ok], y[ok]
    month = X.index.get_level_values(0)
    months = month.unique().sort_values()
    if len(months) < validation_months + 2:
        raise ValueError(f"{len(months)} months: too few to hold back {validation_months}")
    held = month.isin(months[-validation_months:])
    train = month.isin(months[:-(validation_months + 1)])
    scores = {}
    for lv in leaves:
        for mr in min_rows:
            booster = train_lgb(X[train], y[train], lv, mr, seeds[0], rounds)
            pred = pd.Series(booster.predict(X[held].to_numpy()), index=X.index[held])
            scores[(lv, mr)] = WF.monthly_scores(pred.unstack(), y[held].unstack()).mean()
    choice = max(scores, key=scores.get)
    boosters = [train_lgb(X, y, *choice, seed, rounds) for seed in seeds]
    return LGBModel(boosters, list(X.columns), choice, pd.Series(scores))


def predict_lgb(model: LGBModel, X: pd.DataFrame) -> pd.Series:
    """Each stock's score: the average over the seeds' models."""
    A = X[model.columns].to_numpy()
    return pd.Series(np.mean([b.predict(A) for b in model.boosters], axis=0), index=X.index)
