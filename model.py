"""The models that rank stocks for the walk-forward test: ridge now, LightGBM later.

Each model is a pair of functions, the shape walkforward.walk_forward() takes:
  fit(X, y)          X: one row per stock and month, one column per input (ranks, -0.5 to 0.5)
                     y: that stock's next-month return, ranked the same way
  predict(model, X)  one score per stock for one decision; the highest are bought

Ridge is a linear model: a stock's score is a weighted sum of its inputs. It shows whether
LightGBM's extra complexity is worth anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RIDGE_PENALTY = 1.0     # fixed in the plan; never tuned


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
