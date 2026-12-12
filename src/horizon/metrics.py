"""Point, scale-free and probabilistic forecast metrics."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean absolute percentage error, in percent."""
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Symmetric MAPE, in percent (0 to 200)."""
    return float(np.mean(2 * np.abs(y - yhat) / (np.abs(y) + np.abs(yhat))) * 100)


def mase_scale(history: np.ndarray, season: int = 1) -> float:
    """In-sample MAE of the seasonal naive forecast, the MASE denominator."""
    diffs = np.abs(history[season:] - history[:-season])
    return float(np.mean(diffs))


def mase(y: np.ndarray, yhat: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error: below 1 beats the in-sample naive forecast."""
    return mae(y, yhat) / scale


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Share of actuals inside the interval, in percent."""
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def directional_accuracy(last: float, y: np.ndarray, yhat: np.ndarray) -> float:
    """Percent of steps where the forecast gets the sign of the move from ``last`` right.

    Steps where the actual value or the forecast did not move are skipped, so a
    flat forecast (the naive model) has no directional score.
    """
    actual = np.sign(y - last)
    pred = np.sign(yhat - last)
    mask = (actual != 0) & (pred != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(actual[mask] == pred[mask]) * 100)
