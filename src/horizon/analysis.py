"""Descriptive statistics and anomaly detection on daily returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from horizon.data import Series

TRADING_DAYS = 252


def daily_returns(series: Series) -> pd.Series:
    """Day-on-day change, missing where the day before was zero."""
    return series.values.pct_change().replace([np.inf, -np.inf], np.nan)


def describe(series: Series) -> dict:
    v = series.values
    returns = daily_returns(series).dropna()
    years = (series.end - series.start).days / 365.25
    running_max = v.cummax()
    drawdown = (v / running_max - 1).min()
    first, last = float(v.iloc[0]), float(v.iloc[-1])
    has_growth_rate = years > 0 and first > 0 and last > 0

    def window_return(days: int) -> float | None:
        if len(v) <= days or v.iloc[-days - 1] == 0:
            return None
        return round((last / float(v.iloc[-days - 1]) - 1) * 100, 2)

    return {
        "name": series.name,
        "source": series.source,
        "start": series.start.date().isoformat(),
        "end": series.end.date().isoformat(),
        "observations": len(series),
        "last_value": round(last, 4),
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "cagr_%": round(((last / first) ** (1 / years) - 1) * 100, 2) if has_growth_rate else None,
        "annualised_volatility_%": round(float(returns.std() * np.sqrt(TRADING_DAYS) * 100), 2),
        "max_drawdown_%": round(float(drawdown * 100), 2),
        "return_1m_%": window_return(21),
        "return_3m_%": window_return(63),
        "return_1y_%": window_return(TRADING_DAYS),
    }


def detect_anomalies(series: Series, window: int = 60, threshold: float = 3.5) -> pd.DataFrame:
    """Flag days whose return is extreme versus a trailing robust baseline.

    Uses a rolling median and median absolute deviation (MAD) so that one
    crash does not mask the next one, and only past data is used per day.
    """
    returns = daily_returns(series)
    med = returns.rolling(window, min_periods=window // 2).median().shift(1)
    mad = (returns - med).abs().rolling(window, min_periods=window // 2).median().shift(1)
    robust_z = 0.6745 * (returns - med) / mad.replace(0, np.nan)
    flagged = robust_z.abs() > threshold
    out = pd.DataFrame(
        {
            "ds": series.values.index[flagged],
            "value": series.values[flagged].to_numpy(),
            "return_%": (returns[flagged] * 100).to_numpy(),
            "robust_z": robust_z[flagged].to_numpy(),
        }
    )
    return out.sort_values("robust_z", key=np.abs, ascending=False).reset_index(drop=True)
