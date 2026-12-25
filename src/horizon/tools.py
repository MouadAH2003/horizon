"""Agent-facing tools: plain functions with JSON-serialisable inputs and outputs.

The same functions back the MCP server (``horizon.mcp_server``) and the
Claude tool-use agent (``horizon.agent``), so any MCP client and the
built-in agent see identical behaviour.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from horizon import analysis, data
from horizon.backtest import backtest as _backtest
from horizon.forecast import forecast as _forecast
from horizon.models import MODELS, available_models

FAST_MODELS = ["naive", "drift", "auto_ets", "auto_theta", "lightgbm"]
OUTPUT_DIR = Path("horizon_outputs")

ModelName = Literal[
    "naive",
    "seasonal_naive",
    "drift",
    "auto_arima",
    "auto_ets",
    "auto_theta",
    "lightgbm",
    "ensemble",
    "chronos",
]
Dataset = Annotated[str, Field(description="Dataset name from list_datasets, e.g. MSFT")]
Horizon = Annotated[int, Field(ge=1, le=260, description="Business days to forecast ahead")]
Level = Annotated[int, Field(ge=50, le=99, description="Prediction interval level in percent")]


def _clean(value):
    """Make numpy/pandas values JSON friendly."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, np.floating | float):
        return None if np.isnan(value) else round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    return value


def list_datasets() -> dict:
    """Datasets the tools can use, with their date range and size."""
    rows = []
    for name in data.list_datasets():
        s = data.load_dataset(name)
        rows.append(
            {"name": s.name, "source": s.source, "start": s.start, "end": s.end, "observations": len(s)}
        )
    return _clean({"datasets": rows})


def list_models() -> dict:
    """Forecasting models, their family, and whether they are installed."""
    return {"models": available_models(), "fast_default_for_backtests": FAST_MODELS}


def describe_series(dataset: Dataset) -> dict:
    """Summary statistics: range, last value, growth, volatility, drawdown, recent returns."""
    return _clean(analysis.describe(data.load_dataset(dataset)))


def forecast(
    dataset: Dataset, model: ModelName = "auto_ets", horizon: Horizon = 10, level: Level = 80
) -> dict:
    """Fit a model on the full history and forecast ``horizon`` business days ahead, with a
    ``level``% prediction interval per day and the total change versus the last value."""
    series = data.load_dataset(dataset)
    fc = _forecast(series, model, horizon, levels=[level])
    last = float(series.values.iloc[-1])
    end = float(fc["mean"].iloc[-1])
    return _clean(
        {
            "dataset": series.name,
            "model": model,
            "last_observed": {"date": series.end, "value": last},
            "horizon_days": horizon,
            "interval_level": level,
            "forecast": [
                {"date": ds, "mean": mean, "lower": lo, "upper": hi}
                for ds, mean, lo, hi in zip(
                    fc["ds"], fc["mean"], fc[f"lo-{level}"], fc[f"hi-{level}"], strict=True
                )
            ],
            "change_over_horizon_%": (end / last - 1) * 100,
        }
    )


@lru_cache(maxsize=32)
def _cached_backtest(dataset: str, models: tuple[str, ...], horizon: int, n_windows: int, level: int):
    return _backtest(data.load_dataset(dataset), models, h=horizon, n_windows=n_windows, level=level)


def backtest(
    dataset: Dataset,
    models: Annotated[
        list[ModelName] | None,
        Field(description="Models to compare; omit for a fast default set. naive is always added."),
    ] = None,
    horizon: Annotated[int, Field(ge=1, le=60, description="Business days per backtest window")] = 5,
    n_windows: Annotated[int, Field(ge=1, le=52, description="Number of rolling windows")] = 6,
    level: Level = 80,
) -> dict:
    """Rolling-origin backtest: fit each model on data before each cutoff only, score the next
    ``horizon`` days, and return a leaderboard ranked by MAE with skill versus the naive baseline,
    MASE, MAPE, interval coverage and directional accuracy. auto_arima and ensemble are slower."""
    chosen = tuple(models or FAST_MODELS)
    unknown = [m for m in chosen if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Choose from {list(MODELS)}")
    return _clean(_cached_backtest(dataset.upper(), chosen, horizon, n_windows, level).to_dict())


def detect_anomalies(
    dataset: Dataset,
    threshold: Annotated[float, Field(gt=0, description="Robust z-score cut-off")] = 3.5,
    top_k: Annotated[int, Field(ge=1, le=100)] = 10,
) -> dict:
    """Days with extreme returns versus a trailing robust (median/MAD) baseline."""
    series = data.load_dataset(dataset)
    found = analysis.detect_anomalies(series, threshold=threshold)
    return _clean(
        {
            "dataset": series.name,
            "threshold_robust_z": threshold,
            "total_flagged": len(found),
            "top": found.head(top_k).to_dict(orient="records"),
        }
    )


def load_csv(
    path: Annotated[str, Field(description="Path to a local CSV file")],
    date_col: str = "Date",
    value_col: str = "Close",
    name: Annotated[str | None, Field(description="Dataset name; defaults to the file name")] = None,
) -> dict:
    """Load a local CSV of daily values and register it as a dataset for the other tools.
    Series are kept on business days, so weekend values are dropped."""
    series = data.load_csv(path, date_col, value_col, name)
    data.register(series)
    _cached_backtest.cache_clear()  # results are cached by name, which may now mean new data
    return _clean(
        {"registered": series.name, "start": series.start, "end": series.end, "observations": len(series)}
    )


def plot_forecast(
    dataset: Dataset,
    model: ModelName = "auto_ets",
    horizon: Horizon = 20,
    history_days: Annotated[int, Field(ge=20, le=2000)] = 120,
) -> dict:
    """Save a PNG of recent history plus the forecast fan; returns the file path."""
    from horizon.plots import plot_forecast as _plot

    series = data.load_dataset(dataset)
    fc = _forecast(series, model, horizon, levels=[80, 95])
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{series.name.lower()}_{model}_{horizon}d.png"
    _plot(series, fc, model, path, history_days=history_days)
    return {"path": str(path.resolve())}


TOOLS = {
    fn.__name__: fn
    for fn in [
        list_datasets,
        list_models,
        describe_series,
        forecast,
        backtest,
        detect_anomalies,
        load_csv,
        plot_forecast,
    ]
}
