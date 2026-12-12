"""Matplotlib figures for forecasts and backtests."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from horizon.data import Series

INK = "#1f2933"
ACCENT = "#2563eb"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(colors=INK)


def plot_forecast(series: Series, fc: pd.DataFrame, model: str, path: Path, history_days: int = 120) -> Path:
    hist = series.values.iloc[-history_days:]
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.plot(hist.index, hist.to_numpy(), color=INK, lw=1.4, label="history")
    if "lo-95" in fc:
        ax.fill_between(fc["ds"], fc["lo-95"], fc["hi-95"], color=ACCENT, alpha=0.12, label="95% interval")
    if "lo-80" in fc:
        ax.fill_between(fc["ds"], fc["lo-80"], fc["hi-80"], color=ACCENT, alpha=0.25, label="80% interval")
    ax.plot(fc["ds"], fc["mean"], color=ACCENT, lw=2, label=f"{model} forecast")
    ax.set_title(f"{series.name}: {len(fc)}-day forecast ({model})", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_backtest(
    series: Series, forecasts: pd.DataFrame, models: list[str], path: Path, days: int = 260
) -> Path:
    """Actuals versus each model's backtest forecasts over the evaluated period."""
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    start = forecasts["ds"].min() - pd.tseries.offsets.BDay(20)
    hist = series.values[series.values.index >= start].iloc[-days:]
    ax.plot(hist.index, hist.to_numpy(), color=INK, lw=1.6, label="actual")
    palette = ["#2563eb", "#d97706", "#059669", "#7c3aed", "#dc2626"]
    for model, color in zip(models, palette, strict=False):
        g = forecasts[forecasts["model"] == model]
        for i, (_, w) in enumerate(g.groupby("cutoff")):
            ax.plot(w["ds"], w["yhat"], color=color, lw=1.2, alpha=0.9, label=model if i == 0 else None)
    ax.set_title(f"{series.name}: rolling-origin backtest forecasts", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(models) + 1)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
