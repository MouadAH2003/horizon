"""Rolling-origin (expanding window) backtesting.

For each of ``n_windows`` cutoffs, every model is fit on data up to the
cutoff only and forecasts the next ``h`` business days. Errors are pooled
across windows. Nothing after a cutoff is ever seen by the model, which is
the leak the original notebooks had (they scaled the full series and
scored one-step-ahead predictions).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from horizon import metrics
from horizon.data import Series
from horizon.models import DEFAULT_MODELS, get_model


@dataclass
class BacktestResult:
    dataset: str
    horizon: int
    n_windows: int
    step: int
    level: int
    leaderboard: pd.DataFrame
    forecasts: pd.DataFrame = field(repr=False)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def best_model(self) -> str:
        return str(self.leaderboard.iloc[0]["model"])

    def to_dict(self) -> dict:
        board = self.leaderboard.round(3).astype(object)
        return {
            "dataset": self.dataset,
            "horizon_days": self.horizon,
            "n_windows": self.n_windows,
            "step_days": self.step,
            "interval_level": self.level,
            "best_model": self.best_model,
            "leaderboard": board.where(board.notna(), None).to_dict(orient="records"),
            "failed_models": self.errors,
            "notes": (
                "Ranked by MAE. skill_vs_naive_% above 0 means the model beats the naive "
                "random-walk forecast on the same windows; MASE scales MAE by the in-sample "
                "one-day naive error. direction_% is how often the forecast called the "
                "direction of the move (n/a for flat forecasts). "
                f"Coverage is the share of actuals inside the {self.level}% interval; "
                f"well calibrated is close to {self.level}."
            ),
        }


def cutoffs(n: int, h: int, n_windows: int, step: int) -> list[int]:
    """Training lengths for each window, oldest first."""
    last = n - h
    points = [last - i * step for i in range(n_windows)][::-1]
    if points[0] < 60:
        raise ValueError(
            f"Not enough history: {n} points cannot fit {n_windows} windows of h={h}, step={step}"
        )
    return points


def backtest(
    series: Series,
    models: Sequence[str] | None = None,
    h: int = 5,
    n_windows: int = 8,
    step: int | None = None,
    level: int = 80,
) -> BacktestResult:
    """Backtest ``models`` on ``series`` and return a leaderboard sorted by MAE.

    The naive model is always included as the benchmark for ``skill_vs_naive_%``.
    """
    models = list(models or DEFAULT_MODELS)
    if "naive" not in models:  # always needed as the skill benchmark
        models = ["naive", *models]
    step = step or h
    y_all = series.values.to_numpy()
    rows: list[pd.DataFrame] = []
    errors: dict[str, str] = {}
    timings: dict[str, float] = {}

    for name in models:
        model = get_model(name)
        started = time.perf_counter()
        try:
            for cut in cutoffs(len(series), h, n_windows, step):
                train = series.head(cut)
                fc = model.predict(train, h, levels=[level])
                actual = y_all[cut : cut + h]
                rows.append(
                    pd.DataFrame(
                        {
                            "model": name,
                            "cutoff": train.end,
                            "ds": fc["ds"].to_numpy(),
                            "step": np.arange(1, h + 1),
                            "y": actual,
                            "yhat": fc["mean"].to_numpy(),
                            "lo": fc[f"lo-{level}"].to_numpy(),
                            "hi": fc[f"hi-{level}"].to_numpy(),
                            "last": train.values.iloc[-1],
                            "scale": metrics.mase_scale(train.values.to_numpy()),
                        }
                    )
                )
        except Exception as exc:  # keep the other models going
            errors[name] = f"{type(exc).__name__}: {exc}"
            rows = [r for r in rows if r["model"].iloc[0] != name]
            continue
        timings[name] = time.perf_counter() - started

    if not rows:
        raise RuntimeError(f"Every model failed: {errors}")
    forecasts = pd.concat(rows, ignore_index=True)
    leaderboard = _score(forecasts, timings)
    return BacktestResult(series.name, h, n_windows, step, level, leaderboard, forecasts, errors)


def _score(fc: pd.DataFrame, timings: dict[str, float]) -> pd.DataFrame:
    records = []
    for name, g in fc.groupby("model", sort=False):
        y, yhat = g["y"].to_numpy(), g["yhat"].to_numpy()
        das = [
            metrics.directional_accuracy(w["last"].iloc[0], w["y"].to_numpy(), w["yhat"].to_numpy())
            for _, w in g.groupby("cutoff")
        ]
        records.append(
            {
                "model": name,
                "MASE": float(np.mean(np.abs(y - yhat) / g["scale"].to_numpy())),
                "MAE": metrics.mae(y, yhat),
                "RMSE": metrics.rmse(y, yhat),
                "MAPE_%": metrics.mape(y, yhat),
                "coverage_%": metrics.coverage(y, g["lo"].to_numpy(), g["hi"].to_numpy()),
                "direction_%": float(np.nanmean(das)) if not np.all(np.isnan(das)) else float("nan"),
                "fit_seconds": timings.get(name, float("nan")),
            }
        )
    board = pd.DataFrame(records)
    naive_mae = float(board.loc[board["model"] == "naive", "MAE"].iloc[0])
    board.insert(1, "skill_vs_naive_%", (1 - board["MAE"] / naive_mae) * 100)
    board = board.sort_values("MAE", kind="stable").reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board
