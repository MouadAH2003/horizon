"""Forecasting models behind one small interface.

Each model takes a :class:`~horizon.data.Series` and a horizon ``h`` and
returns a frame with ``ds``, ``mean`` and, for every requested interval
level ``L``, the columns ``lo-L`` and ``hi-L``.

Families:

* **Baselines** (Nixtla ``statsforecast``): naive, seasonal naive, drift.
* **Statistical**: AutoARIMA, AutoETS, AutoTheta, chosen automatically per series.
* **Machine learning**: LightGBM on lagged differences (Nixtla ``mlforecast``)
  with conformal prediction intervals.
* **Foundation model** (optional): Amazon Chronos, zero-shot, no training.
* **Ensemble**: mean of the three statistical models.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from horizon.data import FREQ, Series

SEASON = 5  # one trading week


def future_dates(series: Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(series.end + pd.tseries.offsets.BDay(1), periods=h, freq=FREQ)


def _empty_frame(series: Series, h: int) -> pd.DataFrame:
    return pd.DataFrame({"ds": future_dates(series, h)})


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    description: str
    build: Callable[[], Forecaster]
    optional_dependency: str | None = None


class Forecaster:
    name: str = "base"

    def predict(self, series: Series, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        raise NotImplementedError


class StatsForecaster(Forecaster):
    """Wraps one ``statsforecast`` model."""

    def __init__(self, name: str, factory: Callable[[], object]):
        self.name = name
        self._factory = factory

    def predict(self, series: Series, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        from statsforecast import StatsForecast

        model = self._factory()
        sf = StatsForecast(models=[model], freq=FREQ, n_jobs=1)
        out = sf.forecast(df=series.to_long(), h=h, level=list(levels) or None)
        alias = str(model)
        frame = pd.DataFrame({"ds": future_dates(series, h), "mean": out[alias].to_numpy()})
        for level in levels:
            frame[f"lo-{level}"] = out[f"{alias}-lo-{level}"].to_numpy()
            frame[f"hi-{level}"] = out[f"{alias}-hi-{level}"].to_numpy()
        return frame


class LightGBMForecaster(Forecaster):
    """Gradient-boosted trees on lagged first differences, conformal intervals."""

    name = "lightgbm"

    def __init__(self, lags: Sequence[int] = tuple(range(1, 11)), seed: int = 0):
        self.lags = list(lags)
        self.seed = seed

    def predict(self, series: Series, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        import lightgbm as lgb
        from mlforecast import MLForecast
        from mlforecast.lag_transforms import RollingMean, RollingStd
        from mlforecast.target_transforms import Differences
        from mlforecast.utils import PredictionIntervals

        model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.seed,
            verbosity=-1,
        )
        fcst = MLForecast(
            models={"lightgbm": model},
            freq=FREQ,
            lags=self.lags,
            lag_transforms={1: [RollingMean(window_size=5), RollingStd(window_size=20)]},
            date_features=["dayofweek", "month"],
            target_transforms=[Differences([1])],
        )
        intervals = PredictionIntervals(n_windows=10, h=h) if levels else None
        fcst.fit(series.to_long(), prediction_intervals=intervals)
        out = fcst.predict(h, level=list(levels) or None)
        frame = pd.DataFrame({"ds": future_dates(series, h), "mean": out["lightgbm"].to_numpy()})
        for level in levels:
            frame[f"lo-{level}"] = out[f"lightgbm-lo-{level}"].to_numpy()
            frame[f"hi-{level}"] = out[f"lightgbm-hi-{level}"].to_numpy()
        return frame


class ChronosForecaster(Forecaster):
    """Zero-shot forecasts from a pretrained Chronos model (Amazon).

    Needs ``pip install 'horizon-forecast[foundation]'`` and network access to
    the Hugging Face Hub on first use. Set ``HORIZON_CHRONOS_MODEL`` to pick a
    checkpoint (default ``amazon/chronos-bolt-small``).
    """

    name = "chronos"
    _pipeline = None

    def __init__(self, model_id: str | None = None, context_length: int = 512):
        self.model_id = model_id or os.environ.get("HORIZON_CHRONOS_MODEL", "amazon/chronos-bolt-small")
        self.context_length = context_length

    def _load(self):
        if ChronosForecaster._pipeline is None:
            try:
                import torch
                from chronos import BaseChronosPipeline
            except ImportError as exc:
                raise ImportError(
                    "Chronos needs the foundation extra: pip install 'horizon-forecast[foundation]'"
                ) from exc
            ChronosForecaster._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map="cpu", torch_dtype=torch.float32
            )
        return ChronosForecaster._pipeline

    def predict(self, series: Series, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        import torch

        pipeline = self._load()
        quantiles = sorted(
            {0.5, *[(100 - lv) / 200 for lv in levels], *[1 - (100 - lv) / 200 for lv in levels]}
        )
        context = torch.tensor(series.values.to_numpy()[-self.context_length :], dtype=torch.float32)
        q, _mean = pipeline.predict_quantiles(context, prediction_length=h, quantile_levels=quantiles)
        q = q[0] if isinstance(q, list) else q
        arr = np.asarray(q, dtype=float).reshape(-1, h, len(quantiles))[0]  # (h, n_quantiles)
        frame = pd.DataFrame({"ds": future_dates(series, h), "mean": arr[:, quantiles.index(0.5)]})
        for level in levels:
            lo, hi = (100 - level) / 200, 1 - (100 - level) / 200
            frame[f"lo-{level}"] = arr[:, quantiles.index(lo)]
            frame[f"hi-{level}"] = arr[:, quantiles.index(hi)]
        return frame


class EnsembleForecaster(Forecaster):
    """Equal-weight average of member forecasts (means and interval bounds)."""

    def __init__(self, name: str, members: Sequence[str]):
        self.name = name
        self.members = list(members)

    def predict(self, series: Series, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        frames = [get_model(m).predict(series, h, levels) for m in self.members]
        out = frames[0][["ds"]].copy()
        for col in frames[0].columns.drop("ds"):
            out[col] = np.mean([f[col].to_numpy() for f in frames], axis=0)
        return out


def _stats(name: str, cls_name: str, **kwargs) -> Callable[[], Forecaster]:
    def build() -> Forecaster:
        import statsforecast.models as sm

        cls = getattr(sm, cls_name)
        return StatsForecaster(name, lambda: cls(**kwargs))

    return build


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec("naive", "baseline", "Tomorrow equals today (random walk).", _stats("naive", "Naive")),
        ModelSpec(
            "seasonal_naive",
            "baseline",
            "Repeat the value from one trading week ago.",
            _stats("seasonal_naive", "SeasonalNaive", season_length=SEASON),
        ),
        ModelSpec(
            "drift",
            "baseline",
            "Random walk with the historical average drift.",
            _stats("drift", "RandomWalkWithDrift"),
        ),
        ModelSpec(
            "auto_arima",
            "statistical",
            "ARIMA with orders chosen automatically by information criteria.",
            _stats("auto_arima", "AutoARIMA", season_length=SEASON),
        ),
        ModelSpec(
            "auto_ets",
            "statistical",
            "Exponential smoothing (error/trend/season) chosen automatically.",
            _stats("auto_ets", "AutoETS", season_length=SEASON),
        ),
        ModelSpec(
            "auto_theta",
            "statistical",
            "Theta method, M3/M4 competition favourite.",
            _stats("auto_theta", "AutoTheta", season_length=SEASON),
        ),
        ModelSpec(
            "lightgbm",
            "machine_learning",
            "LightGBM on lagged differences and rolling stats, conformal intervals.",
            LightGBMForecaster,
        ),
        ModelSpec(
            "ensemble",
            "ensemble",
            "Average of AutoARIMA, AutoETS and AutoTheta.",
            lambda: EnsembleForecaster("ensemble", ["auto_arima", "auto_ets", "auto_theta"]),
        ),
        ModelSpec(
            "chronos",
            "foundation_model",
            "Amazon Chronos pretrained transformer, zero-shot.",
            ChronosForecaster,
            optional_dependency="foundation",
        ),
    ]
}

DEFAULT_MODELS = [
    "naive",
    "drift",
    "seasonal_naive",
    "auto_arima",
    "auto_ets",
    "auto_theta",
    "lightgbm",
    "ensemble",
]


def chronos_installed() -> bool:
    try:
        import chronos  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def available_models() -> list[dict]:
    """Describe every model and whether it can run in this environment."""
    rows = []
    for spec in MODELS.values():
        ready = spec.optional_dependency is None or chronos_installed()
        rows.append(
            {
                "name": spec.name,
                "family": spec.family,
                "description": spec.description,
                "installed": ready,
                **(
                    {"install": f"pip install 'horizon-forecast[{spec.optional_dependency}]'"}
                    if not ready
                    else {}
                ),
            }
        )
    return rows


def get_model(name: str) -> Forecaster:
    try:
        spec = MODELS[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}. Choose from: {', '.join(MODELS)}") from None
    return spec.build()
