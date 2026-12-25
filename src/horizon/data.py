"""Loading and preparing univariate time series.

Every series is held as a :class:`Series`: a name, a business-day indexed
``pandas.Series`` of floats, and some provenance. Models consume the
long format used by the Nixtla ecosystem (``unique_id``, ``ds``, ``y``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

FREQ = "B"  # business days; market holidays are forward-filled


@dataclass(frozen=True)
class Series:
    """A univariate, regularly spaced time series."""

    name: str
    values: pd.Series
    source: str = "unknown"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.values.index, pd.DatetimeIndex):
            raise TypeError("Series values must have a DatetimeIndex")
        if self.values.isna().any():
            raise ValueError("Series values must not contain missing values")
        if len(self.values) < 30:
            raise ValueError("Series needs at least 30 observations")

    def __len__(self) -> int:
        return len(self.values)

    @property
    def start(self) -> pd.Timestamp:
        return self.values.index[0]

    @property
    def end(self) -> pd.Timestamp:
        return self.values.index[-1]

    def to_long(self) -> pd.DataFrame:
        """Return the Nixtla long format: ``unique_id``, ``ds``, ``y``."""
        return pd.DataFrame({"unique_id": self.name, "ds": self.values.index, "y": self.values.to_numpy()})

    def head(self, n: int) -> Series:
        """First ``n`` observations, used for rolling-origin backtests."""
        return Series(self.name, self.values.iloc[:n], self.source, self.meta)

    def tail(self, n: int) -> Series:
        return Series(self.name, self.values.iloc[-n:], self.source, self.meta)


def _regularise(raw: pd.Series) -> pd.Series:
    """Sort, drop duplicates, put on a business-day grid and forward-fill gaps.

    Weekend values are dropped, except that one fills the Monday after it when
    that day has no value of its own.
    """
    raw = raw.astype(float)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    grid = pd.date_range(raw.index[0], raw.index[-1], freq=FREQ)
    out = raw.reindex(raw.index.union(grid)).ffill().reindex(grid)
    out.index.name = "ds"
    return out


def load_csv(
    path: str | Path,
    date_col: str = "Date",
    value_col: str = "Close",
    name: str | None = None,
) -> Series:
    """Load a CSV of daily values with a date column and a numeric value column."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = {date_col, value_col} - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} has no column(s) {sorted(missing)}; columns are {list(frame.columns)}")
    raw = pd.Series(
        pd.to_numeric(frame[value_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame[date_col]),
    ).dropna()
    return Series(
        name=name or path.stem,
        values=_regularise(raw),
        source=str(path),
        meta={"value_col": value_col},
    )


def _bundled_msft() -> Series:
    ref = resources.files("horizon") / "data" / "MSFT.csv"
    with resources.as_file(ref) as path:
        series = load_csv(path, "Date", "Close", name="MSFT")
    return Series(
        "MSFT",
        series.values,
        source="bundled: Microsoft daily close, Jan 2017 to Aug 2022",
        meta={"unit": "USD", "value_col": "Close"},
    )


def _synthetic() -> Series:
    """Trend + weekly seasonality + noise; a series where models *can* beat naive."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2021-01-01", periods=600, freq=FREQ)
    t = np.arange(len(idx))
    y = 100 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 5) + rng.normal(0, 0.8, len(idx))
    return Series(
        "SYNTH",
        pd.Series(y, index=idx, name="SYNTH"),
        source="synthetic: trend + 5-day seasonality + noise",
        meta={"unit": "units"},
    )


_REGISTRY: dict[str, Series] = {}


def register(series: Series) -> None:
    """Make a series available to the tools by name for this process."""
    _REGISTRY[series.name.upper()] = series


def list_datasets() -> list[str]:
    return sorted({"MSFT", "SYNTH", *_REGISTRY})


def load_dataset(name: str = "MSFT") -> Series:
    """Load a bundled or registered dataset by name (case-insensitive)."""
    key = name.upper()
    if key in _REGISTRY:
        return _REGISTRY[key]
    if key == "MSFT":
        return _bundled_msft()
    if key == "SYNTH":
        return _synthetic()
    raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(list_datasets())}")


def fetch_ticker(ticker: str, start: str = "2015-01-01") -> Series:
    """Download daily closes with yfinance (optional dependency ``horizon[data]``)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install the data extra: pip install 'horizon-forecast[data]'") from exc
    frame = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    if frame.empty:
        raise ValueError(f"No data returned for {ticker!r}")
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return Series(ticker.upper(), _regularise(close), source=f"yfinance:{ticker}")
