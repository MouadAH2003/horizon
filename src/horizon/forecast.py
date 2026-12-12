"""Fit on the full history and forecast the future."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from horizon.data import Series
from horizon.models import get_model


def forecast(
    series: Series, model: str = "auto_ets", h: int = 10, levels: Sequence[int] = (80, 95)
) -> pd.DataFrame:
    """Forecast ``h`` business days ahead with prediction intervals."""
    if h < 1 or h > 260:
        raise ValueError("Horizon must be between 1 and 260 business days")
    return get_model(model).predict(series, h, levels=list(levels))
