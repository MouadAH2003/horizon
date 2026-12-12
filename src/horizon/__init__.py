"""Horizon: agent-ready time-series forecasting.

Classical, machine-learning and foundation-model forecasters behind one
interface, with honest rolling-origin backtests, exposed to LLM agents
through tool calling and the Model Context Protocol (MCP).
"""

from horizon.backtest import BacktestResult, backtest
from horizon.data import Series, load_csv, load_dataset
from horizon.forecast import forecast
from horizon.models import available_models

__all__ = [
    "BacktestResult",
    "Series",
    "available_models",
    "backtest",
    "forecast",
    "load_csv",
    "load_dataset",
]

__version__ = "1.0.0"
