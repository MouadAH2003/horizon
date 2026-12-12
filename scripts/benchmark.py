"""Reproduce the benchmark tables and figures in the README.

python scripts/benchmark.py            # about 6 minutes on a laptop CPU
python scripts/benchmark.py --chronos  # also run the Chronos foundation model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from horizon import backtest, forecast, load_dataset
from horizon.models import DEFAULT_MODELS
from horizon.plots import plot_backtest, plot_forecast

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

SETUPS = [
    ("MSFT", 5, 26),  # one trading week ahead, 26 weekly origins (~6 months)
    ("MSFT", 20, 12),  # one trading month ahead, 12 monthly origins (~1 year)
    ("SYNTH", 5, 12),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chronos", action="store_true")
    args = parser.parse_args()
    models = [*DEFAULT_MODELS, *(["chronos"] if args.chronos else [])]
    ASSETS.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, h, windows in SETUPS:
        series = load_dataset(name)
        result = backtest(series, models, h=h, n_windows=windows)
        key = f"{name}_h{h}"
        results[key] = result.to_dict()
        print(f"\n{key}\n{result.leaderboard.round(3).to_string(index=False)}")
        if h == 5:
            top = [m for m in result.leaderboard["model"] if m != "naive"][:2]
            plot_backtest(series, result.forecasts, ["naive", *top], ASSETS / f"backtest_{name.lower()}.png")

    msft = load_dataset("MSFT")
    plot_forecast(msft, forecast(msft, "auto_ets", h=20), "auto_ets", ASSETS / "forecast_msft.png")
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
