# Horizon: agent-ready time-series forecasting

[![CI](https://github.com/MouadAH2003/horizon/actions/workflows/ci.yml/badge.svg)](https://github.com/MouadAH2003/horizon/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![MCP](https://img.shields.io/badge/MCP-server-6f42c1)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

Horizon puts classical, machine-learning and foundation-model forecasters behind one interface,
scores them with honest rolling-origin backtests, and exposes the whole toolkit to LLM agents in two
ways: as a **Model Context Protocol (MCP) server** that any MCP client can use, and as a built-in
**Claude tool-use agent** that answers forecasting questions in plain language.

```text
$ horizon ask "Should I trust a one-week forecast for MSFT? Which model is best?"
  tool describe_series({"dataset":"MSFT"}) -> ok
  tool backtest({"dataset":"MSFT","horizon":5,"n_windows":12}) -> ok
  tool forecast({"dataset":"MSFT","model":"naive","horizon":5}) -> ok
horizon> (answer grounded in the tool results above)
```

<sub>Illustrative trace: the agent chooses its own tool calls for each question.</sub>

## Why this project

Most stock-forecasting notebooks report a high R² for an LSTM and stop there. That number usually
comes from one-step-ahead predictions that copy yesterday's price. Horizon is built around the
question that matters in practice: **does any model beat "tomorrow equals today", out of sample,
with calibrated uncertainty?** And it makes that answer available to an agent, which is told to
check that evidence before it quotes a forecast.

## Features

- **9 models, one interface.** Baselines (naive, seasonal naive, drift), AutoARIMA, AutoETS and
  AutoTheta from Nixtla `statsforecast`, LightGBM on lagged differences via `mlforecast`, an
  ensemble, and optional zero-shot **Amazon Chronos** foundation models.
- **Honest evaluation.** Expanding-window backtests where nothing after a cutoff is seen. Metrics:
  MAE, RMSE, MAPE, MASE, skill versus naive, prediction-interval coverage and directional accuracy.
- **Uncertainty everywhere.** Every forecast carries 80% and 95% intervals (conformal for LightGBM).
- **MCP server.** `horizon mcp` serves 8 typed tools (list, describe, forecast, backtest, anomalies,
  load CSV, plot) to Claude Desktop, Claude Code, Cursor or any MCP-compatible agent framework.
- **Claude agent.** `horizon ask` and `horizon chat` run a tool-use loop on the same MCP tool
  definitions, with adaptive thinking and a system prompt that forbids invented numbers. Its loop is
  tested with a scripted client; it has not been run against the live Claude API yet.
- **Anomaly detection.** Robust (median/MAD) z-scores on returns, using only past data per day.
- **Engineering.** Typed package, CLI, tests, ruff, GitHub Actions on Python 3.11 to 3.13,
  `uv` lock file. No API key is needed for anything except the Claude agent.

## Results

Backtests on Microsoft daily closes (Jan 2017 to Aug 2022, bundled) and on a synthetic series with
trend and a weekly cycle. Reproduce with `python scripts/benchmark.py`; full numbers are in
[`docs/results.json`](docs/results.json).

**MSFT, 5 trading days ahead, 26 weekly origins (Mar to Aug 2022)**

| Rank | Model | Skill vs naive | MAE ($) | MAPE | 80% interval coverage |
|---:|---|---:|---:|---:|---:|
| 1 | naive | 0.0% | 7.45 | 2.74% | 54.6% |
| 2 | drift | -0.6% | 7.50 | 2.75% | 55.4% |
| 3 | auto_arima | -1.4% | 7.56 | 2.78% | 50.8% |
| 4 | ensemble | -1.9% | 7.59 | 2.78% | 56.2% |
| 5 | auto_theta | -1.9% | 7.59 | 2.78% | 50.0% |
| 6 | auto_ets | -2.9% | 7.67 | 2.81% | 63.1% |
| 7 | lightgbm | -11.7% | 8.32 | 3.06% | **79.2%** |
| 8 | seasonal_naive | -37.5% | 10.25 | 3.75% | 44.6% |

**MSFT, 20 trading days ahead, 12 monthly origins:** naive again ranks first (MAE $10.44); the best
challenger, drift, is 2.7% worse.

**Synthetic series (trend + weekly cycle), 5 days ahead, 12 origins**

| Rank | Model | Skill vs naive | MAE | 80% interval coverage |
|---:|---|---:|---:|---:|
| 1 | auto_arima | 82.3% | 0.56 | 86.7% |
| 2 | ensemble | 82.3% | 0.56 | 80.0% |
| 3 | auto_ets | 82.1% | 0.57 | 81.7% |
| 4 | auto_theta | 80.6% | 0.62 | 73.3% |
| 5 | lightgbm | 79.1% | 0.67 | 71.7% |
| 8 | naive | 0.0% | 3.18 | 73.3% |

**What this shows**

1. **On a liquid stock, nothing beats the random walk.** Every model loses to the naive forecast on
   MSFT at both horizons, which is what market efficiency predicts. The same models beat naive by
   about 80% on a series that has real structure, so the pipeline is not the problem.
2. **For stocks, the interval is the useful output.** The model-based 80% intervals covered only
   50% to 63% of outcomes during the 2022 sell-off, because volatility rose faster than the models
   adapt. LightGBM's conformal intervals came closest to their stated 80%.
3. **The agent is told to say so.** Its system prompt requires it to report when no model beats
   naive instead of presenting a point forecast as a prediction.

<p align="center">
  <img src="docs/assets/backtest_msft.png" width="49%" alt="MSFT backtest forecasts versus actuals">
  <img src="docs/assets/backtest_synth.png" width="49%" alt="Synthetic series backtest forecasts">
</p>
<p align="center">
  <img src="docs/assets/forecast_msft.png" width="70%" alt="MSFT 20-day forecast with 80% and 95% intervals">
</p>

The Chronos row is not in these tables: it needs PyTorch and a model download from the Hugging Face
Hub, which this benchmark run did not have. Add it with `python scripts/benchmark.py --chronos`.

## Architecture

```mermaid
flowchart LR
    U([User]) -->|question| CLI[horizon ask / chat]
    CLI --> AG[Claude tool-use loop<br/>horizon.agent]
    EXT([Claude Desktop, Claude Code,<br/>Cursor, agent frameworks]) -->|MCP stdio / HTTP| SRV
    AG -->|list_tools / call_tool| SRV[MCP server<br/>horizon.mcp_server]
    SRV --> TOOLS[Typed tools<br/>horizon.tools]
    TOOLS --> BT[Backtester<br/>rolling origin + metrics]
    TOOLS --> FC[Forecast]
    TOOLS --> AN[Describe + anomalies]
    BT --> M
    FC --> M[Model registry]
    M --> S[statsforecast<br/>naive, drift, ARIMA, ETS, Theta]
    M --> L[mlforecast<br/>LightGBM + conformal]
    M --> C[Chronos<br/>foundation model, optional]
    M --> E[Ensemble]
```

The agent does not have its own copy of the tools: it is an in-process MCP client of the same
server that `horizon mcp` exposes, so the agent and every external client see one tool definition,
one schema and one validation path.

## Quickstart

```bash
git clone https://github.com/MouadAH2003/horizon.git
cd horizon
uv sync                      # or: pip install -e .

uv run horizon datasets
uv run horizon describe -d MSFT
uv run horizon backtest -d MSFT -h 5 -w 8
uv run horizon forecast -d MSFT -m auto_ets -h 10 --plot msft.png
uv run horizon anomalies -d MSFT --top 5
```

Your own data: any CSV of daily values with a date column and a value column. The columns are
`Date` and `Close` unless you name them. Series are kept on business days, so weekend values are
dropped.

```bash
uv run horizon backtest -d path/to/sales.csv --date-col day --value-col units
```

### Ask the agent

```bash
uv sync --extra agent
ant auth login               # or: export ANTHROPIC_API_KEY=...
uv run horizon ask "Backtest the fast models on MSFT and forecast the next 10 days with the best one"
uv run horizon chat          # multi-turn session
```

The agent uses `claude-opus-5-5` with adaptive thinking (override with `--model` or
`HORIZON_AGENT_MODEL`), sends all tool results for a turn back together, returns tool errors to the
model so it can correct itself, and enables server-side refusal fallbacks.

### Use it from any MCP client

```bash
uv run horizon mcp                                # stdio
uv run horizon mcp --transport streamable-http    # HTTP
```

Claude Code:

```bash
claude mcp add horizon -- uv --directory /path/to/horizon run horizon mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "horizon": {
      "command": "uv",
      "args": ["--directory", "/path/to/horizon", "run", "horizon", "mcp"]
    }
  }
}
```

Tools: `list_datasets`, `list_models`, `describe_series`, `forecast`, `backtest`,
`detect_anomalies`, `load_csv`, `plot_forecast`, plus a `forecast_report` prompt. Read-only tools are
annotated as such.

### Foundation model (optional)

```bash
uv sync --extra foundation    # torch + chronos-forecasting
uv run horizon forecast -d MSFT -m chronos -h 20
uv run horizon backtest -d MSFT --models naive,auto_ets,chronos
```

Defaults to `amazon/chronos-bolt-small`; pick another checkpoint with `HORIZON_CHRONOS_MODEL`.
Chronos is not exercised in CI, since it needs the model download, and has not been run yet.

### Python API

```python
from horizon import backtest, forecast, load_dataset

msft = load_dataset("MSFT")
result = backtest(msft, ["naive", "auto_ets", "lightgbm"], h=5, n_windows=8)
print(result.leaderboard)
print(forecast(msft, result.best_model, h=10))
```

## Methodology

- **Data.** Daily closes on a business-day calendar; market holidays are forward-filled.
- **Backtest.** For each origin, fit on everything before it, forecast `h` days, move the origin
  forward by `h`. Errors are pooled across origins. `naive` is always included as the benchmark.
- **Skill vs naive** is `1 - MAE(model) / MAE(naive)` on the same windows: above zero beats the
  random walk. **MASE** scales MAE by the in-sample one-day naive error, so multi-day horizons sit
  above 1 even for good models. **Coverage** is the share of actuals inside the 80% interval.
  **Direction** is how often the forecast called up or down correctly (n/a for flat forecasts).
- **Anomalies.** Robust z-score of each day's return against a trailing 60-day median and MAD.

## Project layout

```text
src/horizon/
  data.py         loading, regularising, dataset registry (bundled MSFT + synthetic)
  models.py       model registry: statsforecast, mlforecast/LightGBM, Chronos, ensemble
  backtest.py     rolling-origin backtester and leaderboard
  metrics.py      MAE, RMSE, MAPE, MASE, coverage, directional accuracy
  analysis.py     summary statistics and anomaly detection
  tools.py        typed, JSON-in/JSON-out tools shared by MCP and the agent
  mcp_server.py   MCP server (stdio, SSE, streamable HTTP)
  agent.py        Claude tool-use agent over the MCP tools
  plots.py, cli.py
scripts/benchmark.py   reproduces the results above
tests/                 data, metrics, models, backtest, tools, MCP, agent loop, CLI
legacy/                the original 2022 ANN, LSTM and ARIMA notebooks
```

## Roadmap

- Exogenous regressors (volume, index level) for the ML models.
- Volatility-aware intervals (GARCH-style) to fix the under-coverage seen in 2022.
- Hierarchical and multi-series forecasting.
- A small web dashboard over the MCP server.

## License

Apache 2.0. The original notebooks from 2022 are in [`legacy/`](legacy/).
