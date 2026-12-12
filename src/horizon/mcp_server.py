"""Model Context Protocol server exposing Horizon's forecasting tools.

Any MCP client (Claude Desktop, Claude Code, Cursor, an agent framework)
can then list datasets, backtest models and forecast, with no API key
needed on the Horizon side.

Run with ``horizon mcp`` (stdio) or ``horizon mcp --transport streamable-http``.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from horizon import tools

INSTRUCTIONS = """\
Horizon forecasts univariate time series (stock prices, sales, demand).
Start with list_datasets and describe_series. Before trusting a forecast,
run backtest to see whether any model beats the naive baseline on this
series; say so plainly when none does. Forecasts are statistical estimates,
not financial advice."""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES_LOCAL = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def build_server() -> MCPServer:
    server = MCPServer(name="horizon", instructions=INSTRUCTIONS, version="1.0.0")
    for name, fn in tools.TOOLS.items():
        annotations = WRITES_LOCAL if name in {"load_csv", "plot_forecast"} else READ_ONLY
        server.add_tool(fn, name=name, description=(fn.__doc__ or "").strip(), annotations=annotations)

    @server.prompt(name="forecast_report", description="Backtest, then forecast, then explain.")
    def forecast_report(dataset: str = "MSFT", horizon: int = 10) -> str:
        return (
            f"Analyse the {dataset} series. 1) describe_series. 2) backtest the default models "
            f"with horizon {min(horizon, 20)}. 3) forecast {horizon} days with the best model. "
            "4) Report the forecast with its interval, and say whether the best model actually "
            "beat the naive baseline."
        )

    return server


def main(transport: str = "stdio") -> None:
    build_server().run(transport=transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
