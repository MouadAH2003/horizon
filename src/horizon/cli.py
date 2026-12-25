"""``horizon`` command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from horizon import analysis, data
from horizon.backtest import backtest as run_backtest
from horizon.forecast import forecast as run_forecast
from horizon.models import DEFAULT_MODELS, available_models

app = typer.Typer(help="Agent-ready time-series forecasting.", no_args_is_help=True, add_completion=False)
console = Console()

DatasetOpt = Annotated[str, typer.Option("--dataset", "-d", help="Dataset name or path to a CSV")]
DateColOpt = Annotated[str, typer.Option(help="Date column, when the dataset is a CSV")]
ValueColOpt = Annotated[str, typer.Option(help="Value column, when the dataset is a CSV")]


def _series(dataset: str, date_col: str, value_col: str) -> data.Series:
    if dataset.lower().endswith(".csv"):
        series = data.load_csv(dataset, date_col, value_col)
        data.register(series)
        return series
    return data.load_dataset(dataset)


def _table(frame, title: str) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    for col in frame.columns:
        table.add_column(str(col), justify="right" if frame[col].dtype.kind in "fi" else "left")
    for row in frame.itertuples(index=False):
        table.add_row(*[f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row])
    return table


@app.command()
def datasets() -> None:
    """List bundled and registered datasets."""
    for name in data.list_datasets():
        s = data.load_dataset(name)
        console.print(f"[bold]{s.name}[/] {s.start.date()} to {s.end.date()} ({len(s)} obs) - {s.source}")


@app.command()
def models() -> None:
    """List forecasting models."""
    for m in available_models():
        mark = "[green]ready[/]" if m["installed"] else f"[yellow]{escape(m['install'])}[/]"
        console.print(f"[bold]{m['name']:<15}[/] {m['family']:<17} {mark}  {m['description']}")


@app.command()
def describe(
    dataset: DatasetOpt = "MSFT", date_col: DateColOpt = "Date", value_col: ValueColOpt = "Close"
) -> None:
    """Summary statistics for a series."""
    console.print_json(json.dumps(analysis.describe(_series(dataset, date_col, value_col))))


@app.command()
def forecast(
    dataset: DatasetOpt = "MSFT",
    model: Annotated[str, typer.Option("--model", "-m")] = "auto_ets",
    horizon: Annotated[int, typer.Option("--horizon", "-h")] = 10,
    plot: Annotated[Path | None, typer.Option(help="Save a PNG of the forecast here")] = None,
    date_col: DateColOpt = "Date",
    value_col: ValueColOpt = "Close",
) -> None:
    """Forecast ahead with 80% and 95% prediction intervals."""
    series = _series(dataset, date_col, value_col)
    fc = run_forecast(series, model, horizon)
    fc["ds"] = fc["ds"].dt.date
    console.print(_table(fc, f"{series.name} - {model} - {horizon} business days"))
    if plot:
        from horizon.plots import plot_forecast

        plot_forecast(series, run_forecast(series, model, horizon), model, plot)
        console.print(f"Saved {plot}")


@app.command()
def backtest(
    dataset: DatasetOpt = "MSFT",
    models: Annotated[str, typer.Option("--models", help="Comma-separated model names")] = ",".join(
        DEFAULT_MODELS
    ),
    horizon: Annotated[int, typer.Option("--horizon", "-h")] = 5,
    windows: Annotated[int, typer.Option("--windows", "-w")] = 8,
    out: Annotated[Path | None, typer.Option(help="Write the leaderboard as JSON")] = None,
    date_col: DateColOpt = "Date",
    value_col: ValueColOpt = "Close",
) -> None:
    """Rolling-origin backtest and leaderboard."""
    series = _series(dataset, date_col, value_col)
    with console.status(f"Backtesting {series.name}..."):
        result = run_backtest(
            series, [m.strip() for m in models.split(",") if m.strip()], h=horizon, n_windows=windows
        )
    console.print(_table(result.leaderboard, f"{series.name}: {windows} windows x {horizon} days"))
    for name, err in result.errors.items():
        console.print(f"[yellow]{name} skipped:[/] {err}")
    if out:
        out.write_text(json.dumps(result.to_dict(), indent=2, default=str))
        console.print(f"Saved {out}")


@app.command()
def anomalies(
    dataset: DatasetOpt = "MSFT",
    threshold: float = 3.5,
    top: int = 10,
    date_col: DateColOpt = "Date",
    value_col: ValueColOpt = "Close",
) -> None:
    """Days with extreme moves versus a trailing robust baseline."""
    found = analysis.detect_anomalies(_series(dataset, date_col, value_col), threshold=threshold).head(top)
    found["ds"] = found["ds"].dt.date
    console.print(_table(found, f"Top {top} anomalies"))


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question for the forecasting agent")],
    model: Annotated[str | None, typer.Option(help="Claude model id")] = None,
    effort: Annotated[str, typer.Option(help="low, medium, high, xhigh or max")] = "medium",
) -> None:
    """Ask the Claude-powered forecasting agent a question."""
    _agent_session([question], model, effort)


@app.command()
def chat(
    model: Annotated[str | None, typer.Option(help="Claude model id")] = None,
    effort: Annotated[str, typer.Option()] = "medium",
) -> None:
    """Interactive session with the forecasting agent (Ctrl-D to quit)."""
    _agent_session(None, model, effort)


def _agent_session(questions: list[str] | None, model: str | None, effort: str) -> None:
    from horizon.agent import DEFAULT_MODEL, HorizonAgent, format_call

    agent = HorizonAgent(
        model=model or DEFAULT_MODEL,
        effort=effort,
        on_tool_call=lambda c: console.print(f"  [dim]tool {format_call(c)}[/]"),
    )
    history: list[dict] = []
    pending = list(questions) if questions else None
    while True:
        if pending is not None:
            if not pending:
                return
            question = pending.pop(0)
        else:
            try:
                question = console.input("[bold cyan]you>[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not question:
                continue
        with console.status("Thinking..."):
            result = agent.ask_sync_with_history(question, history)
        history = agent.messages
        console.print(f"[bold green]horizon>[/] {result.answer}\n")


@app.command()
def mcp(
    transport: Annotated[str, typer.Option(help="stdio, sse or streamable-http")] = "stdio",
) -> None:
    """Serve the tools over the Model Context Protocol."""
    from horizon.mcp_server import main

    main(transport)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
