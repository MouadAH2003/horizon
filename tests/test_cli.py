import pandas as pd
from typer.testing import CliRunner

from horizon.cli import app

runner = CliRunner()


def test_cli_commands():
    for args in (
        ["datasets"],
        ["models"],
        ["describe", "-d", "SYNTH"],
        ["forecast", "-d", "SYNTH", "-m", "naive", "-h", "3"],
        ["backtest", "-d", "SYNTH", "--models", "drift", "-h", "5", "-w", "2"],
        ["anomalies", "-d", "MSFT", "--top", "3"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, (args, result.output)
    assert "naive" in runner.invoke(app, ["models"]).output


def test_cli_reads_a_csv_with_other_column_names(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame({"day": pd.bdate_range("2023-01-02", periods=90), "units": range(90)}).to_csv(
        path, index=False
    )
    columns = ["--date-col", "day", "--value-col", "units"]
    for args in (
        ["describe", "-d", str(path)],
        ["forecast", "-d", str(path), "-m", "naive", "-h", "3"],
        ["backtest", "-d", str(path), "--models", "drift", "-h", "5", "-w", "2"],
        ["anomalies", "-d", str(path)],
    ):
        result = runner.invoke(app, [*args, *columns])
        assert result.exit_code == 0, (args, result.output)
