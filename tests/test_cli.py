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
