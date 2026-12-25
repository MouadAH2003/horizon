import json

import pandas as pd
import pytest

from horizon import tools
from horizon.mcp_server import build_server


def test_tools_return_json_serialisable_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "OUTPUT_DIR", tmp_path / "out")
    payloads = [
        tools.list_datasets(),
        tools.list_models(),
        tools.describe_series("MSFT"),
        tools.forecast("MSFT", "auto_theta", 5),
        tools.backtest("SYNTH", ["drift"], horizon=5, n_windows=2),
        tools.detect_anomalies("MSFT", top_k=3),
        tools.plot_forecast("SYNTH", "naive", 5),
    ]
    for p in payloads:
        json.dumps(p)
    fc = payloads[3]
    assert len(fc["forecast"]) == 5
    assert {"date", "mean", "lower", "upper"} == set(fc["forecast"][0])
    assert (tmp_path / "out").exists()


def test_backtest_tool_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        tools.backtest("SYNTH", ["prophet"])


def test_backtest_uses_the_new_data_after_a_reload(tmp_path):
    path = tmp_path / "reload.csv"
    dates = pd.bdate_range("2023-01-02", periods=90)
    maes = []
    for slope in (1, 2):
        pd.DataFrame({"Date": dates, "Close": [slope * i for i in range(90)]}).to_csv(path, index=False)
        tools.load_csv(str(path))
        board = tools.backtest("reload", ["naive"], horizon=5, n_windows=2)["leaderboard"]
        maes.append(board[0]["MAE"])
    assert maes == [3, 6]


def test_describe_known_values():
    d = tools.describe_series("MSFT")
    assert d["last_value"] == 261.47
    assert d["start"] == "2017-01-03"


def test_series_with_zeros(tmp_path):
    """Sales can be zero on some days, so growth over those days is undefined."""
    path = tmp_path / "zeros.csv"
    values = [0, 0, *range(1, 89)]
    pd.DataFrame({"Date": pd.bdate_range("2023-01-02", periods=90), "Close": values}).to_csv(
        path, index=False
    )
    tools.load_csv(str(path))
    summary = tools.describe_series("zeros")
    assert summary["cagr_%"] is None
    assert summary["last_value"] == 88
    json.dumps([summary, tools.detect_anomalies("zeros")], allow_nan=False)


def test_anomalies_find_covid_crash():
    days = {row["ds"] for row in tools.detect_anomalies("MSFT", top_k=10)["top"]}
    assert "2020-03-16" in days


async def test_mcp_server_lists_and_calls_tools():
    server = build_server()
    listed = {t.name: t for t in await server.list_tools()}
    assert set(listed) == set(tools.TOOLS)
    schema = listed["forecast"].input_schema
    assert "chronos" in schema["properties"]["model"]["enum"]
    assert listed["describe_series"].annotations.read_only_hint is True
    result = await server.call_tool("describe_series", {"dataset": "SYNTH"})
    assert json.loads(result.content[0].text)["name"] == "SYNTH"
