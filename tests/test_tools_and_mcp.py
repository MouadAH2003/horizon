import json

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


def test_describe_known_values():
    d = tools.describe_series("MSFT")
    assert d["last_value"] == 261.47
    assert d["start"] == "2017-01-03"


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
