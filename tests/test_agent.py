"""The agent loop, driven by a scripted fake of the Anthropic client (no network)."""

from types import SimpleNamespace

from horizon.agent import SYSTEM_PROMPT, HorizonAgent


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, name, args):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


class FakeMessages:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        content, stop = self.script.pop(0)
        return SimpleNamespace(content=content, stop_reason=stop, model=kwargs["model"])


def fake_client(script):
    messages = FakeMessages(script)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


async def test_agent_runs_tools_and_answers():
    client, messages = fake_client(
        [
            (
                [
                    text("Let me look."),
                    tool_use("t1", "describe_series", {"dataset": "SYNTH"}),
                    tool_use("t2", "forecast", {"dataset": "SYNTH", "model": "naive", "horizon": 3}),
                ],
                "tool_use",
            ),
            ([text("SYNTH ends near 130.")], "end_turn"),
        ]
    )
    seen = []
    agent = HorizonAgent(client=client, on_tool_call=seen.append)
    result = await agent.ask("Where is SYNTH heading?")

    assert result.answer == "SYNTH ends near 130."
    assert [c.name for c in result.tool_calls] == ["describe_series", "forecast"]
    assert not any(c.is_error for c in result.tool_calls)
    assert len(seen) == 2

    first, second = messages.requests
    assert first["system"] == SYSTEM_PROMPT
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert {t["name"] for t in first["tools"]} >= {"forecast", "backtest", "describe_series"}
    results = second["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]  # all results in one user turn


async def test_tool_errors_go_back_to_the_model():
    client, messages = fake_client(
        [
            ([tool_use("t1", "forecast", {"dataset": "SYNTH", "model": "prophet"})], "tool_use"),
            ([text("That model does not exist.")], "end_turn"),
        ]
    )
    result = await HorizonAgent(client=client).ask("Use prophet")
    assert result.tool_calls[0].is_error
    sent = messages.requests[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True


async def test_step_limit():
    loop = [([tool_use(f"t{i}", "list_datasets", {})], "tool_use") for i in range(3)]
    client, _ = fake_client(loop)
    result = await HorizonAgent(client=client, max_steps=3).ask("loop forever")
    assert result.stop_reason == "max_steps"


async def test_refusal_is_reported():
    client, _ = fake_client([([], "refusal")])
    result = await HorizonAgent(client=client).ask("...")
    assert result.stop_reason == "refusal"
    assert "declined" in result.answer
