"""A forecasting analyst agent: Claude plus Horizon's tools.

The agent is an in-process MCP client: it reads tool schemas from the same
``MCPServer`` that ``horizon mcp`` serves and executes calls through it, so
the agent and external MCP clients always share one tool definition.

Needs ``pip install 'horizon-forecast[agent]'`` and Anthropic credentials
(``ant auth login`` or ``ANTHROPIC_API_KEY``). Everything else in Horizon
works without them.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from horizon.mcp_server import build_server

DEFAULT_MODEL = os.environ.get("HORIZON_AGENT_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """\
You are Horizon, a forecasting analyst. You answer questions about time series
using the tools provided, and you never invent numbers: every figure you state
comes from a tool result in this conversation.

How you work:
- Look before you forecast: describe the series, and when the user wants a
  forecast they will rely on, backtest a few models first and use the best one.
- Be honest about skill. If no model beats the naive baseline in the backtest
  (skill_vs_naive_% at or below 0), say so plainly: for liquid stocks this is the
  expected result, and the interval matters more than the point forecast.
- Report forecasts with their prediction interval and the model that made them.
- Keep answers short: lead with the answer, then a few lines of evidence.
- Forecasts are statistical estimates, not investment advice. Say that once
  when the question is about buying or selling."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str
    is_error: bool = False


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None


class HorizonAgent:
    """Claude tool-use loop over the Horizon MCP tools."""

    def __init__(
        self,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_steps: int = 15,
        on_tool_call: Callable[[ToolCall], None] | None = None,
    ):
        if client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:
                raise ImportError("The agent needs: pip install 'horizon-forecast[agent]'") from exc
            client = AsyncAnthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_steps = max_steps
        self.on_tool_call = on_tool_call
        self.server = build_server()
        self._tools: list[dict] | None = None
        self.messages: list[dict] = []

    async def tool_definitions(self) -> list[dict]:
        if self._tools is None:
            self._tools = [
                {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in await self.server.list_tools()
            ]
        return self._tools

    async def _run_tool(self, name: str, arguments: dict) -> ToolCall:
        try:
            result = await self.server.call_tool(name, arguments)
            text = "\n".join(getattr(c, "text", "") for c in result.content)
            call = ToolCall(name, arguments, text, bool(getattr(result, "is_error", False)))
        except Exception as exc:  # validation and model errors go back to Claude
            call = ToolCall(name, arguments, f"Error: {exc}", is_error=True)
        if self.on_tool_call:
            self.on_tool_call(call)
        return call

    async def ask(self, question: str, history: list[dict] | None = None) -> AgentResult:
        messages: list[dict] = [*(history or []), {"role": "user", "content": question}]
        tools = await self.tool_definitions()
        calls: list[ToolCall] = []
        response = None

        for _ in range(self.max_steps):
            response = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                break

            uses = [b for b in response.content if b.type == "tool_use"]
            results = await asyncio.gather(*(self._run_tool(b.name, dict(b.input)) for b in uses))
            calls.extend(results)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": b.id,
                            "content": r.result,
                            "is_error": r.is_error,
                        }
                        for b, r in zip(uses, results, strict=True)
                    ],
                }
            )
        else:
            self.messages = messages
            return AgentResult(
                "Stopped after the step limit before reaching an answer.", calls, "max_steps", self.model
            )

        answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "refusal":
            answer = answer or "The model declined this request."
        elif response.stop_reason == "max_tokens":
            answer += "\n\n[Answer cut off at the output limit.]"
        self.messages = messages
        return AgentResult(answer, calls, response.stop_reason, getattr(response, "model", self.model))

    def ask_sync(self, question: str) -> AgentResult:
        return asyncio.run(self.ask(question))

    def ask_sync_with_history(self, question: str, history: list[dict]) -> AgentResult:
        return asyncio.run(self.ask(question, history))


def format_call(call: ToolCall) -> str:
    args = json.dumps(call.arguments, separators=(",", ":"))
    status = "error" if call.is_error else "ok"
    return f"{call.name}({args}) -> {status}"
