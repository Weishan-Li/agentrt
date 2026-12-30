from __future__ import annotations

from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage

from agentrt.observability import Pricing, Usage, pricing_for, usage_from_message
from agentrt.observability.usage import BEIJING
from agentrt.runtime import build_graph
from agentrt.sandbox import HostRunner
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from conftest import ScriptedChatModel

FLASH = pricing_for("deepseek-flash")
MONDAY_10AM = datetime(2026, 12, 21, 10, 0, tzinfo=BEIJING)  # peak
MONDAY_1PM = datetime(2026, 12, 21, 13, 0, tzinfo=BEIJING)  # lunch break, off-peak
SATURDAY_10AM = datetime(2026, 12, 19, 10, 0, tzinfo=BEIJING)  # weekend, off-peak


def deepseek_reply(prompt: int, hit: int, completion: int, reasoning: int = 0, **kwargs) -> AIMessage:
    """An AIMessage shaped like langchain-openai's output for a DeepSeek response."""
    raw = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": prompt - hit,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return AIMessage(
        content="",
        usage_metadata={
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
            "output_token_details": {"reasoning": reasoning},
        },
        response_metadata={"token_usage": raw},
        **kwargs,
    )


@pytest.mark.parametrize(
    ("at", "peak"), [(MONDAY_10AM, True), (MONDAY_1PM, False), (SATURDAY_10AM, False)]
)
def test_deepseek_peak_schedule(at, peak):
    assert FLASH.is_peak(at) is peak


def test_deepseek_cache_hits_are_read_from_raw_usage():
    u = usage_from_message(deepseek_reply(1_000_000, 900_000, 100_000, reasoning=40_000), FLASH, MONDAY_10AM)
    assert (u.input_tokens, u.cache_hit_tokens, u.output_tokens, u.reasoning_tokens) == (
        1_000_000, 900_000, 100_000, 40_000,
    )
    # peak: 0.9M * 0.04 + 0.1M * 2 + 0.1M * 8 = 0.036 + 0.2 + 0.8
    assert u.cost == pytest.approx(1.036)
    assert usage_from_message(deepseek_reply(1_000_000, 900_000, 100_000), FLASH, SATURDAY_10AM).cost == pytest.approx(
        0.518
    )


@pytest.mark.parametrize(
    ("at", "hour"), [(MONDAY_10AM, 12), (MONDAY_10AM.replace(hour=14), 18), (MONDAY_1PM, None), (SATURDAY_10AM, None)]
)
def test_peak_ends(at, hour):
    expected = None if hour is None else at.replace(hour=hour)
    assert FLASH.peak_ends(at.astimezone(timezone.utc)) == expected


def test_no_waiting_without_a_cheaper_period():
    assert Pricing(input_hit=0.1, input_miss=1.0, output=2.0).peak_ends(MONDAY_10AM) is None


def test_openai_style_cache_read_is_preferred():
    msg = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
            "input_token_details": {"cache_read": 60},
        },
    )
    assert usage_from_message(msg, None).cache_hit_tokens == 60


def test_unknown_price_makes_total_cost_unknown(monkeypatch):
    for k in ("INPUT_HIT", "INPUT_MISS", "OUTPUT"):
        monkeypatch.delenv(f"AGENTRT_PRICE_{k}", raising=False)
    assert pricing_for("some-local-model") is None
    priced = usage_from_message(deepseek_reply(10, 0, 1), FLASH)
    unpriced = usage_from_message(deepseek_reply(10, 0, 1), None)
    assert unpriced.cost is None
    assert (priced + unpriced).cost is None
    assert (priced + unpriced).input_tokens == 20


def test_env_prices_override_table(monkeypatch):
    monkeypatch.setenv("AGENTRT_PRICE_INPUT_HIT", "0.1")
    monkeypatch.setenv("AGENTRT_PRICE_INPUT_MISS", "1")
    monkeypatch.setenv("AGENTRT_PRICE_OUTPUT", "2")
    p = pricing_for("deepseek-flash")
    assert p == Pricing(input_hit=0.1, input_miss=1.0, output=2.0)
    assert p.is_peak(SATURDAY_10AM)  # no schedule: always the listed price


async def test_graph_sums_usage_over_calls(buggy_repo):
    model = ScriptedChatModel(
        replies=[
            deepseek_reply(1000, 0, 50, tool_calls=[{"name": "read_file", "args": {"path": "calc.py"}, "id": "c1"}]),
            deepseek_reply(1500, 1000, 20),
        ]
    )
    ws = Workspace(buggy_repo)
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    graph = build_graph(model, tools, "SYSTEM", pricing=FLASH)
    state = await graph.ainvoke({"task": "t", "messages": [], "step": 0})

    u: Usage = state["usage"]
    assert (u.calls, u.input_tokens, u.cache_hit_tokens, u.output_tokens) == (2, 2500, 1000, 70)
    assert u.cost is not None and u.cost > 0
