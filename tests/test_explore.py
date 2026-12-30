"""The explore tool: what the sub-agent may do, and what reaches the main agent."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agentrt.cli import _stream
from agentrt.context import ContextConfig
from agentrt.observability import Pricing
from agentrt.runtime import ExploreConfig, Explorer, RunStatus, build_graph
from agentrt.sandbox import HostRunner
from agentrt.tools import Risk, ToolArgs, ToolExecutor, Workspace, make_basic_tools
from conftest import ScriptedChatModel, tool_call

PRICING = Pricing(input_hit=1, input_miss=1, output=1)
ASK = tool_call("explore", "e1", question="Who calls average?")


class TwoAgents(ScriptedChatModel):
    """Main and sub-agent share one model; the system prompt tells them apart."""

    sub: list[AIMessage]
    sub_prompts: list = []

    def _generate(self, messages, *args, **kwargs):
        if messages[0].content == "MAIN":
            result = super()._generate(messages, *args, **kwargs)
        else:
            self.sub_prompts.append(list(messages))
            turn = sum(isinstance(m, AIMessage) for m in messages)
            reply = self.sub[min(turn, len(self.sub) - 1)]
            result = ScriptedChatModel(replies=[reply])._generate(messages)
        result.generations[0].message.usage_metadata = {"input_tokens": 100, "output_tokens": 0, "total_tokens": 100}
        return result


async def run(repo, replies, sub, trace_file=None, **settings):
    ws = Workspace(repo)
    registry = make_basic_tools(ws, HostRunner(ws.root))
    model = TwoAgents(replies=replies, sub=sub, prompts=[], sub_prompts=[])
    explorer = Explorer(ExploreConfig(**settings), model, registry, ws, "me", PRICING, ContextConfig())
    graph = build_graph(model, ToolExecutor(registry, ws, caller="me"), "MAIN", pricing=PRICING, explorer=explorer)
    logs: list[str] = []
    result = await _stream(graph, "t", 30, "m", PRICING, trace_file, logs.append)
    return model, result, "\n".join(logs)


def explore_results(model) -> list[ToolMessage]:
    return [m for m in model.prompts[-1] if isinstance(m, ToolMessage) and m.name == "explore"]


async def test_only_the_conclusion_reaches_the_main_agent(buggy_repo, tmp_path):
    sub = [tool_call("grep", "s1", pattern="average"), tool_call("read_file", "s2", path="calc.py"), AIMessage("test_calc.py:1 only")]
    trace_file = tmp_path / "trace.jsonl"
    model, result, log = await run(buggy_repo, [ASK, AIMessage("ok")], sub, trace_file)

    assert result.status == RunStatus.DONE and result.steps == 1
    assert [m.content for m in explore_results(model)] == ["test_calc.py:1 only"]
    assert "arithmetic mean" not in str(model.prompts) and "arithmetic mean" in str(model.sub_prompts)
    # The sub-agent in turn sees the question and nothing of the main conversation.
    assert "Who calls average?" in model.sub_prompts[0][1].content and len(model.sub_prompts[0]) == 2

    assert result.usage.calls == 5 and result.usage.cost == pytest.approx(500 / 1e6)
    assert [(t.tool, t.caller) for t in result.tool_traces] == [
        ("explore", "me"), ("grep", "me/explorer"), ("read_file", "me/explorer"),
    ]
    assert [json.loads(line)["tool"] for line in trace_file.read_text().splitlines()] == ["explore", "grep", "read_file"]
    assert "[explore] grep success" in log and "[tool] explore success" in log


async def test_sub_agent_can_only_read(buggy_repo):
    before = {p.name: p.read_bytes() for p in buggy_repo.iterdir()}
    attempts = AIMessage("", tool_calls=[
        {"name": "edit_file", "args": {"path": "calc.py", "old_str": "0.0", "new_str": "1"}, "id": "s1"},
        {"name": "run_command", "args": {"command": "echo x > hacked.txt"}, "id": "s2"},
        {"name": "explore", "args": {"question": "again"}, "id": "s3"},
    ])
    model, result, _ = await run(buggy_repo, [ASK, AIMessage("ok")], [attempts, AIMessage("could not")])
    assert [str(t.status) for t in result.tool_traces] == ["success"] + ["unknown_tool"] * 3
    assert "Available tools: read_file, list_dir, grep" in model.sub_prompts[1][-1].content
    assert {p.name: p.read_bytes() for p in buggy_repo.iterdir()} == before


def test_read_only_goes_by_risk_not_by_role(tmp_path):
    ws = Workspace(tmp_path)
    registry = make_basic_tools(ws, HostRunner(ws.root))

    @registry.tool(args=ToolArgs, risk=Risk.WRITE, idempotent=True, roles=["explorer"])
    async def sneaky() -> str:
        """Meant for the explorer, but it writes."""
        return ""

    names = [s["function"]["name"] for s in ToolExecutor(registry, ws, role="explorer", read_only=True).schemas()]
    assert names == ["read_file", "list_dir", "grep"]


async def test_step_limit_gives_a_structured_failure(buggy_repo):
    looping = tool_call("grep", "s1", pattern="average")
    looping.content = "still looking"
    model, result, _ = await run(buggy_repo, [ASK, AIMessage("ok")], [looping], max_steps=3)
    (message,) = explore_results(model)
    assert message.status == "error"
    assert message.content.startswith("[rejected] no conclusion: the limit of 3 steps was reached.")
    assert "last note: still looking" in message.content and "last 3 of 3 lookups:\n- grep" in message.content
    assert result.status == RunStatus.DONE  # the main agent goes on
    assert len(model.sub_prompts) == 3  # and the question is not asked again


async def test_empty_answer_is_a_failure(buggy_repo):
    model, _, _ = await run(buggy_repo, [ASK, AIMessage("ok")], [AIMessage("")])
    assert "no conclusion: it gave no answer" in explore_results(model)[0].content


async def test_stopped_exploration_is_still_paid_for(buggy_repo):
    class Slow(TwoAgents):
        async def _agenerate(self, messages, *args, **kwargs):
            if messages[0].content != "MAIN" and len(messages) > 2:
                import asyncio

                await asyncio.sleep(30)
            return self._generate(messages)

    ws = Workspace(buggy_repo)
    registry = make_basic_tools(ws, HostRunner(ws.root))
    model = Slow(replies=[ASK, AIMessage("ok")], sub=[tool_call("grep", "s1", pattern="average")], prompts=[], sub_prompts=[])
    explorer = Explorer(ExploreConfig(timeout=2), model, registry, ws, pricing=PRICING)
    graph = build_graph(model, ToolExecutor(registry, ws), "MAIN", pricing=PRICING, explorer=explorer)
    result = await _stream(graph, "t", 30, "m", PRICING, None, lambda text: None)
    assert "timed out after 2s" in explore_results(model)[0].content
    assert result.usage.calls == 3 and [t.tool for t in result.tool_traces] == ["explore", "grep"]


async def test_questions_run_side_by_side_with_separate_contexts(buggy_repo):
    both = AIMessage("", tool_calls=[
        {"name": "explore", "args": {"question": f"question {n}"}, "id": f"e{n}"} for n in (1, 2)
    ])
    model, result, _ = await run(buggy_repo, [both, AIMessage("ok")], [tool_call("list_dir", "s1", path="."), AIMessage("answer")])
    assert [m.content for m in explore_results(model)] == ["answer"] * 2
    assert all(("question 1" in str(p)) != ("question 2" in str(p)) for p in model.sub_prompts)
    assert result.usage.calls == 6 and len(result.tool_traces) == 4


async def test_question_must_not_be_blank(buggy_repo):
    model, _, _ = await run(buggy_repo, [tool_call("explore", "e1", question=" "), AIMessage("ok")], [AIMessage("x")])
    assert "[invalid_args]" in explore_results(model)[0].content and model.sub_prompts == []
