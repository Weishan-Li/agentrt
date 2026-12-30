"""Condensing older turns with the model, and asking a model for structured output."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentrt.cli import _stream
from agentrt.context import ContextConfig, ContextManager
from agentrt.observability import Pricing
from agentrt.runtime import RunStatus, build_graph
from agentrt.sandbox import HostRunner
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from agentrt.validation.structured import ask_structured
from agentrt.context.summary import HistorySummary, SummaryNotes
from conftest import ScriptedChatModel, tool_call

NOTES = {"work_done": ["read the files"], "key_findings": ["the bug is in calc.py:5"], "open_questions": []}
PRICING = Pricing(input_hit=1, input_miss=1, output=1)
LIMIT = 6_000


class Agent(ScriptedChatModel):
    """Answers summary requests from `summaries` and everything else from `replies`."""

    summaries: list = []
    requests: list = []

    def _generate(self, messages, *args, **kwargs):
        if "work_done" not in str(messages[-1].content) or not isinstance(messages[-1], HumanMessage):
            result = super()._generate(messages, *args, **kwargs)
        else:
            reply = self.summaries[min(len(self.requests), len(self.summaries) - 1)]
            self.requests.append(list(messages))
            if isinstance(reply, Exception):
                raise reply
            message = reply if isinstance(reply, AIMessage) else AIMessage(reply if isinstance(reply, str) else json.dumps(reply))
            result = ScriptedChatModel(replies=[message])._generate(messages)
        tokens = size(messages)
        result.generations[0].message.usage_metadata = {"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens}
        return result


def size(messages) -> int:
    return sum(len(str(m.content) + str(getattr(m, "tool_calls", ""))) for m in messages) // 3


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path)


def thoughts(count: int, size: int = 1_200) -> list[AIMessage]:
    """Turns whose bulk is the model's own text, which replacing outputs cannot shrink."""
    replies = []
    for n in range(count):
        reply = tool_call("list_dir", f"c{n}", path=".")
        reply.content = f"thought {n} " + "w" * size
        replies.append(reply)
    return replies


async def run(ws, summaries, turns=30, **settings):
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    model = Agent(replies=[*thoughts(turns), AIMessage("done")], summaries=summaries, requests=[], prompts=[])
    context = ContextManager(ContextConfig(LIMIT, reply_share=0, **settings), ws, tools.schemas())
    logs: list[str] = []
    graph = build_graph(model, tools, "SYSTEM", max_steps=60, context=context, pricing=PRICING)
    return model, await _stream(graph, "TASK", 60, "m", PRICING, None, logs.append), "\n".join(logs)


def assert_calls_have_results(prompt) -> None:
    open_calls: list[str] = []
    for message in prompt:
        if isinstance(message, ToolMessage):
            assert open_calls and message.tool_call_id == open_calls.pop(0)
        else:
            assert not open_calls
            open_calls = [call["id"] for call in getattr(message, "tool_calls", [])]
    assert not open_calls


async def test_long_run_goes_on_after_summaries(ws):
    (ws.root / "a.txt").write_text("x")
    model, result, log = await run(ws, [NOTES])

    assert result.status == RunStatus.DONE and result.steps == 30
    assert 2 <= result.summaries <= 8 and result.failed_summaries == 0
    assert result.largest_prompt <= LIMIT
    assert max(map(size, model.requests)) <= LIMIT
    last = model.prompts[-1]
    assert last[0].content == "SYSTEM" and "TASK" in last[1].content
    assert "the bug is in calc.py:5" in last[2].content and str(last[2].content).count("<history_summary>") == 1
    assert "thought 29" in last[-2].content  # the latest turns stay word for word
    for prompt in [*model.prompts, *(request[:-1] for request in model.requests)]:
        assert_calls_have_results(prompt)
    assert "[summary] the first" in log

    # Every original turn is in exactly one archive, and the summary says where.
    assert ".agentrt/history/turns-<first>-<last>.txt" in last[2].content
    archives = list((ws.root / ".agentrt/history").iterdir())
    assert len(archives) == result.summaries
    text = "".join(path.read_text(encoding="utf-8") for path in archives)
    covered = text.count(": assistant ===")
    assert [text.count(f"thought {n} ") for n in range(covered)] == [1] * covered
    assert f"Your first {covered} turns" in last[2].content and "result of list_dir (success)" in text


async def test_summary_request_repeats_the_last_prompt(ws):
    model, _, _ = await run(ws, [NOTES], turns=12)
    request = model.requests[0][:-1]
    before = [p for p in model.prompts if len(p) > len(request) and p[: len(request)] == request]
    assert before  # so the provider's prefix cache serves it


async def test_later_summaries_build_on_the_earlier_one(ws):
    model, _, _ = await run(ws, [NOTES])
    assert "<history_summary>" not in str(model.requests[0]) and "the bug is in calc.py:5" in str(model.requests[1][2].content)


def test_earlier_notes_do_not_make_a_summary_worth_it(ws):
    notes = SummaryNotes(work_done=["w" * 5_000], key_findings=[], open_questions=[])
    context = ContextManager(ContextConfig(LIMIT, reply_share=0), ws)

    def history(size: int) -> list:
        turns = [(r, ToolMessage("ok", tool_call_id=r.tool_calls[0]["id"], name="list_dir")) for r in thoughts(4, size)]
        return [message for turn in turns for message in turn]

    def cut(size: int) -> int | None:
        summary = HistorySummary(0, 5, notes)
        return context.assemble("S", "T", history(size), {}, summary=summary, may_summarize=True).summarize_until

    assert cut(2_500) is None  # only one short turn is new
    assert cut(2_900) == 2


async def test_invalid_summary_is_retried_with_the_reason(ws):
    model, result, log = await run(ws, ["Sure! I read it.", {"work_done": "x"}, NOTES], turns=12)
    assert result.status == RunStatus.DONE and result.summaries == 1 and result.failed_summaries == 0
    assert "rejected: it contains no JSON object" in model.requests[1][-1].content
    assert "key_findings: Field required" in model.requests[2][-1].content
    assert log.count("[summary] attempt rejected") == 2


@pytest.mark.parametrize("bad", ["no", RuntimeError("503")])
async def test_failing_summaries_do_not_end_a_run_that_still_fits(ws, bad):
    model, result, log = await run(ws, [bad], turns=12)
    assert result.status == RunStatus.DONE and result.steps == 12
    assert result.largest_prompt <= LIMIT
    assert result.summaries == 0 and result.failed_summaries == 2  # then it stops asking
    assert len(model.requests) == (6 if bad == "no" else 2)
    assert "the run goes on without" in log


async def test_summary_calls_count_towards_the_cost(ws):
    _, result, _ = await run(ws, ["no", NOTES], turns=12)
    assert result.usage.calls == 13 + 2
    assert result.usage.cost == pytest.approx(result.usage.input_tokens / 1e6)


async def test_summaries_can_be_turned_off(ws):
    model, result, _ = await run(ws, [NOTES], summarize=False)
    assert model.requests == [] and result.status == RunStatus.CONTEXT_LIMIT


async def test_replacing_outputs_is_tried_first(ws):
    for n in range(12):
        (ws.root / f"f{n}.txt").write_text(f"{n}\n" + "x" * 1_500)
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    replies = [tool_call("read_file", f"c{n}", path=f"f{n}.txt") for n in range(12)] + [AIMessage("done")]
    model = Agent(replies=replies, summaries=[NOTES], requests=[], prompts=[])
    context = ContextManager(ContextConfig(LIMIT, reply_share=0), ws, tools.schemas())
    graph = build_graph(model, tools, "S", context=context)
    result = await _stream(graph, "t", 30, "m", None, None, lambda text: None)
    assert result.context_shrinks and result.summaries == 0


async def test_unwritable_archive_does_not_lose_the_summary(ws):
    context = ContextManager(ContextConfig(LIMIT), ws)
    (ws.root / ".agentrt").write_text("in the way")
    history = [m for r in thoughts(4) for m in (r, ToolMessage("ok", tool_call_id=r.tool_calls[0]["id"], name="list_dir"))]
    result = await context.summarize(Agent(replies=[], summaries=[NOTES], requests=[]), "S", "T", history, {}, 4)
    assert result.summary.covers == 4 and result.summary.turns == 2 and result.summary.archives == ()
    assert "original turns" not in result.summary.render()


async def ask(*replies, **options):
    model = ScriptedChatModel(replies=list(replies), prompts=[])
    return await ask_structured(model, [HumanMessage("hi")], "Sum up.", SummaryNotes, **options)


async def test_structured_reply_may_be_wrapped_in_text():
    answer = await ask(AIMessage(f"Here:\n```json\n{json.dumps(NOTES)}\n```\nDone."))
    assert answer.value == SummaryNotes(**NOTES) and answer.errors == []


async def test_structured_reply_gives_up_after_two_retries():
    answer = await ask(tool_call("grep", "c1", pattern="x"))
    assert answer.value is None and len(answer.replies) == 3
    assert "called a tool" in answer.errors[0]


async def test_structured_reply_can_be_checked_further():
    answer = await ask(AIMessage(json.dumps(NOTES)), check=lambda notes: "too long")
    assert answer.value is None and answer.errors == ["too long"] * 3
    empty = {"work_done": [], "key_findings": [" "], "open_questions": []}
    assert "key_findings.0" in (await ask(AIMessage(json.dumps(empty)))).errors[0]
