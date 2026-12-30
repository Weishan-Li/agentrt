from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentrt.cli import _stream
from agentrt.context import ContextConfig, ContextManager
from agentrt.context.manager import superseded_ids
from agentrt.runtime import RunStatus, build_graph
from agentrt.sandbox import HostRunner
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from conftest import ScriptedChatModel, tool_call

BIG = "x" * 3_000  # about 1,000 tokens


def turn(number: int, content: str = BIG, name: str = "grep", status: str = "success", artifact=None, **args) -> list:
    """One model turn with one tool call; the call id repeats across turns, as some providers do."""
    call = tool_call(name, "call_0", **(args or {"pattern": f"p{number}"}))
    call.id = f"ai{number}"
    result = ToolMessage(content, tool_call_id="call_0", name=name, id=f"t{number}", status=status, artifact=artifact)
    return [call, result]


def flat(turns: list[list]) -> list:
    return [message for turn_ in turns for message in turn_]


def lines(first: int, last: int) -> str:
    return "\n".join(f"{n:>5}\tcode" for n in range(first, last + 1))


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path)


def manager(ws, prompt_limit: int, **settings) -> ContextManager:
    return ContextManager(ContextConfig(max_tokens=prompt_limit, reply_share=0, **settings), ws)


def test_history_below_the_threshold_is_sent_unchanged(ws):
    history = flat([turn(1, pattern="same"), turn(2, pattern="same")])
    result = manager(ws, 10_000).assemble("SYS", "T", history, {})
    assert result.messages[0] == SystemMessage("SYS") and isinstance(result.messages[1], HumanMessage)
    assert result.messages[2:] == history
    assert result.shrink is None and result.replaced == {} and result.fits


def test_outdated_outputs_go_first_and_files_are_not_needed(ws):
    history = flat([turn(1, pattern="same"), turn(2, pattern="same"), turn(3), turn(4)])
    result = manager(ws, 5_000, shrink_to=0.75).assemble("SYS", "T", history, {})
    assert list(result.replaced) == ["t1"] and "outdated" in result.replaced["t1"]
    assert (result.shrink.superseded, result.shrink.moved_to_files) == (1, 0)
    assert history[1].content == BIG  # the original is kept
    assert not (ws.root / ".agentrt").exists()


def test_oldest_outputs_move_to_files_until_the_target_is_met(ws):
    history = flat([turn(n, content=f"{n}:" + BIG) for n in range(1, 9)])
    result = manager(ws, 10_000).assemble("SYS", "T", history, {})
    assert list(result.replaced) == ["t1", "t2", "t3", "t4"]  # 8,000 tokens down to under 5,000
    assert result.shrink.tokens_after <= 5_000
    path = result.replaced["t1"].split("the full output is in ")[1].rstrip("]")
    assert (ws.root / path).read_text(encoding="utf-8") == "1:" + BIG
    # Calls and results still alternate, so the request stays valid.
    assert [type(m) for m in result.messages[2:]] == [type(m) for m in history]


def test_replacements_stay_so_the_prefix_does_not_change(ws):
    context = manager(ws, 9_000)
    history = flat([turn(n) for n in range(1, 9)])
    first = context.assemble("SYS", "T", history, {})
    second = context.assemble("SYS", "T", history + flat([turn(9)]), first.replaced)
    assert second.replaced == {} and second.shrink is None
    assert second.messages[: len(first.messages)] == first.messages


def test_recent_outputs_are_replaced_only_to_meet_the_limit(ws):
    small, large = "s" * 3_000, "l" * 30_000
    history = flat([turn(1, content=small), turn(2, content=large), turn(3, content=small)])
    result = manager(ws, 5_000).assemble("SYS", "T", history, {})
    assert list(result.replaced) == ["t2"] and result.fits


def test_outputs_the_model_has_not_seen_yet_are_replaced_last(ws):
    seen, unseen = "s" * 6_000, "u" * 9_000
    history = flat([turn(1, content=seen), turn(2, content=seen), turn(3, content=unseen)])
    result = manager(ws, 6_800).assemble("SYS", "T", history, {})
    assert list(result.replaced) == ["t1"] and result.fits  # not t3, although it is larger


def test_limit_leaves_room_for_a_wrong_estimate(ws):
    # Seen with DeepSeek: 7,435 tokens estimated, 8,213 counted, limit 7,650.
    history = flat([turn(1, content="1 " * 11_000)])
    result = manager(ws, 7_650).assemble("SYS", "T", history, {})
    assert 7_300 < result.shrink.tokens_before < 7_650
    assert list(result.replaced) == ["t1"] and result.fits


def test_output_already_saved_by_the_executor_is_not_saved_again(ws):
    history = flat([turn(1, artifact=".agentrt/outputs/grep-1.txt"), *[turn(n) for n in range(2, 7)]])
    result = manager(ws, 6_500, shrink_to=0.75).assemble("SYS", "T", history, {})
    assert "the full output is in .agentrt/outputs/grep-1.txt" in result.replaced["t1"]


def test_failing_to_save_does_not_stop_the_run(ws):
    (ws.root / ".agentrt").write_text("in the way")
    result = manager(ws, 5_000).assemble("SYS", "T", flat([turn(n) for n in range(1, 7)]), {})
    assert "run the tool again" in result.replaced["t1"] and result.fits


def test_scale_corrects_the_estimate(ws):
    history = flat([turn(n) for n in range(1, 5)])
    assert manager(ws, 8_000).assemble("SYS", "T", history, {}, scale=1.0).shrink is None
    assert manager(ws, 8_000).assemble("SYS", "T", history, {}, scale=2.0).shrink is not None


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        ([turn(1, pattern="a"), turn(2, pattern="b")], set()),
        ([turn(1, pattern="a"), turn(2, pattern="a"), turn(3, pattern="a")], {"t1", "t2"}),
        # A failed repeat does not replace the earlier result.
        ([turn(1, pattern="a"), turn(2, pattern="a", status="error")], set()),
        # A read is outdated once the same lines were shown again, whatever was asked for.
        ([turn(1, lines(10, 20), "read_file", path="f", start_line=10, end_line=20), turn(2, lines(1, 50), "read_file", path="f")], {"t1"}),
        ([turn(1, lines(1, 50), "read_file", path="f"), turn(2, lines(10, 20), "read_file", path="f", start_line=10)], set()),
        ([turn(1, lines(40, 60), "read_file", path="f", start_line=40), turn(2, lines(1, 50), "read_file", path="f")], set()),
        ([turn(1, lines(1, 5), "read_file", path="f"), turn(2, lines(1, 5), "read_file", path="g")], set()),
    ],
)
def test_superseded_outputs(turns, expected):
    assert superseded_ids(flat(turns)) == expected


@pytest.mark.parametrize(
    "settings", [{"max_tokens": 0}, {"reply_share": 1}, {"shrink_to": 0.9, "shrink_at": 0.8}, {"keep_turns": 0}]
)
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        ContextConfig(**settings)


class CountingModel(ScriptedChatModel):
    """Counts prompt tokens in its own way, as a provider does, and reports them."""

    counts: list[int] = []

    def _generate(self, messages, *args, **kwargs):
        result = super()._generate(messages, *args, **kwargs)
        text = "".join(str(m.content) + str(getattr(m, "tool_calls", "")) for m in messages)
        self.counts.append(len(text.encode()) * 10 // 25 + 1_000)  # 2.5 bytes per token plus tool definitions
        result.generations[0].message.usage_metadata = {
            "input_tokens": self.counts[-1], "output_tokens": 1, "total_tokens": self.counts[-1] + 1,
        }
        return result


async def run_agent(ws, replies, context: ContextConfig | None):
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    model = CountingModel(replies=replies, counts=[], prompts=[])
    manager_ = ContextManager(context, ws, tools.schemas()) if context else None
    graph = build_graph(model, tools, "SYSTEM", max_steps=60, context=manager_)
    logs: list[str] = []
    return model, await _stream(graph, "t", 60, "m", None, None, logs.append), logs


async def test_long_run_never_exceeds_the_budget(ws):
    for n in range(40):
        (ws.root / f"f{n}.py").write_text(f"value_{n} = 1\n" * 900)
    replies = [tool_call("read_file", f"c{n}", path=f"f{n}.py") for n in range(40)] + [AIMessage("done")]
    context = ContextConfig()

    model, result, logs = await run_agent(ws, replies, context)
    assert result.status == RunStatus.DONE and result.steps == 40
    assert max(model.counts) == result.largest_prompt <= context.prompt_limit
    assert 2 <= len(result.context_shrinks) <= 10  # in batches, not on every turn
    assert any(line.startswith("[context] about") for line in logs)

    model, result, _ = await run_agent(ws, replies, None)
    assert max(model.counts) > 2 * context.prompt_limit and result.context_shrinks == []


async def test_run_ends_cleanly_when_nothing_can_be_shrunk(ws):
    model, result, _ = await run_agent(ws, [AIMessage("never asked")], ContextConfig(max_tokens=50))
    assert result.status == RunStatus.CONTEXT_LIMIT
    assert model.prompts == []
