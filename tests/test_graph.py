from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentrt.cli import _stream
from agentrt.runtime import RunStatus, build_graph
from agentrt.sandbox import HostRunner
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from conftest import ScriptedChatModel, tool_call

PYTEST = f'"{sys.executable}" -m pytest -q -p no:cacheprovider'


async def run(model, repo, max_steps=10):
    ws = Workspace(repo)
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    graph = build_graph(model, tools, "SYSTEM", max_steps=max_steps)
    return await graph.ainvoke({"task": "fix average", "messages": [], "step": 0})


async def test_agent_fixes_bug_end_to_end(buggy_repo):
    model = ScriptedChatModel(
        replies=[
            tool_call("read_file", "c1", path="calc.py"),
            tool_call("edit_file", "c2", path="calc.py", old_str="(len(numbers) + 1)", new_str="len(numbers)"),
            tool_call("run_command", "c3", command=PYTEST),
            AIMessage(content="Fixed the off-by-one denominator in average()."),
        ]
    )
    state = await run(model, buggy_repo)

    assert state["status"] == RunStatus.DONE
    assert state["step"] == 3
    tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in tool_results] == ["success"] * 3
    assert tool_results[-1].content.startswith("exit_code: 0")
    assert [t.tool for t in state["tool_traces"]] == ["read_file", "edit_file", "run_command"]


async def test_context_order_is_system_task_history(buggy_repo):
    model = ScriptedChatModel(replies=[tool_call("read_file", "c1", path="calc.py"), AIMessage(content="ok")])
    await run(model, buggy_repo)

    second_prompt = model.prompts[1]
    assert isinstance(second_prompt[0], SystemMessage) and second_prompt[0].content == "SYSTEM"
    assert isinstance(second_prompt[1], HumanMessage) and "fix average" in second_prompt[1].content
    assert isinstance(second_prompt[2], AIMessage)
    assert isinstance(second_prompt[3], ToolMessage)


async def test_tool_errors_are_returned_to_the_model(buggy_repo):
    model = ScriptedChatModel(
        replies=[
            tool_call("read_file", "c1", path="../outside.txt"),
            tool_call("no_such_tool", "c2"),
            AIMessage(content="giving up"),
        ]
    )
    state = await run(model, buggy_repo)

    errors = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in errors] == ["error", "error"]
    assert "escapes the workspace" in errors[0].content
    assert "unknown tool" in errors[1].content
    assert state["status"] == RunStatus.DONE


async def test_step_limit_stops_the_loop(buggy_repo):
    model = ScriptedChatModel(replies=[tool_call("read_file", "c1", path="calc.py")])  # loops forever
    state = await run(model, buggy_repo, max_steps=3)

    assert state["status"] == RunStatus.STEP_LIMIT
    assert state["step"] == 3


async def test_malformed_tool_call_does_not_end_the_run(buggy_repo):
    bad = {"name": "read_file", "args": '{"path": ', "id": "c1", "error": None, "type": "invalid_tool_call"}
    model = ScriptedChatModel(
        replies=[
            AIMessage(content="", invalid_tool_calls=[bad]),
            tool_call("read_file", "c2", path="calc.py"),
            AIMessage(content="done"),
        ]
    )
    state = await run(model, buggy_repo)

    assert [t.status for t in state["tool_traces"]] == ["invalid_args", "success"]
    assert state["status"] == RunStatus.DONE


async def test_run_result_lists_the_backends_that_answered(buggy_repo):
    replies = [tool_call("read_file", "c1", path="calc.py"), tool_call("read_file", "c2", path="calc.py"), AIMessage("ok")]
    for reply, fingerprint in zip(replies, ["fp-b", "fp-a", "fp-b"]):
        reply.response_metadata["system_fingerprint"] = fingerprint
    ws = Workspace(buggy_repo)
    tools = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws)
    graph = build_graph(ScriptedChatModel(replies=replies), tools, "SYSTEM")

    result = await _stream(graph, "t", 10, "m", None, None, log=lambda text: None)
    assert result.fingerprints == ["fp-a", "fp-b"]
