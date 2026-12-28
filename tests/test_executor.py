from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest
from langchain_core.messages import AIMessage

from agentrt.sandbox import HostRunner
from agentrt.tools import (
    RetryPolicy,
    Risk,
    ToolArgs,
    ToolError,
    ToolExecutor,
    ToolRegistry,
    ToolUnavailable,
    Workspace,
    make_basic_tools,
)
from agentrt.tools.executor import MAX_OUTPUT_BYTES
from conftest import tool_call

FAST_RETRY = RetryPolicy(max_attempts=3, base_delay=0)


class NoArgs(ToolArgs):
    pass


def calls(*items: tuple[str, dict]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(items)]
    )


class Harness:
    """Registers small async functions as tools and runs them through an executor."""

    def __init__(self, root):
        self.registry = ToolRegistry()
        self.workspace = Workspace(root)

    def add(self, fn, name="probe", idempotent=True, risk=Risk.READ_ONLY, **options):
        fn.__doc__ = "Test tool."
        self.registry.tool(args=NoArgs, name=name, idempotent=idempotent, risk=risk, **options)(fn)

    async def run(self, *names):
        executor = ToolExecutor(self.registry, self.workspace, caller="tester")
        return await executor.execute(calls(*((n, {}) for n in names or ("probe",))))


@pytest.fixture
def harness(tmp_path):
    return Harness(tmp_path)


# --- validation ---------------------------------------------------------------

INVALID = [
    ("read_file", {}, "path"),
    ("read_file", {"path": None}, "path"),
    ("read_file", {"path": 123}, "path"),
    ("read_file", {"path": ""}, "path"),
    ("read_file", {"path": "calc.py", "start_line": 0}, "start_line"),
    ("read_file", {"path": "calc.py", "start_line": "abc"}, "start_line"),
    ("read_file", {"path": "calc.py", "start_line": 5, "end_line": 2}, "end_line"),
    ("read_file", {"path": "calc.py", "encoding": "utf-8"}, "encoding"),
    ("edit_file", {"path": "calc.py", "old_str": "return 0.0"}, "new_str"),
    ("edit_file", {"path": "calc.py", "old_str": "", "new_str": "x"}, "old_str"),
    ("run_command", {"command": "   "}, "command"),
    ("run_command", {"command": ["echo", "hi"]}, "command"),
]


@pytest.mark.parametrize(("name", "args", "field"), INVALID)
async def test_invalid_arguments_name_the_field(buggy_repo, name, args, field):
    ws = Workspace(buggy_repo)
    [message], [trace] = await ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws).execute(calls((name, args)))
    assert trace.status == "invalid_args" and message.status == "error"
    assert field in message.content and "the tool was not run" in message.content


async def test_tool_does_not_run_on_invalid_arguments(harness):
    ran = []

    async def probe():
        ran.append(1)
        return "ok"

    harness.add(probe)
    executor = ToolExecutor(harness.registry, harness.workspace)
    _, [trace] = await executor.execute(calls(("probe", {"unexpected": 1})))
    assert trace.status == "invalid_args" and ran == []


async def test_malformed_json_arguments_get_a_reply(harness):
    bad = {"name": "probe", "args": '{"path": ', "id": "c9", "error": None, "type": "invalid_tool_call"}
    executor = ToolExecutor(harness.registry, harness.workspace)
    [message], [trace] = await executor.execute(AIMessage(content="", invalid_tool_calls=[bad]))
    assert message.tool_call_id == "c9" and "not valid JSON" in message.content
    assert trace.status == "invalid_args"


# --- concurrency --------------------------------------------------------------


async def test_read_only_calls_run_concurrently_in_call_order(harness):
    def make(name, delay):
        async def tool():
            await asyncio.sleep(delay)
            return name

        return tool

    for name, delay in (("slow", 0.6), ("mid", 0.4), ("fast", 0.2)):
        harness.add(make(name, delay), name=name)

    start = time.perf_counter()
    messages, _ = await harness.run("slow", "mid", "fast")
    elapsed = time.perf_counter() - start
    assert [m.content for m in messages] == ["slow", "mid", "fast"]
    assert elapsed < 1.0  # sequential would take 1.2s


async def test_writes_are_barriers_between_reads(harness):
    log = []

    def make(name):
        async def tool():
            log.append(f"{name}+")
            await asyncio.sleep(0.02)
            log.append(f"{name}-")
            return name

        return tool

    harness.add(make("r1"), name="r1")
    harness.add(make("r2"), name="r2")
    harness.add(make("w"), name="w", risk=Risk.WRITE, idempotent=False)
    harness.add(make("r3"), name="r3")
    await harness.run("r1", "r2", "w", "r3")
    assert set(log[:2]) == {"r1+", "r2+"}
    assert log[4:] == ["w+", "w-", "r3+", "r3-"]


# --- timeouts, retries, fallbacks ---------------------------------------------


async def test_idempotent_tool_is_retried_until_it_succeeds(harness):
    attempts = []

    async def probe():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("flaky")
        return "ok"

    harness.add(probe, retry=FAST_RETRY)
    [message], [trace] = await harness.run()
    assert (message.content, trace.status, trace.retries) == ("ok", "success", 2)


async def test_timeouts_are_retried_then_reported(harness):
    attempts = []

    async def probe():
        attempts.append(1)
        await asyncio.sleep(10)

    harness.add(probe, retry=FAST_RETRY, timeout=0.05)
    [message], [trace] = await harness.run()
    assert (len(attempts), trace.status, trace.retries) == (3, "timeout", 2)
    assert message.status == "error" and "timed out after 0.05s" in message.content


@pytest.mark.parametrize("failure", ["error", "timeout"])
async def test_non_idempotent_tool_is_never_retried(harness, failure):
    attempts = []

    async def probe():
        attempts.append(1)
        if failure == "timeout":
            await asyncio.sleep(10)
        raise ConnectionError("flaky")

    harness.add(probe, idempotent=False, risk=Risk.WRITE, timeout=0.05)
    [message], [trace] = await harness.run()
    assert (len(attempts), trace.status, trace.retries) == (1, failure, 0)
    assert ("partly taken effect" in message.content) is (failure == "timeout")


async def test_rejected_requests_are_not_retried(harness):
    attempts = []

    async def probe():
        attempts.append(1)
        raise ToolError("no such thing")

    harness.add(probe, retry=FAST_RETRY)
    [message], [trace] = await harness.run()
    assert (len(attempts), trace.status) == (1, "rejected")
    assert "no such thing" in message.content


def test_backoff_doubles_up_to_the_cap():
    policy = RetryPolicy(max_attempts=5, base_delay=0.5, max_delay=3)
    assert [policy.delay(n) for n in (1, 2, 3, 4)] == [0.5, 1, 2, 3]


async def test_fallback_runs_after_retries_are_used_up(harness):
    async def probe():
        raise ConnectionError("down")

    async def backup():
        return "from backup"

    harness.add(probe, retry=FAST_RETRY, fallback=backup)
    [message], [trace] = await harness.run()
    assert (message.content, message.status) == ("from backup", "success")
    assert (trace.retries, trace.fallback_used) == (2, True)


async def test_unavailable_tool_skips_retries(harness):
    attempts = []

    async def probe():
        attempts.append(1)
        raise ToolUnavailable("not installed")

    async def backup():
        return "from backup"

    harness.add(probe, retry=FAST_RETRY, fallback=backup)
    _, [trace] = await harness.run()
    assert (len(attempts), trace.status, trace.fallback_used) == (1, "success", True)


async def test_both_implementations_failing_is_reported(harness):
    async def probe():
        raise ToolUnavailable("not installed")

    async def backup():
        raise OSError("disk gone")

    harness.add(probe, fallback=backup)
    [message], [trace] = await harness.run()
    assert trace.status == "error" and trace.fallback_used
    assert "not installed" in message.content and "disk gone" in message.content


# --- large output and tracing ---------------------------------------------------


async def test_large_output_is_saved_and_previewed(harness):
    full = "HEAD" + "x" * 50_000 + "TAIL"

    async def probe():
        return full

    harness.add(probe)
    [message], [trace] = await harness.run()
    assert len(message.content.encode()) < MAX_OUTPUT_BYTES
    assert message.content.startswith("HEAD") and message.content.endswith("TAIL")
    assert trace.offloaded_to in message.content
    assert trace.output_bytes == len(full)
    assert (harness.workspace.root / trace.offloaded_to).read_text(encoding="utf-8") == full


async def test_threshold_counts_bytes_not_characters(harness):
    async def probe():
        return "字" * 8_000  # 24,000 bytes

    harness.add(probe)
    [message], [trace] = await harness.run()
    assert trace.offloaded_to and len(message.content.encode()) < MAX_OUTPUT_BYTES


async def test_saved_output_stays_out_of_git(harness):
    async def probe():
        return "x" * 50_000

    harness.add(probe)
    root = harness.workspace.root
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    await harness.run()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True)
    assert status.stdout == ""


async def test_every_call_is_traced(harness):
    async def probe():
        return "ok"

    harness.add(probe)
    messages, traces = await harness.run("probe", "missing")
    assert [t.call_id for t in traces] == [m.tool_call_id for m in messages] == ["c0", "c1"]
    assert [t.status for t in traces] == ["success", "unknown_tool"]
    record = json.loads(traces[0].to_json())
    assert record["tool"] == "probe" and record["caller"] == "tester" and record["args_summary"] == "{}"
    assert record["duration_s"] >= 0 and record["started_at"].endswith("+00:00")


async def test_long_arguments_are_summarised(buggy_repo):
    ws = Workspace(buggy_repo)
    _, [trace] = await ToolExecutor(make_basic_tools(ws, HostRunner(ws.root)), ws).execute(tool_call("read_file", "c1", path="p" * 5_000))
    assert len(trace.args_summary) < 250
