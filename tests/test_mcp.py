from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from agentrt.sandbox import HostRunner
from agentrt.tools import (
    McpConfig,
    McpError,
    McpServerConfig,
    ToolExecutor,
    ToolRegistry,
    Workspace,
    connect_mcp_servers,
    make_basic_tools,
)
from conftest import tool_call

SERVER = str(Path(__file__).with_name("mcp_test_server.py"))


def server(**options) -> McpServerConfig:
    return McpServerConfig(command=sys.executable, args=[SERVER], **options)


@asynccontextmanager
async def connected(root, **servers):
    """Yields (registry, call) where call runs one tool the way the graph does."""
    registry = ToolRegistry()
    async with connect_mcp_servers(registry, servers, root):
        executor = ToolExecutor(registry, Workspace(root), caller="tester")

        async def call(name, /, **args):
            [message], [trace] = await executor.execute(tool_call(name, "c1", **args))
            return message, trace

        yield registry, call


async def test_mcp_tools_pass_through_every_registry_check(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTRT_API_KEY", "dummy-value")
    async with connected(tmp_path, demo=server(timeout=3)) as (_, call):
        message, trace = await call("demo_add", a=2, b=3)
        assert (message.content, message.status) == ("5", "success")
        assert (trace.tool, trace.caller, trace.status) == ("demo_add", "tester", "success")

        # validation happens before the server is contacted
        message, trace = await call("demo_add", a="two", c=1)
        assert trace.status == "invalid_args"
        assert "- a: 'two' is not of type 'integer'" in message.content
        assert "'b' is a required property" in message.content and "'c'" in message.content

        message, trace = await call("demo_fail")
        assert trace.status == "rejected" and "no such record" in message.content

        _, trace = await call("demo_big")
        assert (tmp_path / trace.offloaded_to).read_text() == "x" * 50_000

        message, _ = await call("demo_picture")
        assert message.content == "[image content omitted]"

        message, _ = await call("demo_echo", runtime="kept")
        assert message.content == "kept"

        message, _ = await call("demo_env", name="AGENTRT_API_KEY")
        assert message.content == "(unset)"

        # one session for the whole run, and a name the model API accepts
        assert [(await call("demo_counter_next"))[0].content for _ in range(2)] == ["1", "2"]

        message, trace = await call("demo_slow")
        assert trace.status == "timeout" and "timed out after 3s" in message.content
        assert (await call("demo_add", a=1, b=1))[0].content == "2"  # session survives a timeout


async def test_server_crash_is_reported_and_does_not_end_the_run(tmp_path):
    async with connected(tmp_path, demo=server(timeout=5)) as (_, call):
        _, trace = await call("demo_crash")
        assert trace.status in ("error", "timeout")
        message, trace = await call("demo_add", a=1, b=1)
        assert message.status == "error" and trace.status in ("error", "timeout")


async def test_remote_server_over_http(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([sys.executable, SERVER, str(port)], stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                assert process.poll() is None and time.monotonic() < deadline, "test server did not start"
                time.sleep(0.05)
        async with connected(tmp_path, web=McpServerConfig(url=f"http://127.0.0.1:{port}/mcp")) as (_, call):
            assert (await call("web_add", a=2, b=3))[0].content == "5"
    finally:
        process.kill()
        process.wait()


async def test_annotations_count_only_for_trusted_servers(tmp_path):
    names = ["add", "echo", "fail"]
    servers = {"plain": server(tools=names), "trusted": server(tools=names, trust_annotations=True, roles=["main"])}
    async with connected(tmp_path, **servers) as (registry, _):
        found = {n: (str(s.risk), s.idempotent, s.retry.max_attempts) for n, s in registry.for_role("main").items()}
        assert found == {
            "plain_add": ("dangerous", False, 1),
            "plain_echo": ("dangerous", False, 1),
            "plain_fail": ("dangerous", False, 1),
            "trusted_add": ("read_only", True, 3),
            "trusted_echo": ("write", True, 3),
            "trusted_fail": ("dangerous", False, 1),
        }
        assert set(registry.for_role("explorer")) == {"plain_add", "plain_echo", "plain_fail"}


async def test_startup_failures_name_the_server(tmp_path):
    with pytest.raises(McpError, match="'gone': could not connect"):
        async with connected(tmp_path, demo=server(), gone=McpServerConfig(command="no-such-command-here")):
            pass
    with pytest.raises(McpError, match="'demo' has no tool named subtract"):
        async with connected(tmp_path, demo=server(tools=["add", "subtract"])):
            pass


async def test_errors_inside_the_block_are_not_wrapped(tmp_path):
    with pytest.raises(KeyError, match="from the run"):
        async with connected(tmp_path, demo=server()):
            raise KeyError("from the run")


async def test_real_external_server_next_to_built_in_tools(buggy_repo):
    """mcp-server-git, the reference git server, started from a config file."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "initial import"]):
        subprocess.run([*git, *args], cwd=buggy_repo, check=True, capture_output=True)
    config = {
        "command": sys.executable,
        "args": ["-P", "-m", "mcp_server_git", "--repository", "${WORKSPACE}"],
        "cwd": "${WORKSPACE}",
        "tools": ["git_log", "git_status", "git_commit"],
        "trustAnnotations": True,
    }
    file = buggy_repo.parent / "mcp.json"
    file.write_text(json.dumps({"mcpServers": {"git": config}}))

    ws = Workspace(buggy_repo)
    registry = make_basic_tools(ws, HostRunner(ws.root))
    async with connect_mcp_servers(registry, McpConfig.load(file).mcp_servers, ws.root):
        executor = ToolExecutor(registry, ws)
        names = [s["function"]["name"] for s in executor.schemas()]
        assert "read_file" in names and "git_git_log" in names
        [message], [trace] = await executor.execute(tool_call("git_git_log", "c1", repo_path="."))
        assert trace.status == "success" and "initial import" in message.content
        _, [trace] = await executor.execute(tool_call("git_git_log", "c2"))
        assert trace.status == "invalid_args"
        risks = {n: str(s.risk) for n, s in registry.for_role("main").items() if n.startswith("git_")}
        assert risks == {"git_git_log": "read_only", "git_git_status": "read_only", "git_git_commit": "write"}


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ({}, "command .* or url"),
        ({"command": "x", "url": "https://example.invalid"}, "command .* or url"),
        ({"command": "x", "trustAnotations": True}, "trustAnotations"),
        ({"command": "x", "type": "http"}, "does not fit"),
        ({"command": "x", "timeout": 0}, "timeout"),
    ],
)
def test_bad_config_is_explained(tmp_path, entry, problem):
    file = tmp_path / "mcp.json"
    file.write_text(json.dumps({"mcpServers": {"demo": entry}}))
    with pytest.raises(McpError, match=problem):
        McpConfig.load(file)


async def test_missing_variable_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_TOKEN", raising=False)
    remote = McpServerConfig(url="https://example.invalid/mcp", headers={"Authorization": "Bearer ${DEMO_TOKEN}"})
    with pytest.raises(McpError, match="DEMO_TOKEN is not set"):
        async with connected(tmp_path, remote=remote):
            pass
