from __future__ import annotations

import shutil
import sys
import time

import pytest

from agentrt.sandbox import HostRunner
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from conftest import tool_call


@pytest.fixture
def use(buggy_repo):
    """Call one built-in tool the way the graph does; returns (message, trace)."""
    ws = Workspace(buggy_repo)
    executor = ToolExecutor(make_basic_tools(ws, HostRunner(ws.root), command_timeout=3), ws)

    async def call(name, **args):
        [message], [trace] = await executor.execute(tool_call(name, "c1", **args))
        return message, trace

    return call


async def test_read_file_numbers_lines(use):
    message, _ = await use("read_file", path="calc.py", start_line=1, end_line=2)
    lines = message.content.splitlines()
    assert lines[0].strip().startswith("1\tdef average") and len(lines) == 2


async def test_long_file_is_read_in_pages(use, buggy_repo):
    (buggy_repo / "big.txt").write_text("\n".join(f"row {i}" for i in range(1, 5001)))
    message, trace = await use("read_file", path="big.txt")
    assert trace.offloaded_to is None
    next_line = int(message.content.rsplit("start_line=", 1)[1].rstrip("]"))
    message, _ = await use("read_file", path="big.txt", start_line=next_line)
    assert message.content.splitlines()[0].endswith(f"\trow {next_line}")


@pytest.mark.parametrize("name", ["read_file", "list_dir", "grep"])
async def test_path_escape_is_rejected(use, name):
    args = {"path": "../../etc"} | ({"pattern": "x"} if name == "grep" else {})
    message, trace = await use(name, **args)
    assert trace.status == "rejected" and "escapes the workspace" in message.content


async def test_list_dir(use, buggy_repo):
    (buggy_repo / "pkg").mkdir()
    (buggy_repo / ".git").mkdir()
    message, _ = await use("list_dir")
    assert message.content.splitlines() == ["pkg/", "calc.py", "test_calc.py"]


@pytest.mark.parametrize("git_available", [True, False])
async def test_grep_gives_the_same_answer_with_and_without_git(use, buggy_repo, monkeypatch, git_available):
    (buggy_repo / "node_modules").mkdir()
    (buggy_repo / "node_modules" / "dep.js").write_text("average")
    (buggy_repo / "中文.py").write_text("average = 1\n", encoding="utf-8")
    (buggy_repo / "data.bin").write_bytes(b"\0average")
    if not git_available:
        real = shutil.which
        monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name == "git" else real(name, *a, **k))

    message, trace = await use("grep", pattern=r"^(def )?average\b")
    assert trace.fallback_used is not git_available
    assert sorted(message.content.splitlines()) == [
        "calc.py:1:def average(numbers: list[float]) -> float:",
        "中文.py:1:average = 1",
    ]
    message, _ = await use("grep", pattern="average", path="node_modules")
    assert message.content == "node_modules/dep.js:1:average"
    message, trace = await use("grep", pattern="nothing_like_this")
    assert (message.content, trace.status) == ("(no matches)", "success")
    message, trace = await use("grep", pattern="(")
    assert trace.status == "rejected" and "invalid regular expression" in message.content


async def test_edit_requires_unique_match(use, buggy_repo):
    message, trace = await use("edit_file", path="calc.py", old_str="nope", new_str="x")
    assert trace.status == "rejected" and "found 0" in message.content
    message, _ = await use("edit_file", path="calc.py", old_str="numbers", new_str="x")
    assert "found 4" in message.content
    message, _ = await use("edit_file", path="calc.py", old_str="(len(numbers) + 1)", new_str="len(numbers)")
    assert message.content == "edited calc.py"
    assert "/ len(numbers)" in (buggy_repo / "calc.py").read_text()


async def test_git_directory_cannot_be_edited(use, buggy_repo):
    (buggy_repo / ".git").mkdir()
    (buggy_repo / ".git" / "config").write_text("[core]\n")
    message, trace = await use("edit_file", path=".git/config", old_str="[core]", new_str="[core]\n\tfsmonitor = x")
    assert trace.status == "rejected" and "read-only" in message.content


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
async def test_edit_keeps_line_endings(use, buggy_repo, newline):
    file = buggy_repo / "a.txt"
    file.write_bytes(newline.join([b"one", b"two", b"three", b""]))
    await use("edit_file", path="a.txt", old_str="one\ntwo", new_str="1\n2")
    assert file.read_bytes() == newline.join([b"1", b"2", b"three", b""])


async def test_run_command_reports_exit_code(use):
    message, _ = await use("run_command", command=f'"{sys.executable}" -c "print(42)"')
    assert message.content.splitlines() == ["exit_code: 0", "42"]


async def test_run_command_does_not_expose_the_api_key(use, monkeypatch):
    monkeypatch.setenv("AGENTRT_API_KEY", "dummy-value")
    code = "import os; print([k for k in os.environ if k.startswith('AGENTRT_')])"
    message, _ = await use("run_command", command=f'"{sys.executable}" -c "{code}"')
    assert message.content.splitlines() == ["exit_code: 0", "[]"]


async def test_run_command_timeout_kills_the_whole_process_tree(use, buggy_repo):
    code = "import time; time.sleep(5); open('late.txt', 'w').close()"
    start = time.perf_counter()
    message, trace = await use("run_command", command=f'"{sys.executable}" -c "{code}"')
    assert trace.status == "timeout" and "timed out after 3s" in message.content
    assert time.perf_counter() - start < 4.9
    time.sleep(max(0, 6 - (time.perf_counter() - start)))
    assert not (buggy_repo / "late.txt").exists()  # the child would have written it by now
