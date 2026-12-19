from __future__ import annotations

import sys

import pytest

from agentrt.tools import Workspace, WorkspaceError, make_basic_tools


@pytest.fixture
def tools(buggy_repo):
    return {t.name: t for t in make_basic_tools(Workspace(buggy_repo), command_timeout=5)}


async def test_read_file_numbers_lines(tools):
    out = await tools["read_file"].ainvoke({"path": "calc.py", "start_line": 1, "end_line": 2})
    assert out.splitlines()[0].strip().startswith("1\tdef average")
    assert len(out.splitlines()) == 2


async def test_path_escape_is_rejected(tools):
    with pytest.raises(WorkspaceError, match="escapes the workspace"):
        await tools["read_file"].ainvoke({"path": "../../etc/passwd"})


async def test_edit_requires_unique_match(tools, buggy_repo):
    with pytest.raises(WorkspaceError, match="found 0"):
        await tools["edit_file"].ainvoke({"path": "calc.py", "old_str": "nope", "new_str": "x"})
    with pytest.raises(WorkspaceError, match=r"found [2-9]"):
        await tools["edit_file"].ainvoke({"path": "calc.py", "old_str": "numbers", "new_str": "x"})
    out = await tools["edit_file"].ainvoke(
        {"path": "calc.py", "old_str": "(len(numbers) + 1)", "new_str": "len(numbers)"}
    )
    assert out == "edited calc.py"
    assert "/ len(numbers)" in (buggy_repo / "calc.py").read_text()


async def test_run_command_reports_exit_code(tools):
    out = await tools["run_command"].ainvoke({"command": f'"{sys.executable}" -c "print(42)"'})
    assert out.splitlines() == ["exit_code: 0", "42"]


async def test_run_command_times_out(tools):
    out = await tools["run_command"].ainvoke(
        {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"'}
    )
    assert out.startswith("exit_code: timeout")
