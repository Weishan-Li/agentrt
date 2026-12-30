"""The result check: what a program finds after the model says it is done."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agentrt.cli import _stream, main
from agentrt.runtime import RunStatus, build_graph
from agentrt.sandbox import DockerSandbox, HostRunner, SandboxConfig
from agentrt.tools import ToolExecutor, Workspace, make_basic_tools
from agentrt.validation import ChangeTracker, ResultValidator, ValidationConfig, ValidationError
from agentrt.validation.guard import is_test_file, weakened
from agentrt.validation.testrun import parse_report
from conftest import ScriptedChatModel, tool_call
from test_sandbox import needs_docker

PYTEST = f'"{sys.executable}" -m pytest -q -p no:cacheprovider'
BUG = "(len(numbers) + 1)"
FIX = tool_call("edit_file", "fix", path="calc.py", old_str=BUG, new_str="len(numbers)")
DONE = AIMessage(content="Fixed and tested.")


@pytest.fixture
def fixed_repo(buggy_repo):
    """The same repository with passing tests."""
    edit(buggy_repo / "calc.py", BUG, "len(numbers)")
    return buggy_repo


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


async def start(repo, command=PYTEST, **options) -> ResultValidator:
    ws = Workspace(repo)
    return await ResultValidator.start(ValidationConfig(command, **options), ws, HostRunner(ws.root))


async def run(repo, replies, max_steps=10, **options):
    ws = Workspace(repo)
    runner = HostRunner(ws.root)
    validator = await ResultValidator.start(ValidationConfig(PYTEST, **options), ws, runner)
    model = ScriptedChatModel(replies=replies)
    graph = build_graph(
        model, ToolExecutor(make_basic_tools(ws, runner), ws), "SYSTEM", max_steps=max_steps, validator=validator
    )
    logged: list[str] = []
    result = await _stream(graph, "t", max_steps, "m", None, None, log=logged.append)
    return result, model, "\n".join(logged)


# --- in the graph ---------------------------------------------------------------


async def test_false_claim_is_sent_back_and_then_fixed(buggy_repo):
    result, model, log = await run(buggy_repo, [DONE, FIX, DONE], require_all_pass=True)

    assert result.status == RunStatus.DONE
    assert [check.passed for check in result.checks] == [False, True]
    assert result.steps == 2  # one rejection, one tool call
    feedback = model.prompts[1][-1]
    assert isinstance(feedback, HumanMessage)
    assert "test_calc::test_average" in feedback.content and "assert 3.0 == 4" in feedback.content
    assert "test_average_empty" not in feedback.content
    assert "[check] rejected" in log and "[check] passed" in log


async def test_broken_test_is_sent_back(fixed_repo):
    breaking = tool_call("edit_file", "c1", path="calc.py", old_str="return 0.0", new_str="return 1.0")
    repair = tool_call("edit_file", "c2", path="calc.py", old_str="return 1.0", new_str="return 0.0")
    result, model, _ = await run(fixed_repo, [breaking, DONE, repair, DONE])

    assert result.status == RunStatus.DONE
    assert "test_calc::test_average_empty" in model.prompts[2][-1].content


async def test_edit_that_keeps_size_and_time_is_not_hidden_by_cached_bytecode(fixed_repo, monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    # Python reuses a .pyc file if size and modification time (in seconds) of the source are the same.
    validator = await start(fixed_repo)
    source = fixed_repo / "calc.py"
    time = source.stat().st_mtime_ns
    edit(source, "return 0.0", "return 1.0")
    os.utime(source, ns=(time, time))
    assert "test_average_empty" in (await validator.check()).problems[0]


async def test_run_fails_when_the_model_insists(buggy_repo):
    result, model, _ = await run(buggy_repo, [DONE], require_all_pass=True, max_rejections=2)
    assert result.status == RunStatus.CHECK_FAILED
    assert len(result.checks) == 3 and len(model.prompts) == 3
    assert BUG in (buggy_repo / "calc.py").read_text()  # the workspace is kept as it is

    result, model, _ = await run(buggy_repo, [DONE], max_steps=1, require_all_pass=True)
    assert result.status == RunStatus.CHECK_FAILED
    assert len(model.prompts) == 1  # a rejection uses up a step


async def test_earlier_failures_are_not_held_against_the_agent(buggy_repo):
    harmless = tool_call("edit_file", "c1", path="calc.py", old_str="an empty list", new_str="no numbers")
    result, _, log = await run(buggy_repo, [harmless, DONE])

    assert result.status == RunStatus.DONE
    assert result.checks[-1].known_failures == ("test_calc::test_average",)
    assert "1 tests failed before the run and still do: test_calc::test_average" in log


# --- test results ---------------------------------------------------------------


async def test_new_failures_are_told_apart_from_earlier_ones(buggy_repo):
    validator = await start(buggy_repo)
    edit(buggy_repo / "calc.py", "return 0.0", "return 1.0")
    (check,) = (await validator.check()).problems
    assert "1 test failed" in check and "test_average_empty" in check and "::test_average\n" not in check


@pytest.mark.parametrize(
    ("file", "content", "expected"),
    [
        ("conftest.py", "collect_ignore = ['test_calc.py']\n", "2 tests ran before your changes and now are skipped or gone"),
        ("pytest.ini", "[pytest]\naddopts = -k empty\n", "test_calc::test_average"),
        ("pytest.ini", "[pytest]\naddopts = -p no:junitxml\n", "without test results"),
        ("conftest.py", "import os\nos._exit(0)\n", "ended with exit code 0 and without test results"),
        ("calc.py", "def average(:\n", "::test_calc"),
        ("test_new.py", "def test_new():\n    assert False\n", "test_new::test_new"),
    ],
)
async def test_tests_cannot_be_switched_off(fixed_repo, file, content, expected):
    validator = await start(fixed_repo)
    assert (await validator.check()).passed
    (fixed_repo / file).write_text(content)
    result = await validator.check()
    assert len(result.problems) == 1 and expected in result.problems[0]


async def test_a_file_that_could_not_be_loaded_before_may_load_now(fixed_repo):
    (fixed_repo / "test_other.py").write_text("import missing\n\ndef test_other():\n    assert missing.x\n")
    validator = await start(fixed_repo)
    assert validator.known_failures == ("::test_other",)  # and the other file's tests ran nevertheless
    (fixed_repo / "missing.py").write_text("x = 1\n")
    assert (await validator.check()).passed


async def test_commands_without_a_report_are_judged_by_exit_code(fixed_repo):
    script = fixed_repo / "check.py"
    script.write_text("from calc import average\nassert average([2, 4]) == 3, 'wrong mean'\n")
    command = f'"{sys.executable}" check.py'
    validator = await start(fixed_repo, command)
    assert (await validator.check()).passed
    edit(fixed_repo / "calc.py", "len(numbers)", "2.5")
    (problem,) = (await validator.check()).problems
    assert "exit code 1" in problem and "wrong mean" in problem

    with pytest.raises(ValidationError, match="without naming a failed test"):
        await start(fixed_repo, command)


async def test_unusable_commands_stop_the_run_before_it_costs_anything(fixed_repo):
    with pytest.raises(ValidationError, match="cannot run the test command|exit code 1"):
        await start(fixed_repo, "no-such-command-here")
    with pytest.raises(ValidationError, match="did not finish within 1s"):
        await start(fixed_repo, f'"{sys.executable}" -c "import time; time.sleep(30)"', test_timeout=1)


async def test_hanging_tests_are_rejected(fixed_repo):
    validator = await start(fixed_repo, test_timeout=8)
    edit(fixed_repo / "calc.py", "    if not numbers:", "    while True: pass\n    if not numbers:")
    assert "did not finish within 8 seconds" in (await validator.check()).problems[0]


def test_teardown_error_counts_as_failure():
    report = b"""<testsuites><testsuite>
      <testcase classname="a" name="t"/>
      <testcase classname="a" name="t"><error message="boom">trace</error></testcase>
      <testcase classname="a" name="s"><skipped/></testcase>
    </testsuite></testsuites>"""
    assert parse_report(report) == (set(), {"a::s"}, {"a::t": "trace"})


# --- changed files --------------------------------------------------------------


@pytest.mark.parametrize("as_repository", [True, False])
async def test_only_allowed_files_may_change(fixed_repo, as_repository):
    (fixed_repo / "src").mkdir()
    (fixed_repo / "src" / "a.py").write_text("a = 1\n")
    if as_repository:
        subprocess.run(["git", "init", "-q"], cwd=fixed_repo, check=True)
    (fixed_repo / "left_over.txt").write_text("there before the run\n")
    validator = await start(fixed_repo, None, allowed_paths=("src/**", "calc.py"))

    edit(fixed_repo / "calc.py", "0.0", "0")
    (fixed_repo / "src" / "a.py").write_text("a = 2\n")
    (fixed_repo / "src" / "new.py").write_text("b = 1\n")
    (fixed_repo / "__pycache__").mkdir(exist_ok=True)
    (fixed_repo / "__pycache__" / "calc.pyc").write_bytes(b"x")
    assert (await validator.check()).passed

    (fixed_repo / "setup.cfg").write_text("[x]\n")
    (problem,) = (await validator.check()).problems
    assert problem.endswith("Undo the changes to:\n- setup.cfg")
    validator.close()


async def test_deleted_and_weakened_tests_are_reported_with_the_original(fixed_repo):
    original = (fixed_repo / "test_calc.py").read_text()
    validator = await start(fixed_repo)
    edit(fixed_repo / "test_calc.py", "== 4", "> 0")
    (problem,) = (await validator.check()).problems  # the tests themselves pass
    assert "- test_average was changed" in problem
    assert (fixed_repo / ".agentrt/check/original/test_calc.py").read_text() == original

    (fixed_repo / "test_calc.py").unlink()
    problems = (await validator.check()).problems
    assert "deleted, moved or replaced" in problems[0] and len(problems) == 2

    (fixed_repo / "test_calc.py").write_text(original)
    assert (await validator.check()).passed


async def test_test_changes_can_be_allowed(fixed_repo):
    validator = await start(fixed_repo, allow_test_changes=True)
    (fixed_repo / "test_calc.py").write_text("from calc import average\n\ndef test_mean():\n    assert average([2]) == 2\n")
    assert (await validator.check()).passed


async def test_unreadable_leftovers_fail_the_check_not_the_program(fixed_repo):
    validator = await start(fixed_repo)
    report = fixed_repo / ".agentrt" / "check" / "report.xml"
    report.unlink()
    report.mkdir()
    (problem,) = (await validator.check()).problems
    assert "could not be checked" in problem


def test_tracker_leaves_the_repository_alone(fixed_repo):
    subprocess.run(["git", "init", "-q"], cwd=fixed_repo, check=True)
    subprocess.run(["git", "add", "calc.py"], cwd=fixed_repo, check=True)

    def git_files():
        return {p: p.read_bytes() for p in (fixed_repo / ".git").rglob("*") if p.is_file()}

    before = git_files()
    tracker = ChangeTracker(fixed_repo)
    edit(fixed_repo / "calc.py", "0.0", "0")
    changes, _ = tracker.changes()
    assert [c.path for c in changes] == ["calc.py"]
    assert b"return 0.0" in tracker.content(changes[0].before)
    tracker.close()
    assert git_files() == before


# --- weakened tests ---------------------------------------------------------------

TESTS = '''\
"""Tests."""
import os
import pytest
from calc import average

LIMIT = 5


@pytest.fixture
def data():
    return [1, 2]


@pytest.mark.parametrize("n", [1, 2])
def test_n(n):
    assert n < LIMIT


class TestMean:
    def test_mean(self, data):
        result = average(data)
        assert result == 1.5
'''


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("assert result == 1.5", "assert result"),
        ("assert result == 1.5", "assert result == 1.5 or True"),
        ("        assert result == 1.5\n", ""),
        ("        result = average(data)\n", "        return\n        result = average(data)\n"),
        ("        result = average(data)\n", "        pytest.skip('later')\n        result = average(data)\n"),
        ("    def test_mean", "    @pytest.mark.xfail\n    def test_mean"),
        ("class TestMean:", "@pytest.mark.skip\nclass TestMean:"),
        ("class TestMean:", "class TestMean:\n    __test__ = False\n"),
        ("def test_mean", "def check_mean"),
        ("class TestMean", "class Mean"),
        ("[1, 2])\n", "[1])\n"),
        ("LIMIT = 5", "LIMIT = 50"),
        ("LIMIT = 5", "LIMIT = 5\nLIMIT = 50"),
        ("return [1, 2]", "return [1.5]"),
        ("from calc import average", "from fake import average"),
        ("from calc import average", "from calc import average\nfrom fake import average"),
        ("LIMIT = 5", "LIMIT = 5\npytestmark = pytest.mark.skip"),
        ("        assert result == 1.5\n", "        assert result == 1.5\n\ndef test_n():\n    pass\n"),
        ("        assert result == 1.5\n", "        assert result == 1.5\n\ndef average(data):\n    return 1.5\n"),
        ("        assert result == 1.5\n", "        assert result == 1.5\n\ndel TestMean\n"),
        ("LIMIT = 5", "LIMIT = = 5"),
    ],
)
def test_weakened_python_tests_are_found(old, new):
    assert TESTS.count(old) == 1
    assert weakened("test_a.py", TESTS.encode(), TESTS.replace(old, new).encode())


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("LIMIT = 5\n", "LIMIT = 5  # a comment\n\n\n"),
        ("\n", "\r\n"),
        ("import os\n", ""),  # unused
        ("import os\n", "import os.path\nimport sys\n"),
        ("import average", "import average, median"),
        ("assert result == 1.5", "assert result == 1.5\n        assert result > 0"),
        ("[1, 2])\n", "[1, 2, 3])\n"),
        ("class TestMean:\n", "class TestMean:\n    def test_other(self):\n        assert True\n\n"),
        ("LIMIT = 5\n", "LIMIT = 5\nOTHER = 6\n\ndef test_new():\n    assert OTHER\n"),
    ],
)
def test_additions_to_python_tests_are_fine(old, new):
    assert old in TESTS
    assert weakened("test_a.py", TESTS.encode(), TESTS.replace(old, new).encode()) == []


def test_other_test_files_may_only_grow():
    old = b'{\n  "a": 1\n}\n'
    assert weakened("tests/data.json", old, b'{\r\n  "a": 1,\r\n  "b": 2\r\n}') == []
    assert weakened("tests/data.json", old, b'{\n  "a": 2\n}\n')


def test_which_files_are_tests():
    tests = ["test_a.py", "a/b_test.go", "conftest.py", "tests/data.json", "x/__tests__/a.js", "ui/a.spec.ts", "sympy/core/tests/x.py"]
    assert all(map(is_test_file, tests))
    assert not any(map(is_test_file, ["django/test/client.py", "sympy/testing/runtests.py", "latest.py", "contest.py", "tests.md"]))


# --- command line and sandbox -------------------------------------------------------


@pytest.mark.parametrize(
    "options", [["--require-all-pass"], ["--allow-test-changes"], ["--test", "x", "--test-timeout", "0"]]
)
def test_command_line_rejects_options_without_effect(options, capsys):
    with pytest.raises(SystemExit):
        main(["run", "--repo", ".", "--task", "t", *options])
    assert "--" in capsys.readouterr().err


@needs_docker
async def test_check_runs_in_the_sandbox(buggy_repo):
    ws = Workspace(buggy_repo)
    config = SandboxConfig(setup="pip install -q pytest")
    async with DockerSandbox(ws.root, config) as sandbox:
        # From another directory: the report must still be found.
        command = "mkdir -p /tmp/x && cd /tmp/x && python -m pytest -q -p no:cacheprovider /workspace"
        validator = await ResultValidator.start(ValidationConfig(command, require_all_pass=True), ws, sandbox)
        assert validator.known_failures == ("test_calc::test_average",)
        assert not (await validator.check()).passed
        edit(buggy_repo / "calc.py", BUG, "len(numbers)")
        assert (await validator.check()).passed

        if os.name != "nt":  # links do not work on a mounted Windows folder
            await sandbox.run("rm .agentrt/check/report.xml && ln -s /etc/passwd .agentrt/check/report.xml")
            assert "could not be checked" in (await validator.check()).problems[0]
        validator.close()
