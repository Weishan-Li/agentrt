"""Runs the user's test command and reads which tests passed.

pytest reports single tests in a JUnit XML file, requested through PYTEST_ADDOPTS so that
the command itself can be anything that ends up calling pytest. For other test programs
only the exit code is known.
"""

from __future__ import annotations

import asyncio
import shlex
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from agentrt.sandbox.runner import CommandRunner
from agentrt.tools.workspace import ARTIFACT_DIR, Workspace

REPORT = f"{ARTIFACT_DIR}/check/report.xml"
MAX_REPORT_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class TestRun:
    exit_code: int | None  # None: stopped after the timeout
    output: str
    has_report: bool = False
    passed: frozenset[str] = frozenset()
    skipped: frozenset[str] = frozenset()
    failed: dict[str, str] = field(default_factory=dict)  # test -> failure text

    @property
    def not_collected(self) -> set[str]:
        """Files whose tests could not even be loaded; pytest reports them without a class name."""
        return {test for test in self.failed if test.startswith("::")}


async def run_tests(command: str, runner: CommandRunner, workspace: Workspace, timeout: float) -> TestRun:
    workspace.write_artifact(REPORT, "")  # so that an old report is never taken for a new one
    options = ["--continue-on-collection-errors", f"--junitxml={runner.root}/{REPORT}"]
    try:
        async with asyncio.timeout(timeout):
            code, out = await runner.run(command, {"PYTEST_ADDOPTS": shlex.join(options)})
    except TimeoutError:
        return TestRun(None, "")
    output = out.decode("utf-8", errors="replace")
    report = workspace.resolve(REPORT)  # the command could have replaced it with a link
    if not report.is_file() or not 0 < report.stat().st_size <= MAX_REPORT_BYTES:
        return TestRun(code, output)
    try:
        passed, skipped, failed = parse_report(report.read_bytes())
    except ET.ParseError:
        return TestRun(code, output)
    return TestRun(code, output, True, frozenset(passed), frozenset(skipped), failed)


def parse_report(data: bytes) -> tuple[set[str], set[str], dict[str, str]]:
    """Names of the passed and skipped tests, and the failed ones with their failure text."""
    passed: set[str] = set()
    skipped: set[str] = set()
    failed: dict[str, str] = {}
    for case in ET.fromstring(data).iter("testcase"):
        test = f"{case.get('classname', '')}::{case.get('name', '')}"
        bad = [node for node in case if node.tag in ("failure", "error")]
        if bad:
            failed[test] = "\n".join((node.text or node.get("message") or "").strip() for node in bad)
        elif case.find("skipped") is not None:
            skipped.add(test)
        else:
            passed.add(test)
    # A test that passes but fails to clean up is listed twice.
    return passed - failed.keys(), skipped - failed.keys(), failed
