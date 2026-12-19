"""The three M0 tools: read_file, edit_file, run_command.

All paths are confined to the workspace root. run_command runs on the host in M0;
M1 moves it into a Docker sandbox and puts every tool behind the registry.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Annotated

from langchain_core.tools import BaseTool, tool

MAX_OUTPUT_CHARS = 10_000


class WorkspaceError(ValueError):
    """Raised when a tool call is invalid; the message is shown to the model."""


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"workspace root does not exist: {self.root}")

    def resolve(self, rel_path: str) -> Path:
        path = (self.root / rel_path).resolve()
        if not path.is_relative_to(self.root):
            raise WorkspaceError(f"path escapes the workspace: {rel_path}")
        return path


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars truncated] ...\n{text[-half:]}"


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the shell and everything it started; killing only the shell leaves
    grandchildren running and holding the output pipe open."""
    if os.name == "nt":
        killer = await asyncio.create_subprocess_exec(
            "taskkill", "/F", "/T", "/PID", str(proc.pid),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        import signal

        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await proc.wait()


def make_basic_tools(ws: Workspace, command_timeout: float = 120.0) -> list[BaseTool]:
    @tool
    async def read_file(
        path: Annotated[str, "File path relative to the repository root"],
        start_line: Annotated[int, "First line to show, 1-based"] = 1,
        end_line: Annotated[int | None, "Last line to show, inclusive; omit for end of file"] = None,
    ) -> str:
        """Read a text file and return its lines prefixed with line numbers."""
        file = ws.resolve(path)
        if not file.is_file():
            raise WorkspaceError(f"not a file: {path}")
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(start_line, 1)
        end = len(lines) if end_line is None else min(end_line, len(lines))
        numbered = "\n".join(f"{i:>5}\t{lines[i - 1]}" for i in range(start, end + 1))
        return _truncate(numbered) or "(empty file)"

    @tool
    async def edit_file(
        path: Annotated[str, "File path relative to the repository root"],
        old_str: Annotated[str, "Exact text to replace; must occur exactly once in the file"],
        new_str: Annotated[str, "Replacement text"],
    ) -> str:
        """Replace one exact occurrence of old_str with new_str in a file."""
        file = ws.resolve(path)
        if not file.is_file():
            raise WorkspaceError(f"not a file: {path}")
        text = file.read_text(encoding="utf-8")
        count = text.count(old_str) if old_str else 0
        if count != 1:
            raise WorkspaceError(
                f"old_str must occur exactly once in {path}, found {count} occurrences; "
                "include more surrounding lines to make it unique"
            )
        file.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
        return f"edited {path}"

    @tool
    async def run_command(
        command: Annotated[str, "Shell command, run from the repository root"],
    ) -> str:
        """Run a shell command (e.g. the test suite) and return exit code and output."""
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=ws.root,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=(os.name != "nt"),  # own process group, so the whole tree can be killed
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=command_timeout)
        except TimeoutError:
            await _kill_tree(proc)
            return f"exit_code: timeout after {command_timeout:.0f}s"
        text = out.decode("utf-8", errors="replace")
        return f"exit_code: {proc.returncode}\n{_truncate(text)}"

    return [read_file, edit_file, run_command]
