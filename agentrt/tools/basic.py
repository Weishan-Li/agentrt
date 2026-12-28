"""Built-in tools for working in a repository.

run_command still runs on the host; the Docker sandbox replaces that later in M1.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path

from pydantic import Field, model_validator

from agentrt.tools.registry import Risk, ToolArgs, ToolRegistry, ToolUnavailable
from agentrt.tools.workspace import ARTIFACT_DIR, Workspace, WorkspaceError

READ_LIMIT_BYTES = 16 * 1024  # below the executor's offload threshold, so reads page instead
MAX_LINE_CHARS = 2_000
SKIPPED_DIRS = {".git", ARTIFACT_DIR, ".venv", "node_modules", "__pycache__"}


class ReadFileArgs(ToolArgs):
    path: str = Field(min_length=1, description="File path relative to the repository root")
    start_line: int = Field(1, ge=1, description="First line to show, 1-based")
    end_line: int | None = Field(None, ge=1, description="Last line to show, inclusive; omit for end of file")

    @model_validator(mode="after")
    def _ordered(self) -> "ReadFileArgs":
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must not be smaller than start_line")
        return self


class ListDirArgs(ToolArgs):
    path: str = Field(".", min_length=1, description="Directory relative to the repository root")


class GrepArgs(ToolArgs):
    pattern: str = Field(min_length=1, description="Regular expression to search for")
    path: str = Field(".", min_length=1, description="File or directory to search, relative to the repository root")


class EditFileArgs(ToolArgs):
    path: str = Field(min_length=1, description="File path relative to the repository root")
    old_str: str = Field(min_length=1, description="Exact text to replace; must occur exactly once in the file")
    new_str: str = Field(description="Replacement text")


class RunCommandArgs(ToolArgs):
    command: str = Field(min_length=1, pattern=r"\S", description="Shell command, run from the repository root")


def make_basic_tools(ws: Workspace, command_timeout: float = 120.0) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(args=ReadFileArgs, risk=Risk.READ_ONLY, idempotent=True)
    async def read_file(path: str, start_line: int, end_line: int | None) -> str:
        """Read a text file and return its lines prefixed with line numbers. Long files are returned in pages."""
        lines = _lines(ws.file(path).read_bytes().decode("utf-8", errors="replace"))
        if not lines:
            return "(empty file)"
        if start_line > len(lines):
            raise WorkspaceError(f"start_line {start_line} is past the end of {path} ({len(lines)} lines)")
        end = min(end_line or len(lines), len(lines))
        shown: list[str] = []
        size = 0
        for number in range(start_line, end + 1):
            line = lines[number - 1]
            if len(line) > MAX_LINE_CHARS:
                line = f"{line[:MAX_LINE_CHARS]}... [line cut, {len(line):,} chars]"
            row = f"{number:>5}\t{line}"
            size += len(row.encode("utf-8")) + 1
            if shown and size > READ_LIMIT_BYTES:
                shown.append(f"... [stopped at line {number - 1} of {len(lines)}; continue with start_line={number}]")
                break
            shown.append(row)
        return "\n".join(shown)

    @registry.tool(args=ListDirArgs, risk=Risk.READ_ONLY, idempotent=True)
    async def list_dir(path: str) -> str:
        """List the files and subdirectories of one directory; directories end with a slash."""
        directory = ws.resolve(path)
        if not directory.is_dir():
            raise WorkspaceError(f"not a directory: {path}")
        entries = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        names = [f"{p.name}/" if p.is_dir() else p.name for p in entries if p.name not in SKIPPED_DIRS]
        return "\n".join(names) or "(empty directory)"

    async def grep_in_python(pattern: str, path: str) -> str:
        regex, target = _compile(pattern), ws.existing(path)
        return await asyncio.to_thread(_search_files, ws, regex, target)

    @registry.tool(args=GrepArgs, risk=Risk.READ_ONLY, idempotent=True, fallback=grep_in_python)
    async def grep(pattern: str, path: str) -> str:
        """Search file contents with a regular expression; returns path:line:text for each match."""
        _compile(pattern)  # reject bad patterns here, with the same message as the fallback
        target = ws.existing(path)
        git = shutil.which("git")
        if git is None:
            raise ToolUnavailable("git is not installed")
        rel = target.relative_to(ws.root)
        excludes = [f":(exclude,glob)**/{name}/**" for name in sorted(SKIPPED_DIRS - set(rel.parts))]
        proc = await asyncio.create_subprocess_exec(
            git, "-c", "core.quotePath=false", "grep", "--no-index", "--perl-regexp", "-I",
            "--line-number", "--no-column", "--no-heading", "--no-color",
            "-e", pattern, "--", f":(literal){rel.as_posix()}", *excludes,
            cwd=ws.root,
            env=_child_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await _communicate(proc)
        if proc.returncode == 1 and not err:
            return "(no matches)"
        if proc.returncode != 0:
            raise RuntimeError(f"git grep exited with {proc.returncode}: {err.decode('utf-8', errors='replace').strip()}")
        return "\n".join(_lines(out.decode("utf-8", errors="replace")))

    @registry.tool(args=EditFileArgs, risk=Risk.WRITE, idempotent=False)
    async def edit_file(path: str, old_str: str, new_str: str) -> str:
        """Replace one exact occurrence of old_str with new_str in a file."""
        file = ws.file(path)
        try:
            text = file.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"not a UTF-8 text file: {path}") from exc
        # The model sees and writes "\n"; keep CRLF files CRLF and leave LF files alone.
        crlf = "\r\n" in text and text.count("\r\n") == text.count("\n")
        if crlf:
            text, old_str, new_str = (s.replace("\r\n", "\n") for s in (text, old_str, new_str))
        count = text.count(old_str)
        if count != 1:
            raise WorkspaceError(
                f"old_str must occur exactly once in {path}, found {count} occurrences; "
                + ("check it against read_file output" if count == 0 else "include more surrounding lines")
            )
        text = text.replace(old_str, new_str, 1)
        file.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
        return f"edited {path}"

    @registry.tool(args=RunCommandArgs, risk=Risk.DANGEROUS, idempotent=False, timeout=command_timeout)
    async def run_command(command: str) -> str:
        """Run a shell command (e.g. the test suite) and return exit code and output."""
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=ws.root,
            env=_child_env(),
            stdin=asyncio.subprocess.DEVNULL,  # an interactive prompt fails at once instead of hanging
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=(os.name != "nt"),  # own process group, so the whole tree can be killed
        )
        out, _ = await _communicate(proc, own_group=True)
        return f"exit_code: {proc.returncode}\n{out.decode('utf-8', errors='replace')}"

    return registry


def _lines(text: str) -> list[str]:
    """Split on newlines only (str.splitlines also splits on form feeds etc., which
    would make line numbers disagree with other tools)."""
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    return lines[:-1] if lines[-1] == "" else lines


def _compile(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise WorkspaceError(f"invalid regular expression: {exc}") from exc


def _child_env() -> dict[str, str]:
    """Environment for subprocesses, without the runtime's own settings (they include the API key)."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTRT_")}
    return {**env, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


async def _communicate(proc: asyncio.subprocess.Process, own_group: bool = False) -> tuple[bytes, bytes]:
    """proc.communicate() that leaves no process behind on timeout or cancellation."""
    try:
        return await proc.communicate()
    except asyncio.CancelledError:
        await _kill_tree(proc, own_group)
        raise


async def _kill_tree(proc: asyncio.subprocess.Process, own_group: bool) -> None:
    """Kill a process and everything it started; killing only a shell leaves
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
            if own_group:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
    await proc.wait()


def _search_files(ws: Workspace, regex: re.Pattern[str], target: Path) -> str:
    matches: list[str] = []
    for file in _walk(target):
        # A link inside the repository may point outside it.
        if not file.resolve().is_relative_to(ws.root):
            continue
        try:
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue  # binary
        rel = file.relative_to(ws.root).as_posix()
        for number, line in enumerate(_lines(data.decode("utf-8", errors="replace")), 1):
            if regex.search(line):
                matches.append(f"{rel}:{number}:{line}")
    return "\n".join(matches) or "(no matches)"


def _walk(target: Path):
    if target.is_file():
        yield target
        return
    for directory, subdirs, files in os.walk(target):
        subdirs[:] = sorted(d for d in subdirs if d not in SKIPPED_DIRS)
        for name in sorted(files):
            yield Path(directory) / name
