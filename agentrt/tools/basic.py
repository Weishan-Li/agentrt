"""Built-in tools for working in a repository.

The file tools run in this process and are confined to the workspace; run_command
hands the command to a CommandRunner, normally the Docker sandbox.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path

from pydantic import Field, model_validator

from agentrt.sandbox.process import child_env, communicate
from agentrt.sandbox.runner import CommandRunner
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


def make_basic_tools(ws: Workspace, runner: CommandRunner, command_timeout: float = 120.0) -> ToolRegistry:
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
            env=child_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await communicate(proc)
        if proc.returncode == 1 and not err:
            return "(no matches)"
        if proc.returncode != 0:
            raise RuntimeError(f"git grep exited with {proc.returncode}: {err.decode('utf-8', errors='replace').strip()}")
        return "\n".join(_lines(out.decode("utf-8", errors="replace")))

    @registry.tool(args=EditFileArgs, risk=Risk.WRITE, idempotent=False)
    async def edit_file(path: str, old_str: str, new_str: str) -> str:
        """Replace one exact occurrence of old_str with new_str in a file."""
        file = ws.file(path)
        if ".git" in (part.lower() for part in file.relative_to(ws.root).parts):
            raise WorkspaceError("files under .git are read-only")  # git runs hooks and config from there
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

    @registry.tool(
        args=RunCommandArgs,
        risk=Risk.DANGEROUS,
        idempotent=False,
        timeout=command_timeout,
        description=f"Run a shell command (e.g. the test suite) and return exit code and output. {runner.description}",
    )
    async def run_command(command: str) -> str:
        code, out = await runner.run(command)
        return f"exit_code: {code}\n{out.decode('utf-8', errors='replace')}"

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
