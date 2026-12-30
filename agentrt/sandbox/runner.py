"""Where the run_command tool executes commands."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from agentrt.sandbox.process import child_env, communicate


class CommandRunner(Protocol):
    description: str  # told to the model as part of the tool description
    root: str  # the workspace as the commands see it, with forward slashes

    async def run(self, command: str, env: Mapping[str, str] | None = None) -> tuple[int, bytes]:
        """Run a shell command in the workspace, with extra environment variables; return
        exit code and combined output.

        Cancelling the call must kill the command and everything it started.
        """
        ...


class HostRunner:
    """Runs commands directly on this machine, with the user's own rights. For trusted use only."""

    description = "Commands run on the user's machine."

    def __init__(self, root: Path):
        self._root = root
        self.root = root.as_posix()

    async def run(self, command: str, env: Mapping[str, str] | None = None) -> tuple[int, bytes]:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=self._root,
            env={**child_env(), **(env or {})},
            stdin=asyncio.subprocess.DEVNULL,  # an interactive prompt fails at once instead of hanging
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=(os.name != "nt"),  # own process group, so the whole tree can be killed
        )
        out, _ = await communicate(proc, own_group=True)
        return proc.returncode or 0, out
