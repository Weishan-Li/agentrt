"""Subprocess helpers that leave nothing running after a timeout or cancellation."""

from __future__ import annotations

import asyncio
import os


def child_env() -> dict[str, str]:
    """Environment for host subprocesses, without the runtime's own settings (they include the API key)."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTRT_")}
    # No .pyc files, as in the sandbox: after an edit within the same second that keeps the
    # file size, Python would run the old bytecode.
    return {**env, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}


async def communicate(proc: asyncio.subprocess.Process, own_group: bool = False) -> tuple[bytes, bytes]:
    """proc.communicate() that kills the process tree when cancelled."""
    try:
        return await proc.communicate()
    except asyncio.CancelledError:
        await kill_tree(proc, own_group)
        raise


async def kill_tree(proc: asyncio.subprocess.Process, own_group: bool = False) -> None:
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
