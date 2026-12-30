"""One locked-down Docker container per run; the agent's commands execute only there.

What the container gets: the workspace (its .git read-only), no network, a memory,
CPU and process limit, a non-root user without capabilities, and none of the
host's environment variables.

Dependencies can be installed by an optional setup command, given by the user and
not by the model. Only while it runs, the container can reach a proxy that lets
through HTTPS to the allow-listed hosts; afterwards the network is removed.
"""

from __future__ import annotations

import asyncio
import csv
import io
import os
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from agentrt.sandbox import proxy
from agentrt.sandbox.process import child_env, communicate, kill_tree

DEFAULT_IMAGE = "python:3.12-slim"
PROXY_IMAGE = "python:3.12-slim"
PYPI_HOSTS = ("pypi.org", "files.pythonhosted.org")

HOME = "/tmp/home"
START_TIMEOUT = 600.0  # the first start may have to pull the image
DOCKER_TIMEOUT = 60.0
LABEL = "agentrt.sandbox"
KEEPER_USER = "65534:65534"  # nobody


class SandboxError(RuntimeError):
    """The sandbox could not be started or set up."""


@dataclass(frozen=True)
class SandboxConfig:
    image: str = DEFAULT_IMAGE
    mount: str = "/workspace"  # where the workspace appears in the container
    env: Mapping[str, str] = field(default_factory=dict)  # added to the container's environment
    memory: str = "2g"
    cpus: float = 2.0
    pids: int = 512
    setup: str | None = None
    setup_timeout: float = 900.0
    allowed_hosts: tuple[str, ...] = field(default=PYPI_HOSTS)  # during setup only
    max_lifetime: int = 6 * 3600  # seconds; the container removes itself even if we are killed


class DockerSandbox:
    """Async context manager that owns the container; also a CommandRunner."""

    def __init__(self, root: Path, config: SandboxConfig = SandboxConfig()):
        self._root = root
        self._config = config
        run_id = uuid.uuid4().hex[:12]
        self.name = f"agentrt-{run_id}"
        self._proxy = f"{self.name}-proxy"
        self._network = f"{self.name}-setup"
        self._shell = "sh"
        self.root = config.mount
        self.description = (
            f"Commands run in a Linux container with the repository at {config.mount} and no network access; "
            "the .git directory is read-only."
        )

    async def __aenter__(self) -> "DockerSandbox":
        try:
            await self._start()
        except BaseException:
            await self._remove()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._remove()

    async def run(self, command: str, env: Mapping[str, str] | None = None) -> tuple[int, bytes]:
        code, out = await self._exec(command, env)
        if code != 0 and out.startswith(b"Error response from daemon"):
            raise SandboxError(f"the sandbox container is gone: {out.decode(errors='replace').strip()}")
        return code, out

    # --- lifecycle ------------------------------------------------------------

    async def _start(self) -> None:
        config = self._config
        _binary()  # fails with its own message if docker is not installed
        try:
            await _docker("version")
        except SandboxError as exc:
            raise SandboxError(f"cannot reach the Docker engine, is it running? ({exc})") from exc
        network = "none"
        if config.setup:
            network = self._network
            await self._start_proxy()
        await _docker(
            "run", "--detach", "--rm", "--init", "--name", self.name, "--label", LABEL,
            "--network", network,
            # Not the user the commands run as, so they cannot kill the process that keeps
            # the container alive (and neither does our own cleanup, see _kill_processes).
            "--user", KEEPER_USER,
            *_limits(config.memory, config.cpus, config.pids),
            *self._mounts(),
            "--workdir", config.mount,
            *_env_args(self._environment()),
            "--entrypoint", "sleep",
            config.image, str(config.max_lifetime),
            timeout=START_TIMEOUT,
        )
        code, _ = await self._exec("command -v bash")
        if code == 0:
            self._shell = "bash"
        code, out = await self._exec(f"mkdir -p {HOME} && touch .agentrt-probe && rm .agentrt-probe")
        if code != 0:
            raise SandboxError(f"the container cannot write to the workspace: {out.decode(errors='replace').strip()}")
        if config.setup:
            await self._run_setup(config.setup)

    def _mounts(self) -> list[str]:
        mounts = [_mount(self._root, self._config.mount)]
        git = self._root / ".git"
        if git.exists():
            # Hooks and config in .git are run by git on the host, outside the sandbox.
            mounts.append(_mount(git, f"{self._config.mount}/.git", readonly=True))
        return [arg for mount in mounts for arg in ("--mount", mount)]

    def _environment(self) -> dict[str, str]:
        return {
            "HOME": HOME,
            "USER": "agent",  # the uid has no passwd entry
            "PATH": f"{HOME}/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            **_git_config(self._git_settings()),
            **self._config.env,
        }

    def _git_settings(self) -> dict[str, str]:
        # The mounted repository belongs to another user as far as git can tell.
        settings = {"safe.directory": self._config.mount}
        if os.name == "nt":
            # File modes, links, inodes and owners look different through a Windows mount.
            # Without these, git status reads every file again and lists unchanged ones.
            settings |= {
                "core.fileMode": "false",
                "core.symlinks": "false",
                "core.checkStat": "minimal",
                "core.trustctime": "false",
            }
        return settings

    async def _start_proxy(self) -> None:
        await _docker(
            "network", "create", "--internal", "--label", LABEL,
            # Without this the container could reach services on the host through the gateway.
            "--opt", "com.docker.network.bridge.gateway_mode_ipv4=isolated",
            self._network,
        )
        await _docker(
            "run", "--detach", "--rm", "--init", "--name", self._proxy, "--label", LABEL,
            "--user", KEEPER_USER, "--read-only",
            *_limits("128m", 1.0, 64),
            "--entrypoint", "python",
            PROXY_IMAGE, "-c", Path(proxy.__file__).read_text(encoding="utf-8"), *self._config.allowed_hosts,
            timeout=START_TIMEOUT,
        )
        await _docker("network", "connect", "--alias", "proxy", self._network, self._proxy)
        for _ in range(100):
            if "ready" in await _docker("logs", self._proxy):
                return
            await asyncio.sleep(0.1)
        raise SandboxError("the setup proxy did not start")

    async def _run_setup(self, command: str) -> None:
        url = f"http://proxy:{proxy.PORT}"
        env = {name: url for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")}
        try:
            async with asyncio.timeout(self._config.setup_timeout):
                code, out = await self._exec(command, env)
        except TimeoutError:
            raise SandboxError(f"setup command timed out after {self._config.setup_timeout:g}s: {command}") from None
        if code != 0:
            denied = [line for line in (await _docker("logs", self._proxy)).splitlines() if line.startswith("denied")]
            blocked = f"\nblocked by the allow-list: {'; '.join(sorted(set(denied)))}" if denied else ""
            tail = out.decode("utf-8", errors="replace")[-2000:].strip()
            raise SandboxError(f"setup command failed with exit code {code}: {command}\n{tail}{blocked}")
        await self._kill_processes()  # nothing started by setup outlives it
        await _docker("network", "disconnect", "--force", self._network, self.name)
        await _docker("rm", "--force", self._proxy)
        await _docker("network", "rm", self._network)

    async def _remove(self) -> None:
        """Best effort, and not interrupted by a cancelled run."""

        async def remove() -> None:
            commands = [("rm", "--force", "--volumes", self.name)]
            if self._config.setup:
                commands += [("rm", "--force", "--volumes", self._proxy), ("network", "rm", "--force", self._network)]
            for command in commands:
                try:
                    await _docker(*command)
                except SandboxError:
                    pass

        await asyncio.shield(remove())

    # --- commands ---------------------------------------------------------------

    async def _exec(self, command: str, env: Mapping[str, str] | None = None) -> tuple[int, bytes]:
        proc = await asyncio.create_subprocess_exec(
            _binary(), "exec", "--user", _agent_user(), *_env_args(env or {}), self.name, self._shell, "-c", command,
            env=child_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await proc.communicate()
        except asyncio.CancelledError:
            await asyncio.shield(self._abort(proc))
            raise
        return proc.returncode or 0, out

    async def _abort(self, client: asyncio.subprocess.Process) -> None:
        # Stopping the docker client does not stop the command inside the container.
        await kill_tree(client)
        await self._kill_processes()

    async def _kill_processes(self) -> None:
        """Kill every process of the agent's user, however it was started."""
        try:
            await _docker("exec", "--user", _agent_user(), self.name, "sh", "-c", "kill -9 -1")
        except SandboxError:
            pass


def _limits(memory: str, cpus: float, pids: int) -> list[str]:
    return [
        "--memory", memory, "--memory-swap", memory, "--cpus", str(cpus), "--pids-limit", str(pids),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
    ]


def _agent_user() -> str:
    """On Linux the workspace keeps the host's file owner, so use the same ids, but never root."""
    if os.name == "nt":
        return "1000:1000"
    return f"{os.getuid() or 1000}:{os.getgid() or 1000}"


def _mount(source: Path, target: str, readonly: bool = False) -> str:
    fields = ["type=bind", f"source={source}", f"target={target}"] + (["readonly"] if readonly else [])
    line = io.StringIO()
    csv.writer(line, lineterminator="").writerow(fields)  # paths may contain commas
    return line.getvalue()


def _env_args(env: Mapping[str, str]) -> list[str]:
    return [arg for name, value in env.items() for arg in ("--env", f"{name}={value}")]


def _git_config(settings: dict[str, str]) -> dict[str, str]:
    """Git settings as environment variables, which need no writable config file."""
    env = {"GIT_CONFIG_COUNT": str(len(settings))}
    for i, (key, value) in enumerate(settings.items()):
        env |= {f"GIT_CONFIG_KEY_{i}": key, f"GIT_CONFIG_VALUE_{i}": value}
    return env


def _binary() -> str:
    binary = shutil.which("docker")
    if binary is None:
        raise SandboxError("docker is not installed or not on PATH")
    return binary


async def _docker(*args: str, timeout: float = DOCKER_TIMEOUT) -> str:
    """Run a docker command and return its output; raise SandboxError if it fails."""
    proc = await asyncio.create_subprocess_exec(
        _binary(), *args,
        env=child_env(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout):
            out, err = await communicate(proc)
    except TimeoutError:
        raise SandboxError(f"docker {args[0]} did not finish within {timeout:g}s") from None
    if proc.returncode != 0:
        message = err.decode("utf-8", errors="replace").strip()
        raise SandboxError(f"docker {args[0]} failed: {message}")
    return out.decode("utf-8", errors="replace")
