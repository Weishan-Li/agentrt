"""The sandbox, tested from the inside: each test runs what a misbehaving agent might."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time

import pytest

from agentrt.sandbox import DockerSandbox, SandboxConfig, SandboxError
from agentrt.sandbox.docker import LABEL, _mount
from agentrt.tools import ToolExecutor, ToolError, Workspace, make_basic_tools
from conftest import tool_call


def _linux_docker() -> bool:
    try:
        command = ["docker", "version", "--format", "{{.Server.Os}}"]
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip() == "linux"
    except (OSError, subprocess.TimeoutExpired):
        return False


HAS_DOCKER = _linux_docker()
needs_docker = pytest.mark.skipif(
    not HAS_DOCKER and not os.environ.get("AGENTRT_REQUIRE_DOCKER"), reason="needs Docker with Linux containers"
)


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout.strip()


def leftovers(sandbox: DockerSandbox) -> str:
    return docker("ps", "-aq", "--filter", f"name={sandbox.name}") + docker(
        "network", "ls", "-q", "--filter", f"name={sandbox.name}"
    )


# Number of sleep processes owned by the agent's user (the container's own one belongs to another).
SLEEPING = "for p in /proc/[0-9]*; do [ -O $p ] && grep -qz '^sleep$' $p/cmdline 2>/dev/null && echo x; done | wc -l"


async def output(sandbox: DockerSandbox, command: str) -> str:
    _, out = await sandbox.run(command)
    return out.decode().strip()


@needs_docker
async def test_container_is_locked_down(buggy_repo, monkeypatch):
    monkeypatch.setenv("AGENTRT_API_KEY", "dummy-value")
    monkeypatch.setenv("SOME_HOST_SECRET", "dummy-value")
    subprocess.run(["git", "init", "-q"], cwd=buggy_repo, check=True)
    async with DockerSandbox(buggy_repo, SandboxConfig(memory="256m", pids=64)) as sandbox:
        assert await output(sandbox, "uname -s") == "Linux"
        assert await output(sandbox, "pwd && ls") == "/workspace\ncalc.py\ntest_calc.py"

        # not root, no capabilities, no way to regain them
        assert await output(sandbox, "id -u") != "0"
        status = (await output(sandbox, "grep -E '^(CapEff|CapBnd|NoNewPrivs)' /proc/self/status")).split()
        assert status == ["CapEff:", "0" * 16, "CapBnd:", "0" * 16, "NoNewPrivs:", "1"]
        assert (await sandbox.run("touch /etc/x"))[0] != 0

        # nothing from the host
        assert "dummy-value" not in await output(sandbox, "env")
        assert await output(sandbox, "ls /var/run/docker.sock 2>/dev/null; ls /workspace/.. | grep -c calc.py") == "0"

        # limits
        assert await output(sandbox, "cat /sys/fs/cgroup/memory.max") == str(256 * 1024 * 1024)
        assert await output(sandbox, "cat /sys/fs/cgroup/pids.max") == "64"
        code, _ = await sandbox.run("python -c \"x = b'x' * 400_000_000\"")
        assert code == 137  # killed; the container itself survives
        await sandbox.run("kill -9 -1; kill -9 1")
        assert await output(sandbox, "echo alive") == "alive"

        # edits reach the workspace, but git's own files are protected
        await sandbox.run("echo hi > new.txt")
        assert (buggy_repo / "new.txt").read_text().strip() == "hi"
        code, _ = await sandbox.run("echo 'touch /tmp/pwned' > .git/hooks/pre-commit")
        assert code != 0 and not (buggy_repo / ".git" / "hooks" / "pre-commit").exists()
    assert leftovers(sandbox) == ""


@needs_docker
async def test_mount_path_and_environment_can_be_chosen(buggy_repo):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false"]
    for args in (["init", "-q"], ["add", "--all"], ["commit", "-qm", "base"]):
        subprocess.run([*git, *args], cwd=buggy_repo, check=True)
    async with DockerSandbox(buggy_repo, SandboxConfig(mount="/testbed", env={"MARK": "1"})) as sandbox:
        assert await output(sandbox, "pwd; echo $MARK") == "/testbed\n1"
        assert "/testbed" in sandbox.description
        # Settings that keep git usable on a mount, without a writable git config.
        code, names = await sandbox.run("env | grep -c ^GIT_CONFIG_KEY_")
        assert code == 0 and int(names) >= 1


CONNECT = """python -c "
import socket, sys
for target in sys.argv[1:]:
    host, port = target.rsplit(':', 1)
    try: socket.create_connection((host, int(port)), 3).close(); print(target, 'OPEN')
    except OSError: print(target, 'closed')
" """


@needs_docker
async def test_no_network_without_setup(tmp_path):
    async with DockerSandbox(tmp_path) as sandbox:
        result = await output(sandbox, CONNECT + "1.1.1.1:443 pypi.org:443 host.docker.internal:80")
        assert "OPEN" not in result and result.count("closed") == 3
        assert await output(sandbox, "ls /sys/class/net | grep -v lo | grep -v tunl | grep -c eth") == "0"


@needs_docker
async def test_setup_reaches_only_allowed_hosts_and_then_the_network_is_gone(tmp_path):
    fetch = tmp_path / "fetch.py"
    fetch.write_text(
        "import sys, urllib.request\n"
        "for url in sys.argv[1:]:\n"
        "    try: print(url, urllib.request.urlopen(url, timeout=20).status)\n"
        "    except Exception as e: print(url, 'failed', e)\n"
    )
    urls = "https://pypi.org/simple/iniconfig/ https://example.com/ http://pypi.org/"
    setup = (
        f"python fetch.py {urls} > during.txt; {CONNECT} 1.1.1.1:443 >> during.txt; "
        "pip install -q iniconfig && (sleep 300 &)"
    )
    async with DockerSandbox(tmp_path, SandboxConfig(setup=setup)) as sandbox:
        during = (tmp_path / "during.txt").read_text().splitlines()
        assert during[0] == "https://pypi.org/simple/iniconfig/ 200"
        assert "failed" in during[1] and "403" in during[1]
        assert "failed" in during[2] and "403" in during[2]
        assert during[3] == "1.1.1.1:443 closed"

        assert await output(sandbox, "python -c 'import iniconfig; print(1)'") == "1"
        assert "OPEN" not in await output(sandbox, CONNECT + "proxy:3128 pypi.org:443 1.1.1.1:443")
        assert await output(sandbox, SLEEPING) == "0"  # setup's background process is gone
        assert docker("ps", "-q", "--filter", f"name={sandbox.name}-proxy") == ""
    assert leftovers(sandbox) == ""


@needs_docker
async def test_failed_setup_explains_itself_and_cleans_up(tmp_path):
    fetch = "python -c \"import urllib.request; urllib.request.urlopen('https://example.com')\""
    sandbox = DockerSandbox(tmp_path, SandboxConfig(setup=fetch))
    with pytest.raises(SandboxError, match="setup command failed") as error:
        await sandbox.__aenter__()
    assert "blocked by the allow-list: denied CONNECT example.com:443" in str(error.value)
    assert leftovers(sandbox) == ""


@needs_docker
async def test_timeout_kills_the_command_inside_the_container(tmp_path):
    ws = Workspace(tmp_path)
    async with DockerSandbox(tmp_path) as sandbox:
        executor = ToolExecutor(make_basic_tools(ws, sandbox, command_timeout=2), ws)
        # setsid puts the child in its own session, out of reach of a process-group kill
        command = "setsid sh -c 'sleep 4; touch late.txt' & sleep 60"
        start = time.perf_counter()
        [message], [trace] = await executor.execute(tool_call("run_command", "c1", command=command))
        assert trace.status == "timeout" and "timed out after 2s" in message.content
        assert await output(sandbox, SLEEPING) == "0"
        await asyncio.sleep(max(0, 5 - (time.perf_counter() - start)))
        assert not (tmp_path / "late.txt").exists()
        [message], _ = await executor.execute(tool_call("run_command", "c2", command="echo still here"))
        assert message.content == "exit_code: 0\nstill here\n"


@needs_docker
async def test_lost_container_is_an_error_not_a_command_result(tmp_path):
    ws = Workspace(tmp_path)
    async with DockerSandbox(tmp_path) as sandbox:
        docker("rm", "--force", sandbox.name)
        executor = ToolExecutor(make_basic_tools(ws, sandbox), ws)
        [message], [trace] = await executor.execute(tool_call("run_command", "c1", command="echo hi"))
        assert trace.status == "error" and "container is gone" in message.content


@needs_docker
async def test_unknown_image_is_reported(tmp_path):
    with pytest.raises(SandboxError, match="docker run failed"):
        async with DockerSandbox(tmp_path, SandboxConfig(image="agentrt.invalid/none:0")):
            pass


@needs_docker
async def test_stopped_engine_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:1")
    with pytest.raises(SandboxError, match="is it running"):
        async with DockerSandbox(tmp_path):
            pass


async def test_missing_docker_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SandboxError, match="not installed or not on PATH"):
        async with DockerSandbox(tmp_path):
            pass


def test_mount_quotes_commas(tmp_path):
    assert _mount(tmp_path / "a,b", "/x", readonly=True) == f'type=bind,"source={tmp_path / "a,b"}",target=/x,readonly'


def test_saved_output_never_follows_a_link_out_of_the_workspace(tmp_path):
    outside, root = tmp_path / "outside", tmp_path / "repo"
    outside.mkdir()
    root.mkdir()
    try:
        (root / ".agentrt").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("creating links needs extra rights on Windows")
    with pytest.raises(ToolError, match="escapes the workspace"):
        Workspace(root).write_artifact(".agentrt/outputs/x.txt", "data")
    assert list(outside.iterdir()) == []
