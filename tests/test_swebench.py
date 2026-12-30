"""The eval runner's own parts; the harness and the images are not needed."""

from __future__ import annotations

import io
import subprocess
import tarfile
from datetime import datetime, timedelta

import pytest

from agentrt.observability.usage import BEIJING, PRICE_TABLE
from agentrt.validation import ChangeTracker
from evals.swebench.run import extract, format_table, load_tasks, remove_tree, wait_for_offpeak


def _tar(files: dict[str, bytes], links: dict[str, str] = {}) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        root = tarfile.TarInfo("testbed/")
        root.type, root.mode = tarfile.DIRTYPE, 0o755
        tar.addfile(root)
        for name, data in files.items():
            info = tarfile.TarInfo(f"testbed/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in links.items():
            info = tarfile.TarInfo(f"testbed/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return buffer.getvalue()


def git(repo, *args: str) -> bytes:
    command = ["git", "-c", "core.autocrlf=false", *args]
    return subprocess.run(command, cwd=repo, check=True, capture_output=True).stdout


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    files = {"a.py": b"x = 1\ny = 2\n", "crlf.txt": b"one\r\ntwo\r\n", ".gitignore": b"*.pyc\n"}
    extract(_tar(files, links={"link.py": "a.py"}), repo)
    git(repo, "init", "-q")
    git(repo, "add", "--all")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base")
    return repo


def test_patch_holds_exactly_what_changed_and_applies_to_the_original(repo, tmp_path):
    (repo / "build.log").write_bytes(b"left over from the image\n")
    tracker = ChangeTracker(repo, use_user_config=False)
    assert tracker.patch() == ""

    (repo / "a.py").write_bytes(b"x = 1\ny = 3\n")
    (repo / "new.py").write_bytes("s = '中文'\n".encode())
    (repo / "cache.pyc").write_bytes(b"ignored")
    patch = tracker.patch()
    assert "+y = 3" in patch and "new.py" in patch and "中文" in patch
    assert not any(name in patch for name in ("build.log", "cache.pyc", "crlf.txt", "link.py"))
    assert git(repo, "diff", "--cached", "--name-only") == b""  # the repository's own index is untouched

    (tmp_path / "p.diff").write_text(patch, encoding="utf-8", newline="\n")
    (repo / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (repo / "new.py").unlink()
    git(repo, "apply", str(tmp_path / "p.diff"))
    assert (repo / "a.py").read_bytes() == b"x = 1\ny = 3\n"


def test_repo_copy_can_be_removed(repo):
    ChangeTracker(repo).close()
    remove_tree(repo)
    assert not repo.exists()


def test_unknown_task_is_refused():
    with pytest.raises(SystemExit, match="not in mini.json: nope"):
        load_tasks(["nope"])


def test_table_shows_failures_and_unknown_cost():
    ok = {"task": "a", "resolved": True, "status": "done", "steps": 3, "input_tokens": 1000, "cache_hit_rate": 0.5,
          "output_tokens": 10, "cost": 0.5, "currency": "CNY", "seconds": 4.0}
    crashed = {"task": "b", "resolved": False, "status": "error", "seconds": 1.0}
    table = format_table([ok, crashed])
    assert "| a | yes | done | 3 | 1,000 (50%) | 10 | 0.5000 CNY | 4s |" in table
    assert "| b | no | error | - |" in table
    assert "**1/2**" in table and "at least 0.5000 CNY" in table


async def test_run_waits_until_peak_prices_end(capsys):
    clock = [datetime(2026, 12, 21, 11, 58, 30, tzinfo=BEIJING)]

    async def sleep(seconds):
        clock[0] += timedelta(seconds=seconds)

    await wait_for_offpeak(PRICE_TABLE["deepseek-flash"], "a", now=lambda: clock[0], sleep=sleep)
    assert clock[0] == datetime(2026, 12, 21, 12, 0, tzinfo=BEIJING)
    assert capsys.readouterr().out.count("waiting for off-peak prices at 12:00") == 1

    await wait_for_offpeak(None, "a", now=lambda: datetime(2026, 12, 21, 10, tzinfo=BEIJING), sleep=None)
