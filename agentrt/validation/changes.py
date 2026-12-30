"""What changed in a directory since a point in time, whoever changed it and whether or not it is a repository.

Uses git with an index and an object store of its own, so nothing is written to the
repository's .git. Files ignored by git are left out.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

NO_FILE = "000000"
NESTED_REPOSITORY = "160000"
BYPRODUCTS = {"__pycache__", ".pytest_cache"}  # left behind by running tests


class ChangeError(RuntimeError):
    """The changes cannot be determined."""


@dataclass(frozen=True)
class FileChange:
    path: str  # relative to the root, with forward slashes
    before: str | None  # git object id of the content; None if there was no such file
    after: str | None


class ChangeTracker:
    """Remembers the state of a directory when created and compares later states with it."""

    def __init__(self, root: Path, use_user_config: bool = True):
        """Without the user's git settings, line endings are compared and shown exactly as they are."""
        if shutil.which("git") is None:
            raise ChangeError("git is not installed or not on PATH")
        self._root = root
        self._temp = tempfile.TemporaryDirectory(prefix="agentrt-changes-", ignore_cleanup_errors=True)
        temp = Path(self._temp.name)
        self._env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        if not use_user_config:
            self._env |= {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
        self._env["GIT_WORK_TREE"] = str(root)
        try:
            if (root / ".git").exists():
                self._env["GIT_DIR"] = str(root / ".git")
                index, objects = (
                    Path(root, self._git("rev-parse", "--git-path", name).decode().rstrip("\n"))
                    for name in ("index", "objects")
                )
                if index.is_file():
                    # Spares reading files that did not change since. Git compares their times with that
                    # of the index itself, so it must be kept.
                    shutil.copy2(index, temp / "index")
                (temp / "objects").mkdir()
                self._env |= {
                    "GIT_OBJECT_DIRECTORY": str(temp / "objects"),
                    "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(objects),
                }
            else:
                self._env["GIT_DIR"] = str(temp / "git")
                self._git("init", "--quiet")
            self._env["GIT_INDEX_FILE"] = str(temp / "index")
            self._before = self._tree()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._temp.cleanup()

    def changes(self, allowed: Sequence[str] = ()) -> tuple[list[FileChange], list[str]]:
        """All changed files, and the paths of those that match none of the allowed glob patterns."""
        after = self._tree()
        found = self._diff(after)
        if not allowed:
            return found, []
        # A pattern also covers everything below a matching directory.
        inside = {change.path for change in self._diff(after, [f":(glob){pattern}" for pattern in allowed])}
        return found, [change.path for change in found if change.path not in inside]

    def patch(self) -> str:
        """All changes as a patch, new files included."""
        return self._git("diff", "--binary", "--no-color", self._before, self._tree()).decode("utf-8", errors="replace")

    def content(self, object_id: str) -> bytes:
        return self._git("cat-file", "blob", object_id)

    def _tree(self) -> str:
        """Store the working tree as a git tree object."""
        self._git("add", "--all")
        return self._git("write-tree").decode().strip()

    def _diff(self, after: str, pathspecs: Sequence[str] = ()) -> list[FileChange]:
        out = self._git("diff-tree", "-r", "-z", "--raw", "--no-renames", "--no-abbrev", self._before, after, "--", *pathspecs)
        fields = out.decode("utf-8", errors="replace").split("\0")
        changes = []
        for meta, path in zip(fields[::2], fields[1::2]):
            mode_before, mode_after, before, after_id, _ = meta.removeprefix(":").split(" ")
            if BYPRODUCTS.isdisjoint(path.split("/")):
                changes.append(FileChange(path, _object(mode_before, before), _object(mode_after, after_id)))
        return changes

    def _git(self, *args: str) -> bytes:
        settings = ["-c", "core.longpaths=true"]
        if os.name == "nt":
            settings += ["-c", "core.fileMode=false", "-c", "core.symlinks=false"]
        done = subprocess.run(
            ["git", *settings, *args], cwd=self._root, env=self._env, stdin=subprocess.DEVNULL, capture_output=True
        )
        if done.returncode != 0:
            raise ChangeError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
        return done.stdout


def _object(mode: str, object_id: str) -> str | None:
    return None if mode in (NO_FILE, NESTED_REPOSITORY) else object_id
