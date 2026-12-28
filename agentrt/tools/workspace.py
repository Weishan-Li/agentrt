"""The repository an agent works in; every path a tool touches is resolved here."""

from __future__ import annotations

from pathlib import Path

from agentrt.tools.registry import ToolError

ARTIFACT_DIR = ".agentrt"  # runtime files inside the workspace, ignored by git


class WorkspaceError(ToolError):
    """A path or edit is not possible in this workspace."""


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

    def existing(self, rel_path: str) -> Path:
        path = self.resolve(rel_path)
        if not path.exists():
            raise WorkspaceError(f"no such file or directory: {rel_path}")
        return path

    def file(self, rel_path: str) -> Path:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise WorkspaceError(f"not a file: {rel_path}")
        return path

    def write_artifact(self, rel_path: str, content: str) -> None:
        base = self.resolve(ARTIFACT_DIR)  # the agent could have replaced it with a link to elsewhere
        base.mkdir(exist_ok=True)
        ignore = self.resolve(f"{ARTIFACT_DIR}/.gitignore")
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")  # keeps the directory out of the agent's diff
        path = self.resolve(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", errors="replace", newline="\n")
