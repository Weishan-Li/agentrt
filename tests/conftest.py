from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed list of replies and records every prompt it receives."""

    replies: list[AIMessage]
    prompts: list[list[BaseMessage]] = []
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.prompts.append(list(messages))
        # Fresh copy without id: add_messages would otherwise treat a replayed reply as an update.
        reply = self.replies[min(self.cursor, len(self.replies) - 1)].model_copy(update={"id": None})
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, call_id: str, /, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def buggy_repo(tmp_path: Path) -> Path:
    dest = tmp_path / "repo"
    shutil.copytree(EXAMPLES / "buggy_repo", dest)
    return dest
