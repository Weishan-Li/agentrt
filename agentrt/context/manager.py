"""Keeps every prompt within a token budget without calling a model.

Below a threshold the history is sent unchanged. Above it, tool outputs are replaced
in one batch until the prompt is well below the threshold again:

1. outputs that a later call made obsolete, for example an earlier read of the same lines;
2. the oldest large outputs, which move to files (a preview and the path stay);
3. only if the prompt still exceeds the limit: outputs of the most recent turns, largest first.

Batches matter: any change to an earlier message makes the provider's prefix cache miss
for everything after it. For the same reason a replaced output stays replaced.
If the protected latest turns alone exceed the target, every turn needs its own batch; the
budget should be well above keep_turns times the largest output (about 5,000 tokens).
The original messages are never modified; replacements are kept next to them in the state.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agentrt.context.assembler import assemble_messages
from agentrt.tools.registry import ToolError
from agentrt.tools.workspace import ARTIFACT_DIR, Workspace

BYTES_PER_TOKEN = 3  # code has 3 to 4 characters per token, a Chinese character is 3 bytes
MESSAGE_TOKENS = 5  # role markers around each message
ESTIMATE_MARGIN = 1.15  # new outputs were up to 11% denser than estimated in real runs
PREVIEW_CHARS = 200
MIN_CHARS = 600  # replacing anything shorter would hardly save tokens


@dataclass(frozen=True)
class ContextConfig:
    max_tokens: int = 128_000  # prompt and reply together
    reply_share: float = 0.15  # kept free for the reply
    shrink_at: float = 0.75  # of the prompt limit: start replacing outputs
    shrink_to: float = 0.5  # of the prompt limit: stop replacing outputs
    keep_turns: int = 3  # latest model turns whose outputs are replaced only as a last resort

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.keep_turns < 1:
            raise ValueError("max_tokens and keep_turns must be positive")
        if not 0 <= self.reply_share < 1 or not 0 < self.shrink_to <= self.shrink_at <= 1 / ESTIMATE_MARGIN:
            raise ValueError(f"needs 0 <= reply_share < 1 and 0 < shrink_to <= shrink_at <= {1 / ESTIMATE_MARGIN:.2f}")

    @property
    def prompt_limit(self) -> int:
        return int(self.max_tokens * (1 - self.reply_share))


@dataclass(frozen=True)
class ContextShrink:
    """One batch of replaced outputs; token counts are estimates."""

    tokens_before: int
    tokens_after: int
    superseded: int
    moved_to_files: int


@dataclass(frozen=True)
class AssembledContext:
    messages: list[BaseMessage]
    replaced: dict[str, str]  # new replacements only, by message id
    shrink: ContextShrink | None = None
    fits: bool = True


class ContextManager:
    def __init__(self, config: ContextConfig, workspace: Workspace, tool_schemas: Sequence[dict[str, Any]] = ()):
        self._config = config
        self._workspace = workspace
        self._schema_tokens = _tokens(json.dumps(list(tool_schemas), ensure_ascii=False))

    def estimate(self, messages: Iterable[BaseMessage]) -> int:
        """Tokens of a request, tool definitions included, before correction by `scale`."""
        return self._schema_tokens + sum(message_tokens(m) for m in messages)

    def assemble(
        self,
        system_prompt: str,
        task: str,
        history: Sequence[BaseMessage],
        replaced: dict[str, str],
        scale: float = 1.0,
    ) -> AssembledContext:
        """Build the prompt. `scale` is the provider's token count divided by our estimate for the last prompt."""
        limit = self._config.prompt_limit
        prompt = assemble_messages(system_prompt, task, _view(history, replaced))
        before = tokens = self.estimate(prompt) * scale
        if tokens <= limit * self._config.shrink_at:
            return AssembledContext(prompt, {})

        new: dict[str, str] = {}

        def replace(message: ToolMessage, text: str) -> None:
            nonlocal tokens
            new[message.id] = text
            tokens -= (_tokens(str(message.content)) - _tokens(text)) * scale

        def candidates(messages: Iterable[BaseMessage]) -> list[ToolMessage]:
            return [
                m for m in messages
                if isinstance(m, ToolMessage) and m.id not in replaced and m.id not in new and len(m.content) >= MIN_CHARS
            ]

        obsolete = superseded_ids(history)
        for message in candidates(history):
            if message.id in obsolete:
                replace(message, f"[outdated: a later {message.name} call below returned the current result]")
        superseded = len(new)

        target = limit * self._config.shrink_to
        hard_limit = limit / ESTIMATE_MARGIN
        older, recent = _split_recent(history, self._config.keep_turns)
        for message in candidates(older):
            if tokens <= target:
                break
            replace(message, self._move_to_file(message))
        for message in sorted(candidates(recent), key=lambda m: len(m.content), reverse=True):
            if tokens <= hard_limit:
                break
            replace(message, self._move_to_file(message))

        return AssembledContext(
            messages=assemble_messages(system_prompt, task, _view(history, {**replaced, **new})),
            replaced=new,
            shrink=ContextShrink(round(before), round(tokens), superseded, len(new) - superseded) if new else None,
            fits=tokens <= hard_limit,
        )

    def _move_to_file(self, message: ToolMessage) -> str:
        content = str(message.content)
        path = message.artifact if isinstance(message.artifact, str) else None  # the executor already saved it
        if path is None:
            path = f"{ARTIFACT_DIR}/outputs/context-{uuid.uuid4().hex[:8]}.txt"
            try:
                self._workspace.write_artifact(path, content)
            except (OSError, ToolError):
                path = None
        where = f"the full output is in {path}" if path else "run the tool again if you need it"
        return f"{content[:PREVIEW_CHARS]}\n... [shortened to save context; {where}]"


def message_tokens(message: BaseMessage) -> int:
    text = message.content if isinstance(message.content, str) else json.dumps(message.content, ensure_ascii=False)
    if isinstance(message, AIMessage):
        text += message.additional_kwargs.get("reasoning_content") or ""
        for call in message.tool_calls:
            text += call["name"] + json.dumps(call["args"], ensure_ascii=False)
        for bad in message.invalid_tool_calls:
            text += (bad.get("name") or "") + (bad.get("args") or "")
    return MESSAGE_TOKENS + _tokens(text)


def superseded_ids(history: Sequence[BaseMessage]) -> set[str]:
    """Ids of successful tool outputs for which a later call returned the current version.

    That is a later identical call, or for read_file a later read that shows the same lines.
    """
    calls: dict[str, dict[str, Any]] = {}  # by call id; a provider may reuse ids in later turns
    outputs: list[tuple[ToolMessage, str, dict[str, Any]]] = []
    for message in history:
        if isinstance(message, AIMessage):
            calls = {call["id"]: call for call in message.tool_calls}
        elif isinstance(message, ToolMessage) and message.status == "success" and message.tool_call_id in calls:
            call = calls[message.tool_call_id]
            outputs.append((message, call["name"], call["args"]))

    found: set[str] = set()
    seen: set[str] = set()
    read: dict[str, list[tuple[int, int]]] = {}
    for message, name, args in reversed(outputs):
        key = name + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        lines = _shown_lines(str(message.content)) if name == "read_file" else None
        ranges = read.setdefault(str(args.get("path")), []) if lines else []
        if key in seen or (lines and any(a <= lines[0] and lines[1] <= b for a, b in ranges)):
            found.add(message.id)
        seen.add(key)
        if lines:
            ranges.append(lines)
    return found


def _shown_lines(content: str) -> tuple[int, int] | None:
    """First and last line number in read_file output; it may stop before the requested end."""
    numbers = re.findall(r"^ *(\d+)\t", content, flags=re.MULTILINE)
    return (int(numbers[0]), int(numbers[-1])) if numbers else None


def _split_recent(history: Sequence[BaseMessage], turns: int) -> tuple[Sequence[BaseMessage], Sequence[BaseMessage]]:
    starts = [i for i, message in enumerate(history) if isinstance(message, AIMessage)]
    cut = starts[-turns] if len(starts) >= turns else 0
    return history[:cut], history[cut:]


def _view(history: Sequence[BaseMessage], replaced: dict[str, str]) -> list[BaseMessage]:
    return [m.model_copy(update={"content": replaced[m.id]}) if m.id in replaced else m for m in history]


def _tokens(text: str) -> int:
    return len(text.encode("utf-8", errors="replace")) // BYTES_PER_TOKEN
