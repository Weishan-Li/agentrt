"""Keeps every prompt within a token budget.

Below a threshold the history is sent unchanged. Above it, tool outputs are replaced
in one batch until the prompt is well below the threshold again:

1. outputs that a later call made obsolete, for example an earlier read of the same lines;
2. the oldest large outputs, which move to files (a preview and the path stay);
3. if that is not enough, the model condenses all but the latest turns into a summary;
4. only if the prompt still exceeds the limit: outputs of the most recent turns, largest first,
   and those of the very last turn, which the model has not seen yet, only after all others.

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

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import Runnable

from agentrt.context.assembler import assemble_messages
from agentrt.context.summary import INSTRUCTION, HistorySummary, SummaryNotes, SummaryResult, render_turns
from agentrt.tools.registry import ToolError
from agentrt.tools.workspace import ARTIFACT_DIR, Workspace
from agentrt.validation.structured import ask_structured

BYTES_PER_TOKEN = 3  # code has 3 to 4 characters per token, a Chinese character is 3 bytes
MESSAGE_TOKENS = 5  # role markers around each message
ESTIMATE_MARGIN = 1.15  # new outputs were up to 11% denser than estimated in real runs
PREVIEW_CHARS = 200
MIN_CHARS = 600  # replacing anything shorter would hardly save tokens
MIN_SUMMARY_SHARE = 0.15  # of the prompt limit: older turns smaller than this are not worth a model call
MAX_SUMMARY_TOKENS = 4_000
MAX_SUMMARY_FAILURES = 2  # per run; each one already includes its retries


@dataclass(frozen=True)
class ContextConfig:
    max_tokens: int = 128_000  # prompt and reply together
    reply_share: float = 0.15  # kept free for the reply
    shrink_at: float = 0.75  # of the prompt limit: start replacing outputs
    shrink_to: float = 0.5  # of the prompt limit: stop replacing outputs
    keep_turns: int = 3  # latest model turns whose outputs are replaced only as a last resort
    summarize: bool = True  # let the model condense older turns when replacing outputs is not enough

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
    summarize_until: int | None = None  # if set, summarize history up to here and assemble again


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
        summary: HistorySummary | None = None,
        may_summarize: bool = False,
    ) -> AssembledContext:
        """Build the prompt. `scale` is the provider's token count divided by our estimate for the last prompt.

        With may_summarize the result can be a request to call summarize() first, see summarize_until.
        """
        limit = self._config.prompt_limit
        covered = summary.covers if summary else 0
        notes = summary.render() if summary else None
        history = history[covered:]
        prompt = assemble_messages(system_prompt, task, _view(history, replaced), notes)
        before = tokens = self.estimate(prompt) * scale
        if tokens <= limit * self._config.shrink_at:
            return AssembledContext(prompt, {})

        new: dict[str, str] = {}
        unsaved: dict[str, tuple[str, str]] = {}  # message id -> path and content

        def replace(message: ToolMessage, text: str) -> None:
            nonlocal tokens
            new[message.id] = text
            tokens -= (_tokens(str(message.content)) - _tokens(text)) * scale

        def move_to_file(message: ToolMessage) -> None:
            path = message.artifact if isinstance(message.artifact, str) else None  # the executor already saved it
            if path is None:
                path = f"{ARTIFACT_DIR}/outputs/context-{uuid.uuid4().hex[:8]}.txt"
                unsaved[message.id] = (path, str(message.content))
            replace(message, _preview(str(message.content), f"the full output is in {path}"))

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
            move_to_file(message)
        # Without the earlier notes: they stay, so only new turns make another summary worth it.
        older_tokens = sum(map(message_tokens, _view(older, {**replaced, **new}))) * scale
        worth_it = tokens > target and older_tokens >= limit * MIN_SUMMARY_SHARE
        # The model asks again for an output it never saw, so those go last.
        seen, unseen = _split_recent(recent, 1)
        for part in (seen, unseen):
            for message in sorted(candidates(part), key=lambda m: len(m.content), reverse=True):
                if tokens <= hard_limit:
                    break
                move_to_file(message)

        if may_summarize and older and (worth_it or tokens > hard_limit):
            # Nothing is replaced yet, so the summary request still matches the cached prefix.
            return AssembledContext([], {}, summarize_until=covered + len(older))

        for message_id, (path, content) in unsaved.items():
            try:
                self._workspace.write_artifact(path, content)
            except (OSError, ToolError):
                new[message_id] = _preview(content, "run the tool again if you need it")
        return AssembledContext(
            messages=assemble_messages(system_prompt, task, _view(history, {**replaced, **new}), notes),
            replaced=new,
            shrink=ContextShrink(round(before), round(tokens), superseded, len(new) - superseded) if new else None,
            fits=tokens <= hard_limit,
        )

    def may_summarize(self, history: Sequence[BaseMessage], failed_at: Sequence[int]) -> bool:
        """Not twice for the same history, and no more after repeated failures. failed_at: history lengths."""
        return self._config.summarize and len(failed_at) < MAX_SUMMARY_FAILURES and len(history) not in failed_at

    async def summarize(
        self,
        model: Runnable[LanguageModelInput, AIMessage],
        system_prompt: str,
        task: str,
        history: Sequence[BaseMessage],
        replaced: dict[str, str],
        until: int,
        previous: HistorySummary | None = None,
    ) -> SummaryResult:
        """Condense history[:until]; `until` comes from assemble() and never splits a call from its results.

        `model` should have the same tools bound as for the main calls, else the prefix cache misses.
        """
        covered = previous.covers if previous else 0
        older = history[covered:until]
        notes = previous.render() if previous else None
        view = _view(older, replaced)
        max_tokens = min(MAX_SUMMARY_TOKENS, (sum(map(message_tokens, view)) + _tokens(notes or "")) // 2)
        max_chars = max_tokens * BYTES_PER_TOKEN

        def check(value: SummaryNotes) -> str | None:
            if not value.work_done and not value.key_findings:
                return "work_done and key_findings are both empty"
            size = sum(len(n.encode("utf-8")) for n in [*value.work_done, *value.key_findings, *value.open_questions])
            return f"the notes are {size:,} characters long, the limit is {max_chars:,}" if size > max_chars else None

        later = f" and the latest {self._config.keep_turns} turns"
        try:
            answer = await ask_structured(
                model,
                assemble_messages(system_prompt, task, view, notes),
                INSTRUCTION.format(max_chars=max_chars, later=later),
                SummaryNotes,
                check,
            )
        except Exception as exc:  # the main call will show whether the provider is really down
            return SummaryResult(None, errors=[f"{type(exc).__name__}: {exc}"])
        if answer.value is None:
            return SummaryResult(None, answer.replies, answer.errors)

        first_turn = previous.turns + 1 if previous else 1
        turns = first_turn - 1 + sum(isinstance(m, AIMessage) for m in older)
        archives = previous.archives if previous else ()
        path = f"{ARTIFACT_DIR}/history/turns-{first_turn}-{turns}.txt"
        try:
            self._workspace.write_artifact(path, render_turns(older, first_turn))
            archives = (*archives, path)
        except (OSError, ToolError):
            pass
        return SummaryResult(HistorySummary(until, turns, answer.value, archives), answer.replies, answer.errors)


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


def _preview(content: str, where: str) -> str:
    return f"{content[:PREVIEW_CHARS]}\n... [shortened to save context; {where}]"


def _tokens(text: str) -> int:
    return len(text.encode("utf-8", errors="replace")) // BYTES_PER_TOKEN
