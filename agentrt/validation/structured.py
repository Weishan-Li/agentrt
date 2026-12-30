"""Asks a model for JSON that matches a Pydantic model; a reply that does not is sent back with the reason."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

MAX_RETRIES = 2


@dataclass(frozen=True)
class StructuredReply[T: BaseModel]:
    value: T | None  # None: no attempt gave a valid reply
    replies: list[AIMessage] = field(default_factory=list)  # every attempt, for the usage
    errors: list[str] = field(default_factory=list)


async def ask_structured[T: BaseModel](
    model: Runnable[LanguageModelInput, AIMessage],
    messages: Sequence[BaseMessage],
    instruction: str,
    schema: type[T],
    check: Callable[[T], str | None] = lambda value: None,
    max_retries: int = MAX_RETRIES,
) -> StructuredReply[T]:
    """`check` returns what is wrong with a value that has the right form, or None."""
    instruction += (
        "\n\nReply with one JSON object and nothing else. Do not call tools. The object must match this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    replies: list[AIMessage] = []
    errors: list[str] = []
    for _ in range(max_retries + 1):
        # The bad reply itself is left out: it may hold tool calls, which would need results.
        retry = f"\n\nYour previous reply was rejected: {errors[-1]}" if errors else ""
        reply = await model.ainvoke([*messages, HumanMessage(instruction + retry)])
        replies.append(reply)
        value, error = _parse(reply, schema)
        if value is not None:
            error = check(value)
        if error is None:
            return StructuredReply(value, replies, errors)
        errors.append(error)
    return StructuredReply(None, replies, errors)


def _parse[T: BaseModel](reply: AIMessage, schema: type[T]) -> tuple[T | None, str | None]:
    if reply.tool_calls or reply.invalid_tool_calls:
        return None, "it called a tool instead of giving the JSON object"
    text = str(reply.text)
    start, end = text.find("{"), text.rfind("}")  # there may be a code fence or a sentence around it
    if start < 0 or end < start:
        return None, "it contains no JSON object"
    try:
        return schema.model_validate_json(text[start : end + 1]), None
    except ValidationError as exc:
        return None, "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'reply'}: {error['msg']}" for error in exc.errors()[:5]
        )
