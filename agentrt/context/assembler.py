"""Context assembly: decides what the model sees on each turn.

Fixed order, so the stable prefix can hit server-side prefix caching:
system zone -> task zone -> summary of older turns, if any -> working zone (conversation so far).
manager.py keeps the result within a token budget; M5 adds the memory zone.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage


def assemble_messages(
    system_prompt: str, task: str, history: Sequence[BaseMessage], summary: str | None = None
) -> list[BaseMessage]:
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"<task>\n{task}\n</task>"),
        *([HumanMessage(content=summary)] if summary else []),
        *history,
    ]
