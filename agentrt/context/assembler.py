"""Context assembly: decides what the model sees on each turn.

Fixed order, so the stable prefix can hit server-side prefix caching:
system zone -> task zone -> working zone (conversation so far).
M2 adds the token budget, history filtering, compaction and the memory zone.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage


def assemble_messages(
    system_prompt: str, task: str, history: Sequence[BaseMessage]
) -> list[BaseMessage]:
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"<task>\n{task}\n</task>"),
        *history,
    ]
