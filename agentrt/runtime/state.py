from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from agentrt.observability import ToolTrace, Usage


class RunStatus(StrEnum):
    RUNNING = "running"
    DONE = "done"  # the model stopped calling tools
    STEP_LIMIT = "step_limit"  # step budget used up


class AgentState(TypedDict, total=False):
    task: str
    # Working zone: model replies and tool results, accumulated across turns.
    messages: Annotated[list[BaseMessage], add_messages]
    # What the model sees this turn; rebuilt by assemble_context every turn.
    prompt: list[BaseMessage]
    step: int
    status: RunStatus
    # Summed over every model call in the run.
    usage: Annotated[Usage, operator.add]
    # One entry per tool call, in call order.
    tool_traces: Annotated[list[ToolTrace], operator.add]
