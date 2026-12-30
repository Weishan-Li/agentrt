from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from agentrt.context import ContextShrink, HistorySummary
from agentrt.observability import ToolTrace, Usage
from agentrt.validation import CheckResult


class RunStatus(StrEnum):
    RUNNING = "running"
    DONE = "done"  # the model stopped calling tools, and the result check passed if there is one
    STEP_LIMIT = "step_limit"  # step budget used up
    CONTEXT_LIMIT = "context_limit"  # the prompt cannot be made small enough
    CHECK_FAILED = "check_failed"  # the result was still rejected when the budget ran out


class AgentState(TypedDict, total=False):
    task: str
    # Working zone: model replies and tool results, accumulated across turns.
    messages: Annotated[list[BaseMessage], add_messages]
    # What the model sees this turn; rebuilt by assemble_context every turn.
    prompt: list[BaseMessage]
    # Tool outputs the model no longer sees in full: message id -> what it sees instead.
    replaced: Annotated[dict[str, str], operator.or_]
    # The provider's token count of the last prompt divided by our estimate.
    token_scale: float
    # Replaces the oldest messages in the prompt; `messages` itself keeps everything.
    summary: HistorySummary
    # Set by assemble_context when the history up to this message must be summarized first.
    summarize_until: int | None
    # Length of the history at each failed summary.
    summary_failures: Annotated[list[int], operator.add]
    summary_errors: list[str]  # why attempts of the latest summary were rejected
    context_shrinks: Annotated[list[ContextShrink], operator.add]
    # One entry per result check, in order; all but the last were sent back to the model.
    checks: Annotated[list[CheckResult], operator.add]
    step: int
    status: RunStatus
    # Summed over every model call in the run.
    usage: Annotated[Usage, operator.add]
    # One entry per tool call, in call order; after each turn's own calls follow those of its sub-agents.
    tool_traces: Annotated[list[ToolTrace], operator.add]
