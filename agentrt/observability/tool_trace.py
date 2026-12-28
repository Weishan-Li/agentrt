"""One record per tool call. Kept in run state; M6 exports them as OpenTelemetry spans."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

MAX_ARGS_CHARS = 200


class ToolStatus(StrEnum):
    SUCCESS = "success"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGS = "invalid_args"
    REJECTED = "rejected"  # the tool refused the request (ToolError)
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass(frozen=True)
class ToolTrace:
    call_id: str
    tool: str
    args_summary: str
    caller: str
    status: ToolStatus
    started_at: str  # ISO 8601, UTC
    duration_s: float
    retries: int = 0
    fallback_used: bool = False
    output_bytes: int = 0  # full output, before offloading
    offloaded_to: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def summarize_args(args: Any) -> str:
    text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_ARGS_CHARS else text[:MAX_ARGS_CHARS] + "..."
