"""Tool execution: every call the model makes goes through ToolExecutor.

Per call: look up -> validate -> run with timeout -> retry (idempotent only)
-> fallback -> offload large output -> trace. Failures become structured
messages for the model; they never propagate up the graph.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from agentrt.observability import ToolStatus, ToolTrace, summarize_args
from agentrt.tools.registry import Risk, ToolError, ToolFn, ToolRegistry, ToolSpec, ToolUnavailable
from agentrt.tools.schema import InvalidArguments, parse_args
from agentrt.tools.workspace import ARTIFACT_DIR, Workspace

MAX_OUTPUT_BYTES = 20 * 1024
PREVIEW_CHARS = 2_000  # kept from each end of an offloaded output


@dataclass(frozen=True)
class _Outcome:
    status: ToolStatus
    content: str
    retries: int = 0
    fallback_used: bool = False


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        workspace: Workspace,
        role: str = "main",
        caller: str = "local",
        max_output_bytes: int = MAX_OUTPUT_BYTES,
        read_only: bool = False,
    ):
        """With read_only every other tool is unknown to this executor, whatever its roles say."""
        self._specs = {
            name: spec for name, spec in registry.for_role(role).items() if not read_only or spec.risk is Risk.READ_ONLY
        }
        self._workspace = workspace
        self._caller = caller
        self._max_output_bytes = max_output_bytes

    def schemas(self) -> list[dict[str, Any]]:
        """Tool definitions to bind to the model: only what this role may see."""
        return [spec.schema() for spec in self._specs.values()]

    async def execute(self, message: AIMessage) -> tuple[list[ToolMessage], list[ToolTrace]]:
        """Run all tool calls of one model reply; results keep the call order.

        Neighbouring read-only calls run concurrently. Any other call is a barrier,
        so a read placed after a write always sees its effect.
        """
        results: list[tuple[ToolMessage, ToolTrace]] = []
        batch: list[Any] = []
        for call in message.tool_calls:
            spec = self._specs.get(call["name"])
            if spec is not None and spec.risk is Risk.READ_ONLY:
                batch.append(call)
                continue
            results += await self._run_batch(batch)
            batch = []
            results.append(await self._run(call))
        results += await self._run_batch(batch)

        # Arguments that were not even valid JSON; the API requires a reply to each call.
        for bad in message.invalid_tool_calls:
            outcome = _Outcome(
                ToolStatus.INVALID_ARGS,
                f"arguments are not valid JSON: {bad.get('error') or 'could not be parsed'}",
            )
            results.append(self._finish(bad, bad.get("args") or "", outcome, _now(), 0.0))
        return [m for m, _ in results], [t for _, t in results]

    async def _run_batch(self, calls: Sequence[Any]) -> list[tuple[ToolMessage, ToolTrace]]:
        return list(await asyncio.gather(*(self._run(call) for call in calls)))

    async def _run(self, call: Any) -> tuple[ToolMessage, ToolTrace]:
        started_at, start = _now(), time.perf_counter()
        outcome = await self._outcome(call["name"], call["args"])
        return self._finish(call, call["args"], outcome, started_at, time.perf_counter() - start)

    async def _outcome(self, name: str, args: dict[str, Any]) -> _Outcome:
        spec = self._specs.get(name)
        if spec is None:
            available = ", ".join(self._specs) or "none"
            return _Outcome(ToolStatus.UNKNOWN_TOOL, f"unknown tool: {name}. Available tools: {available}")
        try:
            kwargs = parse_args(spec.args_schema, args)
        except InvalidArguments as exc:
            return _Outcome(ToolStatus.INVALID_ARGS, f"invalid arguments, the tool was not run:\n{exc}")

        outcome = await self._attempts(spec, kwargs)
        if outcome.status in (ToolStatus.TIMEOUT, ToolStatus.ERROR) and spec.fallback is not None:
            fallback = await self._once(spec, spec.fallback, kwargs)
            if fallback.status is ToolStatus.SUCCESS or fallback.status is ToolStatus.REJECTED:
                return _Outcome(fallback.status, fallback.content, outcome.retries, True)
            content = f"{outcome.content}\nfallback also failed: {fallback.content}"
            return _Outcome(outcome.status, content, outcome.retries, True)
        return outcome

    async def _attempts(self, spec: ToolSpec, kwargs: dict[str, Any]) -> _Outcome:
        failures = 0
        while True:
            try:
                outcome = await self._once(spec, spec.fn, kwargs)
            except ToolUnavailable as exc:
                return _Outcome(ToolStatus.ERROR, f"unavailable: {exc}", retries=failures)
            if outcome.status not in (ToolStatus.TIMEOUT, ToolStatus.ERROR):
                return _Outcome(outcome.status, outcome.content, retries=failures)
            failures += 1
            if failures >= spec.retry.max_attempts:
                return _Outcome(outcome.status, outcome.content, retries=failures - 1)
            await asyncio.sleep(spec.retry.delay(failures))

    async def _once(self, spec: ToolSpec, fn: ToolFn, kwargs: dict[str, Any]) -> _Outcome:
        try:
            async with asyncio.timeout(spec.timeout):
                return _Outcome(ToolStatus.SUCCESS, str(await fn(**kwargs)))
        except ToolError as exc:
            return _Outcome(ToolStatus.REJECTED, str(exc))
        except TimeoutError:
            note = "" if spec.idempotent else "; it may have partly taken effect, check before trying again"
            return _Outcome(ToolStatus.TIMEOUT, f"timed out after {spec.timeout:g}s{note}")
        except ToolUnavailable as exc:
            if fn is spec.fn:
                raise
            return _Outcome(ToolStatus.ERROR, f"unavailable: {exc}")
        except Exception as exc:
            return _Outcome(ToolStatus.ERROR, f"{type(exc).__name__}: {exc}")

    def _finish(
        self, call: Any, args: Any, outcome: _Outcome, started_at: str, duration: float
    ) -> tuple[ToolMessage, ToolTrace]:
        name = call.get("name") or "unknown"
        ok = outcome.status is ToolStatus.SUCCESS
        content = outcome.content
        if not ok:
            retried = f", retries={outcome.retries}" if outcome.retries else ""
            content = f"[{outcome.status}{retried}] {content}"
        size = len(content.encode("utf-8", errors="replace"))
        content, offloaded_to = self._offload(name, content, size)
        message = ToolMessage(
            content=content,
            tool_call_id=call["id"],
            name=name,
            status="success" if ok else "error",
            artifact=offloaded_to,  # not sent to the model
        )
        trace = ToolTrace(
            call_id=call["id"],
            tool=name,
            args_summary=summarize_args(args),
            caller=self._caller,
            status=outcome.status,
            started_at=started_at,
            duration_s=round(duration, 4),
            retries=outcome.retries,
            fallback_used=outcome.fallback_used,
            output_bytes=size,
            offloaded_to=offloaded_to,
        )
        return message, trace

    def _offload(self, name: str, content: str, size: int) -> tuple[str, str | None]:
        """Write oversized output to a file and return a preview that points to it."""
        if size <= self._max_output_bytes:
            return content, None
        head, tail = content[:PREVIEW_CHARS], content[-PREVIEW_CHARS:]
        # The name is only used when it is a registered tool; otherwise it is model-supplied text.
        stem = name if name in self._specs else "output"
        rel_path = f"{ARTIFACT_DIR}/outputs/{stem}-{uuid.uuid4().hex[:8]}.txt"
        try:
            self._workspace.write_artifact(rel_path, content)
            where = f"full output saved to {rel_path}; use read_file with start_line/end_line or grep on it"
        except (OSError, ToolError) as exc:
            rel_path, where = None, f"full output could not be saved: {exc}"
        omitted = f"... [{size:,} bytes in total, middle omitted; {where}] ..."
        return f"{head}\n{omitted}\n{tail}", rel_path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

