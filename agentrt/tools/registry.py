"""Tool registry: the single place where tools are declared.

A tool that is not registered cannot be called, and a declaration that is
incomplete or contradictory fails at startup rather than in the middle of a run.
Execution (validation, timeouts, retries, tracing) lives in executor.py.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentrt.tools.schema import ArgsSchema, check_schema, to_json_schema

ToolFn = Callable[..., Awaitable[str]]

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")  # what OpenAI-compatible APIs accept


class ToolRegistrationError(ValueError):
    """A tool declaration is invalid; raised at startup."""


class ToolError(ValueError):
    """The request cannot succeed as asked (bad path, no match, ...).

    The message goes back to the model. Never retried: the same call would fail again.
    """


class ToolUnavailable(RuntimeError):
    """The primary implementation cannot run here (e.g. missing binary); go straight to the fallback."""


class Risk(StrEnum):
    READ_ONLY = "read_only"  # may run concurrently with other read-only calls
    WRITE = "write"
    DANGEROUS = "dangerous"


class ToolArgs(BaseModel):
    """Base class for tool argument schemas; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1
    base_delay: float = 0.5
    max_delay: float = 8.0

    def delay(self, failures: int) -> float:
        """Seconds to wait after the given number of failures (1, 2, ...)."""
        return min(self.base_delay * 2 ** (failures - 1), self.max_delay)


NO_RETRY = RetryPolicy(max_attempts=1)
DEFAULT_RETRY = RetryPolicy(max_attempts=3)


def default_retry(idempotent: bool) -> RetryPolicy:
    return DEFAULT_RETRY if idempotent else NO_RETRY


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: ArgsSchema
    fn: ToolFn
    risk: Risk
    idempotent: bool
    timeout: float
    retry: RetryPolicy
    fallback: ToolFn | None = None
    roles: frozenset[str] | None = None  # None: visible to every role

    def visible_to(self, role: str) -> bool:
        return self.roles is None or role in self.roles

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": to_json_schema(self.args_schema),
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def tool(
        self,
        *,
        args: type[BaseModel],
        risk: Risk,
        idempotent: bool,
        timeout: float = 30.0,
        retry: RetryPolicy | None = None,
        fallback: ToolFn | None = None,
        roles: Iterable[str] | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[[ToolFn], ToolFn]:
        """Register an async function as a tool; its docstring is the description unless one is given."""

        def register(fn: ToolFn) -> ToolFn:
            self.register(
                ToolSpec(
                    name=name or fn.__name__,
                    description=description or inspect.getdoc(fn) or "",
                    args_schema=args,
                    fn=fn,
                    risk=risk,
                    idempotent=idempotent,
                    timeout=timeout,
                    retry=retry or default_retry(idempotent),
                    fallback=fallback,
                    roles=None if roles is None else frozenset(roles),
                )
            )
            return fn

        return register

    def register(self, spec: ToolSpec) -> None:
        def fail(reason: str) -> None:
            raise ToolRegistrationError(f"tool {spec.name!r}: {reason}")

        if not _NAME.fullmatch(spec.name):
            fail("name must be 1-64 letters, digits, '_' or '-'")
        if spec.name in self._specs:
            fail("already registered")
        if not spec.description.strip():
            fail("missing description (docstring)")
        if problem := check_schema(spec.args_schema):
            fail(problem)
        if spec.timeout <= 0:
            fail("timeout must be positive")
        if spec.retry.max_attempts < 1:
            fail("retry.max_attempts must be at least 1")
        if spec.retry.max_attempts > 1 and not spec.idempotent:
            fail("only idempotent tools may be retried")
        for fn in filter(None, (spec.fn, spec.fallback)):
            if not inspect.iscoroutinefunction(fn):
                fail(f"{fn.__name__} must be an async function")
            if isinstance(spec.args_schema, dict):
                continue  # external tools take whatever their JSON Schema allows
            if set(inspect.signature(fn).parameters) != set(spec.args_schema.model_fields):
                fail(f"parameters of {fn.__name__} do not match the args schema")
        self._specs[spec.name] = spec

    def for_role(self, role: str) -> dict[str, ToolSpec]:
        return {name: spec for name, spec in self._specs.items() if spec.visible_to(role)}
