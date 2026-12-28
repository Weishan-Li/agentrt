"""External MCP servers: their tools are registered like any other tool.

They therefore get the same validation, timeouts, retries, output handling and
tracing. What a server says about its own tools is not trusted by default: every
tool counts as dangerous (never concurrent, never retried) unless the config
sets trustAnnotations for that server.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.sessions import create_session
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession
from mcp.types import CallToolResult, EmbeddedResource, TextContent, TextResourceContents
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic.alias_generators import to_camel

from agentrt.tools.registry import Risk, ToolError, ToolFn, ToolRegistry, ToolSpec, default_retry

CONNECT_TIMEOUT = 60.0  # a first npx/uvx start may have to install the server
_VARIABLE = re.compile(r"\$\{(\w+)\}")


class McpError(RuntimeError):
    """The MCP config is invalid or a server could not be reached; raised at startup."""


class McpServerConfig(BaseModel):
    """One entry of "mcpServers". The first group of fields is the format other MCP clients use."""

    model_config = ConfigDict(extra="forbid", alias_generator=to_camel, populate_by_name=True)

    type: Literal["stdio", "http", "streamable-http", "sse"] | None = None
    command: str | None = None
    args: list[str] = []
    env: dict[str, str] = {}
    cwd: str | None = None  # default: where agentrt was started
    url: str | None = None
    headers: dict[str, str] = {}

    tools: list[str] | None = None  # only register these; None: all
    timeout: float = Field(60.0, gt=0)  # seconds per call
    roles: list[str] | None = None
    trust_annotations: bool = False

    @model_validator(mode="after")
    def _one_transport(self) -> "McpServerConfig":
        if (self.command is None) == (self.url is None):
            raise ValueError("set either command (local server) or url (remote server)")
        if self.type is not None and (self.type == "stdio") != (self.command is not None):
            raise ValueError(f"type {self.type!r} does not fit the other settings")
        return self


class McpConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", alias_generator=to_camel, populate_by_name=True)

    mcp_servers: dict[str, McpServerConfig]

    @classmethod
    def load(cls, path: Path) -> "McpConfig":
        try:
            return cls.model_validate_json(path.read_bytes())
        except OSError as exc:
            raise McpError(f"cannot read MCP config: {exc}") from exc
        except ValidationError as exc:
            problems = "\n".join(
                f"- {'.'.join(map(str, e['loc'])) or '(file)'}: {e['msg']}"
                for e in exc.errors(include_url=False, include_input=False)
            )
            raise McpError(f"invalid MCP config {path}:\n{problems}") from exc


@asynccontextmanager
async def connect_mcp_servers(
    registry: ToolRegistry, servers: dict[str, McpServerConfig], workspace_root: Path
) -> AsyncIterator[None]:
    """Connect to every server and register its tools; sessions stay open inside the block.

    A server that cannot be reached fails here, before the model is called.
    """
    try:
        async with AsyncExitStack() as stack:
            for name, config in servers.items():
                connection = _connection(name, config, workspace_root)
                try:
                    async with asyncio.timeout(CONNECT_TIMEOUT):
                        session = await stack.enter_async_context(create_session(connection))
                        await session.initialize()
                        tools = await load_mcp_tools(session)
                except Exception as exc:
                    raise McpError(f"MCP server {name!r}: could not connect: {_describe(_unwrap(exc))}") from exc
                _register(registry, name, config, session, tools)
            yield
    except BaseExceptionGroup as group:
        # The MCP client's task groups wrap whatever is raised while a session is open.
        cause = _unwrap(group)
        if isinstance(cause, BaseExceptionGroup):
            raise
        raise cause from cause.__cause__


def _register(
    registry: ToolRegistry, server: str, config: McpServerConfig, session: ClientSession, tools: list[BaseTool]
) -> None:
    if config.tools is not None:
        missing = set(config.tools) - {t.name for t in tools}
        if missing:
            raise McpError(f"MCP server {server!r} has no tool named {', '.join(sorted(missing))}")
        tools = [t for t in tools if t.name in config.tools]
    for tool in tools:
        risk, idempotent = _classify(tool.metadata or {}) if config.trust_annotations else (Risk.DANGEROUS, False)
        registry.register(
            ToolSpec(
                # MCP names may contain characters the model API rejects, such as dots.
                name=re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server}_{tool.name}")[:64],
                description=tool.description or f"{tool.name} (from MCP server {server})",
                args_schema=tool.args_schema,
                fn=_caller(session, tool.name),
                risk=risk,
                idempotent=idempotent,
                timeout=config.timeout,
                retry=default_retry(idempotent),
                roles=None if config.roles is None else frozenset(config.roles),
            )
        )


def _classify(hints: dict[str, Any]) -> tuple[Risk, bool]:
    """Map MCP annotations to (risk, idempotent), with the protocol's cautious defaults."""
    if hints.get("readOnlyHint"):
        return Risk.READ_ONLY, True
    risk = Risk.WRITE if hints.get("destructiveHint") is False else Risk.DANGEROUS
    return risk, bool(hints.get("idempotentHint"))


def _caller(session: ClientSession, tool_name: str) -> ToolFn:
    async def call(**kwargs: Any) -> str:
        result = await session.call_tool(tool_name, kwargs)
        text = _to_text(result)
        if result.isError:
            raise ToolError(text or "the MCP server reported an error without details")
        return text or "(no output)"

    return call


def _to_text(result: CallToolResult) -> str:
    parts = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, EmbeddedResource) and isinstance(block.resource, TextResourceContents):
            parts.append(block.resource.text)
        else:
            parts.append(f"[{block.type} content omitted]")
    if not parts and result.structuredContent is not None:
        return json.dumps(result.structuredContent, ensure_ascii=False)
    return "\n".join(parts)


def _connection(name: str, config: McpServerConfig, workspace_root: Path) -> dict[str, Any]:
    def expand(text: str) -> str:
        def value(match: re.Match[str]) -> str:
            variable = match.group(1)
            if variable == "WORKSPACE":
                return str(workspace_root)
            if variable not in os.environ:
                raise McpError(f"MCP server {name!r}: environment variable {variable} is not set")
            return os.environ[variable]

        return _VARIABLE.sub(value, text)

    if config.command is not None:
        # The adapter passes on only a few system variables, so the server does not
        # see the runtime's API key unless the config names it.
        return {
            "transport": "stdio",
            "command": config.command,
            "args": [expand(a) for a in config.args],
            "env": {k: expand(v) for k, v in config.env.items()},
            "cwd": None if config.cwd is None else expand(config.cwd),
        }
    return {
        "transport": "sse" if config.type == "sse" else "streamable_http",
        "url": config.url,
        "headers": {k: expand(v) for k, v in config.headers.items()},
    }


def _unwrap(exc: BaseException) -> BaseException:
    """Strip exception groups that hold a single exception."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


def _describe(exc: BaseException) -> str:
    if isinstance(exc, TimeoutError):
        return f"no answer within {CONNECT_TIMEOUT:g}s"
    return f"{type(exc).__name__}: {exc}"
