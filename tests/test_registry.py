from __future__ import annotations

import pytest

from agentrt.tools import RetryPolicy, Risk, ToolArgs, ToolExecutor, ToolRegistrationError, ToolRegistry, Workspace
from conftest import tool_call


class PathArgs(ToolArgs):
    path: str


def declare(registry: ToolRegistry, **overrides):
    options = {"args": PathArgs, "risk": Risk.READ_ONLY, "idempotent": True, **overrides}

    async def show(path: str) -> str:
        """Show a path."""
        return path

    registry.tool(**options)(show)


def test_duplicate_name_is_rejected():
    registry = ToolRegistry()
    declare(registry)
    with pytest.raises(ToolRegistrationError, match="already registered"):
        declare(registry)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"args": None}, "args schema"),
        ({"args": dict}, "args schema"),
        ({"name": "has space"}, "name must be"),
        ({"timeout": 0}, "timeout"),
        ({"idempotent": False, "retry": RetryPolicy(max_attempts=2)}, "only idempotent"),
    ],
)
def test_bad_declarations_fail_at_registration(overrides, reason):
    with pytest.raises(ToolRegistrationError, match=reason):
        declare(ToolRegistry(), **overrides)


def test_missing_description_is_rejected():
    async def show(path: str) -> str:
        return path

    with pytest.raises(ToolRegistrationError, match="missing description"):
        ToolRegistry().tool(args=PathArgs, risk=Risk.READ_ONLY, idempotent=True)(show)


def test_signature_must_match_schema():
    async def show(file: str) -> str:
        """Show a path."""
        return file

    with pytest.raises(ToolRegistrationError, match="do not match"):
        ToolRegistry().tool(args=PathArgs, risk=Risk.READ_ONLY, idempotent=True)(show)


async def test_role_filter_hides_the_tool_and_blocks_the_call(tmp_path):
    registry = ToolRegistry()
    declare(registry, name="everyone")
    declare(registry, name="main_only", roles=["main"])

    explorer = ToolExecutor(registry, Workspace(tmp_path), role="explorer")
    assert [s["function"]["name"] for s in explorer.schemas()] == ["everyone"]
    [message], [trace] = await explorer.execute(tool_call("main_only", "c1", path="x"))
    assert message.status == "error" and trace.status == "unknown_tool"

    main = ToolExecutor(registry, Workspace(tmp_path), role="main")
    assert len(main.schemas()) == 2


def test_schema_sent_to_the_model_describes_the_arguments():
    registry = ToolRegistry()
    declare(registry)
    function = registry.for_role("main")["show"].schema()["function"]
    assert function["description"] == "Show a path."
    assert function["parameters"]["required"] == ["path"]
    assert function["parameters"]["additionalProperties"] is False
