"""A small MCP server covering the cases the adapter has to handle.

Runs over stdio, or over HTTP when given a port.
"""

import asyncio
import os
import sys

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import ToolAnnotations

mcp = FastMCP("test")
READ_ONLY = ToolAnnotations(readOnlyHint=True)
count = 0


@mcp.tool(annotations=READ_ONLY)
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool(annotations=ToolAnnotations(destructiveHint=False, idempotentHint=True))
def echo(runtime: str) -> str:
    """Return the argument; its name collides with one the LangChain adapter reserves."""
    return runtime


@mcp.tool(name="counter.next")
def counter_next() -> int:
    """Count calls within one session."""
    global count
    count += 1
    return count


@mcp.tool()
def fail() -> str:
    """Always fail."""
    raise ValueError("no such record")


@mcp.tool()
async def slow() -> str:
    """Take a long time."""
    await asyncio.sleep(30)
    return "late"


@mcp.tool()
def big() -> str:
    """Return a lot of text."""
    return "x" * 50_000


@mcp.tool()
def picture() -> Image:
    """Return an image."""
    return Image(data=b"not really a png", format="png")


@mcp.tool()
def env(name: str) -> str:
    """Read an environment variable."""
    return os.environ.get(name, "(unset)")


@mcp.tool()
def crash() -> str:
    """Kill the server process."""
    os._exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mcp.settings.port = int(sys.argv[1])
        mcp.run("streamable-http")
    else:
        mcp.run()
