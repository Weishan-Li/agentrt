"""Command-line entry: agentrt run --repo PATH --task "..."."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from agentrt.context import ContextConfig, ContextManager, ContextShrink
from agentrt.models import ModelConfig, build_chat_model
from agentrt.observability import Pricing, ToolTrace, Usage, pricing_for
from agentrt.runtime import ExploreConfig, Explorer, RunStatus, build_graph
from agentrt.sandbox import CommandRunner, DockerSandbox, HostRunner, SandboxConfig, SandboxError
from agentrt.sandbox.docker import DEFAULT_IMAGE, PYPI_HOSTS
from agentrt.tools import (
    McpConfig,
    McpError,
    ToolExecutor,
    ToolRegistrationError,
    Workspace,
    connect_mcp_servers,
    make_basic_tools,
)
from agentrt.validation import CheckResult, ResultValidator, ValidationConfig, ValidationError

DEFAULT_PROMPT = Path(__file__).resolve().parents[1] / "examples" / "coding_agent" / "system_prompt.md"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader; existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _preview(text: str, limit: int = 300) -> str:
    text = text.strip().replace("\n", " | ")
    return text if len(text) <= limit else text[:limit] + " ..."


def _format_usage(u: Usage, pricing: Pricing | None) -> str:
    text = (
        f"in={u.input_tokens:,} (cache hit {u.cache_hit_rate:.0%}) "
        f"out={u.output_tokens:,}" + (f" (reasoning {u.reasoning_tokens:,})" if u.reasoning_tokens else "")
    )
    if pricing is not None and u.cost is not None:
        text += f" cost={u.cost:.4f} {pricing.currency}"
    return text


def _format_trace(t: ToolTrace) -> str:
    text = f"{t.tool} {t.status} {t.duration_s:.2f}s"
    if t.retries:
        text += f" retries={t.retries}"
    if t.fallback_used:
        text += " fallback"
    if t.offloaded_to:
        text += f" saved={t.offloaded_to}"
    return text


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    steps: int
    model: str
    usage: Usage
    pricing: Pricing | None
    tool_traces: list[ToolTrace]
    # Backend configurations the provider reported. A new one can mean a new model behind the same name.
    fingerprints: list[str]
    context_shrinks: list[ContextShrink]
    largest_prompt: int  # tokens, as counted by the provider; without summary requests
    checks: list[CheckResult]  # empty without validation
    summaries: int  # times older turns were condensed by the model
    failed_summaries: int


async def run(
    repo: Path,
    task: str,
    system_prompt: str,
    max_steps: int,
    trace_file: Path | None = None,
    mcp_file: Path | None = None,
    sandbox: SandboxConfig | None = None,
    log: Callable[[str], None] = print,
    command_timeout: float = 120.0,
    context: ContextConfig | None = ContextConfig(),
    validation: ValidationConfig | None = None,
    explore: ExploreConfig | None = None,
) -> RunResult:
    """Run the agent on a repository. context=None sends the whole history every turn.

    validation=None takes the model's word for it when it says the task is done.
    explore adds a tool that searches the repository in a sub-agent.
    """
    config = ModelConfig.from_env()
    pricing = pricing_for(config.model)
    workspace = Workspace(repo)
    servers = McpConfig.load(mcp_file).mcp_servers if mcp_file else {}
    async with AsyncExitStack() as stack:
        if sandbox is None:
            log("[sandbox] off: commands run on this machine")
            runner = HostRunner(workspace.root)
        else:
            log(f"[sandbox] starting {sandbox.image}" + (f", setup: {sandbox.setup}" if sandbox.setup else ""))
            runner = await stack.enter_async_context(DockerSandbox(workspace.root, sandbox))
        registry = make_basic_tools(workspace, runner, command_timeout)
        await stack.enter_async_context(connect_mcp_servers(registry, servers, workspace.root))
        model = build_chat_model(config)
        user = getpass.getuser()
        explorer = Explorer(explore, model, registry, workspace, user, pricing, context) if explore else None
        tools = ToolExecutor(registry, workspace, caller=user)
        manager = ContextManager(context, workspace, tools.schemas()) if context else None
        validator = await _start_validator(validation, workspace, runner, log) if validation else None
        if validator:
            stack.callback(validator.close)
        graph = build_graph(
            model, tools, system_prompt, max_steps=max_steps, pricing=pricing, context=manager,
            validator=validator, explorer=explorer,
        )
        return await _stream(graph, task, max_steps, config.model, pricing, trace_file, log)


async def _start_validator(
    config: ValidationConfig, workspace: Workspace, runner: CommandRunner, log: Callable[[str], None]
) -> ResultValidator:
    if config.test_command:
        log(f"[check] running the tests before the agent starts: {config.test_command}")
    validator = await ResultValidator.start(config, workspace, runner)
    if validator.known_failures:
        policy = "must pass in the end" if config.require_all_pass else "are not held against the agent"
        log(f"[check] {len(validator.known_failures)} tests already fail and {policy}")
    return validator


async def _stream(
    graph: CompiledStateGraph,
    task: str,
    max_steps: int,
    model_name: str,
    pricing: Pricing | None,
    trace_file: Path | None,
    log: Callable[[str], None],
) -> RunResult:
    """Run the graph, logging each step and a summary."""
    final: dict = {}
    total = Usage()
    traces: list[ToolTrace] = []
    fingerprints: set[str] = set()
    shrinks: list[ContextShrink] = []
    largest_prompt = 0
    checks: list[CheckResult] = []
    summaries = failed_summaries = 0
    if trace_file is not None:
        trace_file.write_text("", encoding="utf-8")
    async for update in graph.astream(
        {"task": task, "messages": [], "step": 0},
        config={"recursion_limit": max_steps * 6 + 10},
        stream_mode="updates",
    ):
        for node, delta in update.items():
            delta = delta or {}
            final.update({k: v for k, v in delta.items() if k in ("status", "step")})
            for shrink in delta.get("context_shrinks", []):
                log(
                    f"[context] about {shrink.tokens_before:,} -> {shrink.tokens_after:,} tokens: "
                    f"{shrink.superseded} outdated outputs dropped, {shrink.moved_to_files} moved to files"
                )
                shrinks.append(shrink)
            for error in delta.get("summary_errors", []):
                log(f"[summary] attempt rejected: {error}")
            if "summary" in delta:
                summaries += 1
                log(f"[summary] the first {delta['summary'].turns} turns were condensed\n{delta['summary'].render()}")
            if "summary_failures" in delta:
                failed_summaries += 1
                log("[summary] failed; the run goes on without")
            for check in delta.get("checks", []):
                checks.append(check)
                log("[check] passed" if check.passed else "[check] rejected\n" + "\n".join(check.problems))
            if "usage" in delta:
                total = total + delta["usage"]
                if node == "call_model":  # a summary's usage may be the sum of several attempts
                    largest_prompt = max(largest_prompt, delta["usage"].input_tokens)
                source = {"summarize_history": "summary", "execute_tools": "explore"}.get(node, "model")
                log(f"[{source}] {_format_usage(delta['usage'], pricing)}")
            results = delta.get("messages", [])
            for i, trace in enumerate(delta.get("tool_traces", [])):
                if i < len(results):
                    log(f"[tool] {_format_trace(trace)}: {_preview(str(results[i].content))}")
                else:
                    log(f"[explore] {_format_trace(trace)}: {trace.args_summary}")
                traces.append(trace)
                if trace_file is not None:
                    with trace_file.open("a", encoding="utf-8") as f:
                        f.write(trace.to_json() + "\n")
            for msg in delta.get("messages", []):
                if isinstance(msg, AIMessage):
                    if fingerprint := msg.response_metadata.get("system_fingerprint"):
                        fingerprints.add(fingerprint)
                    for call in msg.tool_calls:
                        log(f"[call] {call['name']} {call['args']}")
                    if not msg.tool_calls and msg.content:
                        log(f"[agent] {msg.content}")
    status = final.get("status", RunStatus.RUNNING)
    log(f"\nstatus={status} steps={final.get('step', 0)} model={model_name}")
    log(f"usage: {total.calls} calls, {_format_usage(total, pricing)}")
    failed = sum(t.status != "success" for t in traces)
    log(
        f"tools: {len(traces)} calls, {failed} failed, {sum(t.retries for t in traces)} retries, "
        f"{sum(t.fallback_used for t in traces)} fallbacks"
    )
    if checks and checks[-1].known_failures:
        known = checks[-1].known_failures
        log(f"check: {len(known)} tests failed before the run and still do: {_preview(', '.join(known))}")
    if pricing is None:
        log("cost: unknown model price; set AGENTRT_PRICE_INPUT_HIT / _INPUT_MISS / _OUTPUT (per 1M tokens)")
    return RunResult(
        status, final.get("step", 0), model_name, total, pricing, traces, sorted(fingerprints), shrinks, largest_prompt,
        checks, summaries, failed_summaries,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentrt")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run the coding agent on a repository")
    p_run.add_argument("--repo", type=Path, required=True, help="repository to work in")
    p_run.add_argument("--task", required=True, help="task description")
    p_run.add_argument("--system-prompt", type=Path, default=DEFAULT_PROMPT)
    p_run.add_argument("--max-steps", type=int, default=30)
    p_run.add_argument(
        "--context-tokens", type=int, default=ContextConfig.max_tokens, metavar="N",
        help="token budget for prompt and reply; 0 always sends the whole history (default: %(default)s)",
    )
    p_run.add_argument(
        "--no-summary", action="store_true", help="never let the model condense older turns to stay within the budget"
    )
    p_run.add_argument(
        "--explore", action="store_true", help="add a tool that answers broad questions about the repository in a sub-agent"
    )
    p_run.add_argument("--trace", type=Path, help="write one JSON line per tool call to this file")
    p_run.add_argument("--mcp-config", type=Path, help='JSON file with "mcpServers" whose tools the agent may use')
    p_run.add_argument("--image", default=DEFAULT_IMAGE, help="Docker image the commands run in (default: %(default)s)")
    p_run.add_argument("--setup", help="command that installs dependencies before the agent starts, with limited network")
    p_run.add_argument(
        "--allow-host", action="append", metavar="HOST",
        help=f"host the setup command may reach over HTTPS; repeatable (default: {', '.join(PYPI_HOSTS)})",
    )
    p_run.add_argument("--no-sandbox", action="store_true", help="run commands directly on this machine; trusted use only")
    p_check = p_run.add_argument_group(
        "result check", "check the result when the agent says it is done; on with --test or --allow-path"
    )
    p_check.add_argument("--test", metavar="CMD", help="test command, run before the agent starts and at the end")
    p_check.add_argument("--test-timeout", type=float, default=ValidationConfig.test_timeout, metavar="SECONDS")
    p_check.add_argument(
        "--require-all-pass", action="store_true",
        help="also require tests that failed before the run to pass; use it when the task is to fix them",
    )
    p_check.add_argument(
        "--allow-path", action="append", metavar="GLOB",
        help="only files matching this pattern may change, for example 'src/**'; repeatable (default: every file)",
    )
    p_check.add_argument(
        "--allow-test-changes", action="store_true", help="accept changed or deleted tests; use it when the task needs them"
    )
    args = parser.parse_args(argv)
    if args.no_sandbox and (args.setup or args.allow_host):
        parser.error("--setup and --allow-host need the sandbox")
    if args.context_tokens < 0:
        parser.error("--context-tokens must not be negative")
    context = ContextConfig(args.context_tokens, summarize=not args.no_summary) if args.context_tokens else None
    if args.require_all_pass and not args.test:
        parser.error("--require-all-pass needs --test")
    if args.test_timeout <= 0:
        parser.error("--test-timeout must be positive")
    if args.allow_test_changes and not (args.test or args.allow_path):
        parser.error("--allow-test-changes needs --test or --allow-path")
    validation = None
    if args.test or args.allow_path:
        validation = ValidationConfig(
            args.test, args.test_timeout, args.require_all_pass, tuple(args.allow_path or ()), args.allow_test_changes
        )
    sandbox = None
    if not args.no_sandbox:
        sandbox = SandboxConfig(
            image=args.image, setup=args.setup, allowed_hosts=tuple(args.allow_host or PYPI_HOSTS)
        )

    _load_dotenv(Path.cwd() / ".env")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    try:
        result = asyncio.run(
            run(
                args.repo, args.task, system_prompt, args.max_steps, args.trace, args.mcp_config, sandbox,
                context=context, validation=validation,
                explore=ExploreConfig() if args.explore else None,
            )
        )
    except (McpError, SandboxError, ToolRegistrationError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result.status == RunStatus.DONE else 1


if __name__ == "__main__":
    raise SystemExit(main())
