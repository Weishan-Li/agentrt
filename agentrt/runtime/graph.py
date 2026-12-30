"""The main graph.

    START -> assemble_context -> call_model --(tool calls)--> execute_tools -> check_termination
                  ^   ^               |                                            |
                  |   |               +--(no tool calls)--> validate_result        |
                  |   +--(rejected: feedback)-------------------+  |               |
                  |                              (DONE, CHECK_FAILED) --> END      |
                  +------------------------(continue)------------------------------+
                                                         (STEP_LIMIT) --> END

assemble_context goes to END (CONTEXT_LIMIT) when the prompt cannot fit its budget, and to
summarize_history and back when older turns must be condensed first.
Without a validator the run is DONE as soon as the model stops calling tools.

Each node calls exactly one module, so later milestones can switch modules on
and off for ablation without touching the graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentrt.context import ContextManager, assemble_messages
from agentrt.observability import Pricing, Usage, usage_from_message
from agentrt.runtime.state import AgentState, RunStatus
from agentrt.tools import ToolExecutor
from agentrt.validation import ResultValidator

if TYPE_CHECKING:
    from agentrt.runtime.explore import Explorer


def build_graph(
    model: BaseChatModel,
    tools: ToolExecutor,
    system_prompt: str,
    max_steps: int = 30,
    pricing: Pricing | None = None,
    context: ContextManager | None = None,
    validator: ResultValidator | None = None,
    explorer: Explorer | None = None,
) -> CompiledStateGraph:
    """Without a context manager the model always gets the whole history."""
    bound_model = model.bind_tools(tools.schemas())

    async def assemble_context(state: AgentState) -> dict:
        history = state.get("messages", [])
        if context is None:
            return {"prompt": assemble_messages(system_prompt, state["task"], history), "status": RunStatus.RUNNING}
        fitted = context.assemble(
            system_prompt, state["task"], history, state.get("replaced", {}), state.get("token_scale", 1.0),
            state.get("summary"), context.may_summarize(history, state.get("summary_failures", [])),
        )
        if fitted.summarize_until is not None:
            return {"summarize_until": fitted.summarize_until, "status": RunStatus.RUNNING}
        return {
            "prompt": fitted.messages,
            "summarize_until": None,
            "replaced": fitted.replaced,
            "context_shrinks": [fitted.shrink] if fitted.shrink else [],
            "status": RunStatus.RUNNING if fitted.fits else RunStatus.CONTEXT_LIMIT,
        }

    async def summarize_history(state: AgentState) -> dict:
        history = state["messages"]
        result = await context.summarize(
            bound_model, system_prompt, state["task"], history, state.get("replaced", {}), state["summarize_until"],
            state.get("summary"),
        )
        usage = sum((usage_from_message(reply, pricing) for reply in result.replies), Usage())
        if result.summary is None:
            return {"usage": usage, "summary_failures": [len(history)], "summary_errors": result.errors}
        return {"usage": usage, "summary": result.summary, "summary_errors": result.errors}

    async def call_model(state: AgentState) -> dict:
        reply = await bound_model.ainvoke(state["prompt"])
        usage = usage_from_message(reply, pricing)
        update: dict = {"messages": [reply], "usage": usage}
        if context is not None and usage.input_tokens:
            update["token_scale"] = usage.input_tokens / context.estimate(state["prompt"])
        return update

    async def execute_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        messages, traces = await tools.execute(last)
        update = {"messages": messages, "tool_traces": traces}
        if explorer is not None:
            usage, nested = explorer.drain()
            if usage.calls:
                update |= {"usage": usage, "tool_traces": [*traces, *nested]}
        return update

    async def check_termination(state: AgentState) -> dict:
        step = state.get("step", 0) + 1
        status = RunStatus.STEP_LIMIT if step >= max_steps else RunStatus.RUNNING
        return {"step": step, "status": status}

    def after_assembly(state: AgentState) -> str:
        if state["status"] == RunStatus.CONTEXT_LIMIT:
            return END
        return "call_model" if state.get("summarize_until") is None else "summarize_history"

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        # A call with malformed JSON is still a call: answer it instead of ending the run.
        if isinstance(last, AIMessage) and (last.tool_calls or last.invalid_tool_calls):
            return "execute_tools"
        return "validate_result"

    async def validate_result(state: AgentState) -> dict:
        if validator is None:
            return {"status": RunStatus.DONE}
        result = await validator.check()
        if result.passed:
            return {"status": RunStatus.DONE, "checks": [result]}
        # A rejection counts as a step, so a model that keeps claiming to be done cannot loop forever.
        step = state.get("step", 0) + 1
        update = {"checks": [result], "step": step}
        if step >= max_steps or len(state.get("checks", [])) >= validator.max_rejections:
            return {**update, "status": RunStatus.CHECK_FAILED}
        return {**update, "status": RunStatus.RUNNING, "messages": [HumanMessage(result.feedback())]}

    def after_validation(state: AgentState) -> str:
        return "assemble_context" if state["status"] == RunStatus.RUNNING else END

    def after_check(state: AgentState) -> str:
        return END if state["status"] == RunStatus.STEP_LIMIT else "assemble_context"

    graph = StateGraph(AgentState)
    graph.add_node("assemble_context", assemble_context)
    graph.add_node("summarize_history", summarize_history)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("check_termination", check_termination)
    graph.add_node("validate_result", validate_result)
    graph.add_edge(START, "assemble_context")
    graph.add_conditional_edges("assemble_context", after_assembly, ["call_model", "summarize_history", END])
    graph.add_edge("summarize_history", "assemble_context")
    graph.add_conditional_edges("call_model", after_model, ["execute_tools", "validate_result"])
    graph.add_edge("execute_tools", "check_termination")
    graph.add_conditional_edges("check_termination", after_check, ["assemble_context", END])
    graph.add_conditional_edges("validate_result", after_validation, ["assemble_context", END])
    return graph.compile()
