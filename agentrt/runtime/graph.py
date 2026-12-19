"""The main graph.

    START -> assemble_context -> call_model --(tool calls)--> execute_tools -> check_termination
                    ^                 |                                            |
                    |                 +--(no tool calls: DONE)--> END              |
                    +----------------------(continue)------------------------------+
                                                         (STEP_LIMIT) --> END

Each node calls exactly one module, so later milestones can switch modules on
and off for ablation without touching the graph.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentrt.context import assemble_messages
from agentrt.observability import Pricing, usage_from_message
from agentrt.runtime.state import AgentState, RunStatus


def build_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str,
    max_steps: int = 30,
    pricing: Pricing | None = None,
) -> CompiledStateGraph:
    tools_by_name = {t.name: t for t in tools}
    bound_model = model.bind_tools(list(tools))

    async def assemble_context(state: AgentState) -> dict:
        prompt = assemble_messages(system_prompt, state["task"], state.get("messages", []))
        return {"prompt": prompt, "status": RunStatus.RUNNING}

    async def call_model(state: AgentState) -> dict:
        reply = await bound_model.ainvoke(state["prompt"])
        return {"messages": [reply], "usage": usage_from_message(reply, pricing)}

    async def execute_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results: list[ToolMessage] = []
        # M0: sequential. M1 runs read-only tools concurrently via the registry.
        for call in last.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                content, status = f"unknown tool: {call['name']}", "error"
            else:
                try:
                    content, status = str(await tool.ainvoke(call["args"])), "success"
                except Exception as exc:  # errors go back to the model, not up the stack
                    content, status = f"{type(exc).__name__}: {exc}", "error"
            results.append(
                ToolMessage(content=content, tool_call_id=call["id"], name=call["name"], status=status)
            )
        return {"messages": results}

    async def check_termination(state: AgentState) -> dict:
        step = state.get("step", 0) + 1
        status = RunStatus.STEP_LIMIT if step >= max_steps else RunStatus.RUNNING
        return {"step": step, "status": status}

    def after_model(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "execute_tools"
        return "finish"

    async def finish(state: AgentState) -> dict:
        return {"status": RunStatus.DONE}

    def after_check(state: AgentState) -> str:
        return END if state["status"] == RunStatus.STEP_LIMIT else "assemble_context"

    graph = StateGraph(AgentState)
    graph.add_node("assemble_context", assemble_context)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("check_termination", check_termination)
    graph.add_node("finish", finish)
    graph.add_edge(START, "assemble_context")
    graph.add_edge("assemble_context", "call_model")
    graph.add_conditional_edges("call_model", after_model, ["execute_tools", "finish"])
    graph.add_edge("execute_tools", "check_termination")
    graph.add_conditional_edges("check_termination", after_check, ["assemble_context", END])
    graph.add_edge("finish", END)
    return graph.compile()
