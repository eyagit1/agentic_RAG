"""Full LangGraph multi-agent workflow: Orchestrator -> Parallel Agents -> Synthesizer."""

import time
from typing import Any

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agents.doc_agent import doc_agent_node
from src.agents.orchestrator import orchestrator_node
from src.agents.sql_agent import sql_agent_node
from src.agents.synthesizer import synthesizer_node
from src.agents.web_agent import web_agent_node
from src.config import settings
from src.state import AgentState, create_initial_state

_SOURCE_TO_NODE = {
    "doc": "doc_agent",
    "sql": "sql_agent",
    "web": "web_agent",
}


def route_to_agents(state: AgentState) -> list[Send] | str:
    """
    Conditional routing function using LangGraph `Send` for true parallel fan-out.
    - Returns a list of `Send(node_name, state)` so selected agents execute concurrently
      in one superstep, and LangGraph waits for all of them before running `synthesizer`.
    - Returns `"synthesizer"` directly when no specialized agents are needed (direct route).
    """
    selected = state.get("selected_sources") or []
    sends = [
        Send(_SOURCE_TO_NODE[src], state)
        for src in selected
        if src in _SOURCE_TO_NODE
    ]
    return sends if sends else "synthesizer"


def build_graph(checkpointer: Any = None):
    """Builds and compiles the multi-agent LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("doc_agent", doc_agent_node)
    builder.add_node("sql_agent", sql_agent_node)
    builder.add_node("web_agent", web_agent_node)
    builder.add_node("synthesizer", synthesizer_node)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        route_to_agents,
        ["doc_agent", "sql_agent", "web_agent", "synthesizer"],
    )
    builder.add_edge("doc_agent", "synthesizer")
    builder.add_edge("sql_agent", "synthesizer")
    builder.add_edge("web_agent", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile(checkpointer=checkpointer)


# Cached default compiled graph (stateless; Phase 9 adds optional checkpointer support)
_default_graph = None


def get_graph():
    """Returns a lazily compiled default multi-agent graph instance."""
    global _default_graph
    if _default_graph is None:
        _default_graph = build_graph()
    return _default_graph


def get_graph_mermaid() -> str:
    """Returns the compiled graph topology as Mermaid diagram syntax."""
    return get_graph().get_graph().draw_mermaid()


def run_agentic_rag(
    question: str,
    max_iterations: int | None = None,
    history_messages: list[AnyMessage] | None = None,
    graph: Any = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executes one end-to-end multi-agent query and attaches total wall-clock latency."""
    compiled = graph or get_graph()
    initial_state = create_initial_state(
        question=question,
        max_iterations=settings.max_iterations if max_iterations is None else max_iterations,
        history_messages=history_messages,
    )

    t0 = time.perf_counter()
    final_state = compiled.invoke(initial_state, config=config)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)

    result = dict(final_state)
    result["total_latency_ms"] = total_ms
    return result