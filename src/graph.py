"""Full LangGraph workflow: Input guard -> Orchestrator -> Parallel Agents -> Synthesizer <-> Evaluator."""

import time
from typing import Any

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agents.claim_agent import claim_agent_node
from src.agents.doc_agent import doc_agent_node
from src.agents.evaluator import evaluator_node
from src.agents.orchestrator import orchestrator_node
from src.agents.sql_agent import sql_agent_node
from src.agents.synthesizer import synthesizer_node
from src.agents.utils import empty_usage, make_trace_event
from src.agents.web_agent import web_agent_node
from src.config import settings
from src.guardrails.input_guard import check_input
from src.state import AgentState, SourceName, create_initial_state

_SOURCE_TO_NODE = {
    "doc": "doc_agent",
    "sql": "sql_agent",
    "web": "web_agent",
    "claim": "claim_agent",
}
_AGENT_NODES = list(_SOURCE_TO_NODE.values())


def input_guard_node(state: AgentState) -> dict[str, Any]:
    """Runs the input guardrail; a blocked question goes straight to the reply with 0 LLM calls."""
    check = check_input(state.get("question", ""))
    update: dict[str, Any] = {
        "input_blocked": not check.allowed,
        "agent_calls": ["input_guard"],
        "trace": [make_trace_event("input_guard", "ok" if check.allowed else "blocked", 0.0, empty_usage(), check.code)],
    }
    if not check.allowed:
        update |= {
            "selected_sources": [],
            "final_answer": check.message,
            "routing_reason": f"Blocked by the input guardrail ({check.code}).",
        }
    return update


def route_after_guard(state: AgentState) -> str:
    return "synthesizer" if state.get("input_blocked") else "orchestrator"


def route_to_agents(state: AgentState) -> list[Send] | str:
    """Initial fan-out from Orchestrator using LangGraph `Send` for true parallel execution."""
    selected = state.get("selected_sources") or []
    sends = [
        Send(_SOURCE_TO_NODE[src], state)
        for src in selected
        if src in _SOURCE_TO_NODE
    ]
    return sends if sends else "synthesizer"


def prepare_retry_node(state: AgentState) -> dict[str, Any]:
    """Updates sub-queries strictly for the targeted retry sources before parallel re-dispatch."""
    retry_sources = state.get("retry_sources") or []
    retry_qs = state.get("retry_sub_queries") or {}
    merged_subs = dict(state.get("sub_queries") or {})
    feedback = (state.get("evaluation_feedback") or "").strip()

    for src in retry_sources:
        if retry_qs.get(src):
            merged_subs[src] = retry_qs[src]
        elif src == "sql" and feedback:
            base_q = merged_subs.get("sql") or state.get("effective_query") or state.get("question") or ""
            merged_subs["sql"] = f"{base_q} (Note: {feedback})"

    return {
        "sub_queries": merged_subs,
        "agent_calls": ["prepare_retry"],
        "trace": [
            {
                "node": "prepare_retry",
                "status": "ok",
                "latency_ms": 0.0,
                "llm_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "detail": f"retry_sources={retry_sources} iter={state.get('iteration', 0)}",
            }
        ],
    }


def route_retry_agents(state: AgentState) -> list[Send] | str:
    """Re-dispatches ONLY the targeted sources flagged by the Evaluator."""
    retry_sources = state.get("retry_sources") or []
    sends = [
        Send(_SOURCE_TO_NODE[src], state)
        for src in retry_sources
        if src in _SOURCE_TO_NODE
    ]
    return sends if sends else "synthesizer"


def route_after_evaluator(state: AgentState) -> str:
    """Routes bounded self-correction loop: pass/abstain -> END, resynthesize -> synthesizer, retry -> prepare_retry."""
    verdict = state.get("evaluation_verdict")
    if verdict == "retry_agents" and (state.get("retry_sources") or []):
        return "prepare_retry"
    if verdict == "resynthesize":
        return "synthesizer"
    return END


def build_graph(checkpointer: Any = None):
    """Builds and compiles the multi-agent LangGraph workflow with bounded self-correction."""
    builder = StateGraph(AgentState)

    builder.add_node("input_guard", input_guard_node)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("doc_agent", doc_agent_node)
    builder.add_node("sql_agent", sql_agent_node)
    builder.add_node("web_agent", web_agent_node)
    builder.add_node("claim_agent", claim_agent_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("evaluator", evaluator_node)
    builder.add_node("prepare_retry", prepare_retry_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", route_after_guard, ["orchestrator", "synthesizer"])
    builder.add_conditional_edges(
        "orchestrator",
        route_to_agents,
        [*_AGENT_NODES, "synthesizer"],
    )
    builder.add_edge("doc_agent", "synthesizer")
    builder.add_edge("sql_agent", "synthesizer")
    builder.add_edge("web_agent", "synthesizer")
    builder.add_edge("claim_agent", "synthesizer")
    builder.add_edge("synthesizer", "evaluator")
    builder.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        ["prepare_retry", "synthesizer", END],
    )
    builder.add_conditional_edges(
        "prepare_retry",
        route_retry_agents,
        [*_AGENT_NODES, "synthesizer"],
    )

    return builder.compile(checkpointer=checkpointer)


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
    allowed_sources: list[SourceName] | None = None,
) -> dict[str, Any]:
    """Runs one multi-agent query and adds wall-clock latency. `allowed_sources` limits routing (ablations)."""
    compiled = graph or get_graph()
    initial_state = create_initial_state(
        question=question,
        max_iterations=settings.max_iterations if max_iterations is None else max_iterations,
        history_messages=history_messages,
        allowed_sources=allowed_sources,
    )

    t0 = time.perf_counter()
    final_state = compiled.invoke(initial_state, config=config)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)

    result = dict(final_state)
    result["total_latency_ms"] = total_ms
    return result