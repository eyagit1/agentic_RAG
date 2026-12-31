"""Shared LangGraph state schema and initializer for the multi-agent RAG system."""

import operator
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

SourceName = Literal["doc", "sql", "web", "claim"]
AgentStatus = Literal["ok", "insufficient", "blocked", "error", "skipped"]
EvalVerdict = Literal["pass", "retry_agents", "resynthesize", "abstain"]


class TraceEvent(TypedDict, total=False):
    """Structured observability record emitted by every agent/graph node."""

    node: str
    status: str
    latency_ms: float
    llm_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    detail: str


class AgentState(TypedDict, total=False):
    """
    Shared state passed across all LangGraph nodes.

    Parallel safety:
    - Each specialized agent writes to its own output key (`doc_result`, `sql_result`, `web_result`).
    - Shared lists and token counters use `operator.add` reducers so parallel branches merge cleanly.
    """

    # User input & routing (Phase 6 orchestrator populates routing fields)
    question: str
    effective_query: str
    selected_sources: list[SourceName]
    sub_queries: dict[str, str]
    routing_reason: str
    allowed_sources: list[SourceName] | None  # None = no restriction (benchmark ablations set it)
    input_blocked: bool

    # Conversation memory (append-only via LangGraph built-in reducer)
    messages: Annotated[list[AnyMessage], add_messages]

    # Isolated outputs per specialized agent (prevents parallel overwrite conflicts)
    doc_result: dict[str, Any] | None
    sql_result: dict[str, Any] | None
    web_result: dict[str, Any] | None
    claim_result: dict[str, Any] | None

    # Control flow, evaluator & bounded self-correction (Phases 6-7)
    iteration: int
    max_iterations: int
    retry_sources: list[SourceName]
    retry_sub_queries: dict[str, str]
    evaluation_verdict: EvalVerdict | None
    evaluation_feedback: str | None
    eval_history: Annotated[list[dict[str, Any]], operator.add]
    final_answer: str
    citations: list[dict[str, Any]]

    # Append-only observability & accounting reducers
    agent_calls: Annotated[list[str], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
    errors: Annotated[list[str], operator.add]
    llm_calls: Annotated[int, operator.add]
    total_input_tokens: Annotated[int, operator.add]
    total_output_tokens: Annotated[int, operator.add]
    total_tokens: Annotated[int, operator.add]


def create_initial_state(
    question: str,
    max_iterations: int = 2,
    history_messages: list[AnyMessage] | None = None,
    sub_queries: dict[str, str] | None = None,
    allowed_sources: list[SourceName] | None = None,
) -> AgentState:
    """Creates a clean, fully initialized AgentState for a single query run."""
    clean_q = (question or "").strip()
    msgs: list[AnyMessage] = list(history_messages) if history_messages else []
    msgs.append(HumanMessage(content=clean_q))

    return {
        "question": clean_q,
        "effective_query": clean_q,
        "selected_sources": [],
        "sub_queries": dict(sub_queries) if sub_queries else {},
        "routing_reason": "",
        "allowed_sources": allowed_sources,
        "input_blocked": False,
        "messages": msgs,
        "doc_result": None,
        "sql_result": None,
        "web_result": None,
        "claim_result": None,
        "iteration": 0,
        "max_iterations": max_iterations,
        "retry_sources": [],
        "retry_sub_queries": {},
        "evaluation_verdict": None,
        "evaluation_feedback": None,
        "eval_history": [],
        "final_answer": "",
        "citations": [],
        "agent_calls": [],
        "trace": [],
        "errors": [],
        "llm_calls": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_tokens": 0,
    }