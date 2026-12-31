"""Orchestrator Agent: analyzes intent, resolves follow-ups & routes to parallel agents."""

import re
import time
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.utils import (
    empty_usage,
    invoke_structured,
    make_trace_event,
)
from src.config import get_llm
from src.state import AgentState, SourceName

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Routing Orchestrator for Atelier Eco, a Sustainable & Slow Fashion AI assistant.
Analyze the user's question (and any prior conversation history) and decide which specialized
information sources are needed.

Available sources:
1. "doc" — Internal EU PDF corpus (4 official PDFs, always searched together as one collection).
   Topics, which overlap across files: EU fast fashion laws, Eco-design, Digital Product Passport, greenwashing bans,
   water use (e.g. per cotton t-shirt), CO2, microplastics, energy, the EU Strategy for Sustainable and Circular
   Textiles, circular economy, textile waste per person, recycling, EPR.
2. "sql" — Internal read-only SQLite database (`fashion_sustainability.db`, synthetic benchmark data):
   - 3 tables: `brands` (12 fictional brands: Fast Fashion, Mid-Market, Slow Fashion; country, transparency_index, has_takeback_program, epr_ready, annual_production_millions),
     `materials` (10 fibers: water_liters_per_kg, co2_kg_per_kg, biodegradable, microplastic_risk, recyclability_score),
     `garments` (40 items: category, weight_kg, price_eur, recycled_content_pct, estimated_lifespan_wears, water_usage_liters, co2_footprint_kg, certification, release_year).
   - Also route database modification/deletion requests to "sql" so the database's read-only security guardrail handles and refuses them explicitly.
3. "web" — Live public web search:
   - Recent news, 2025-2026 updates, current deadlines, new delegated acts, or external brand/industry announcements not in the local PDFs or database.
4. "claim" — Greenwashing Auditor:
   - Use when the user gives an environmental marketing claim, slogan or product description and asks whether it is
     acceptable, credible or greenwashing, or asks to rewrite it. It looks up the EU rules and brand facts by itself,
     so do not add "doc" or "sql" for that. Questions ABOUT greenwashing law with no claim to check go to "doc".

Routing rules:
- Choose the MINIMUM set of sources actually needed (usually 1 or 2).
- Combine sources when the question explicitly compares or asks for facts across them (e.g., EU PDF benchmark vs. our database -> ["doc", "sql"]).
- For greetings, thanks, or questions about your capabilities, set `selected_sources=[]` and write a brief, helpful `direct_reply`.
- For clearly off-topic questions unrelated to sustainable fashion, textiles, environmental impact, or the database (e.g., sports scores, recipes, general trivia), set `selected_sources=[]` and politely explain in `direct_reply` that Atelier Eco only answers questions on sustainable fashion, the EU textile corpus, and the product database.
- Resolve pronouns ("it", "they", "those brands", "that law") using recent conversation history when writing `effective_query` and each source's sub-query.
- `doc_query` states only the information needed. Never name, guess or restrict it to a PDF filename, title or
  document unless the user explicitly named that document.
- `claim_query` contains the marketing claim word for word, with the brand name if given.
- Populate `doc_query`, `sql_query`, `web_query` and `claim_query` ONLY for selected sources (leave unselected ones as "")."""


class RoutingPlan(BaseModel):
    """Structured routing decision emitted by the Orchestrator."""

    effective_query: str = Field(
        description="Standalone rewritten version of the user's question (resolving follow-up pronouns)."
    )
    selected_sources: list[SourceName] = Field(
        description="Minimal list of sources to invoke in parallel: any subset of ['doc', 'sql', 'web', 'claim'], or [] for direct reply."
    )
    doc_query: str = Field(
        default="",
        description="Focused sub-query for the Document Agent if 'doc' is selected, else ''.",
    )
    sql_query: str = Field(
        default="",
        description="Focused sub-query for the SQL Agent if 'sql' is selected, else ''.",
    )
    web_query: str = Field(
        default="",
        description="Focused sub-query for the Web Agent if 'web' is selected, else ''.",
    )
    claim_query: str = Field(
        default="",
        description="The marketing claim to audit, word for word, if 'claim' is selected, else ''.",
    )
    routing_reason: str = Field(
        description="Concise one-sentence explanation of why these sources were chosen."
    )
    direct_reply: str = Field(
        default="",
        description="Brief response used ONLY when selected_sources is empty (greetings, capabilities, or out-of-scope refusal).",
    )


def _format_recent_history(messages: list[BaseMessage], max_turns: int = 4) -> str:
    """Formats prior messages (excluding the current turn) into compact context for pronoun resolution."""
    if len(messages) <= 1:
        return "(No prior conversation.)"

    prior = messages[:-1][-max_turns:]
    lines = []
    for msg in prior:
        role = getattr(msg, "type", "message")
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        compact = re.sub(r"\s+", " ", content).strip()
        if len(compact) > 350:
            compact = compact[:347] + "..."
        lines.append(f"{role}: {compact}")
    return "\n".join(lines) if lines else "(No prior conversation.)"


def _heuristic_fallback_route(question: str) -> dict[str, Any]:
    """Deterministic keyword fallback used only if structured routing fails."""
    q = question.lower()
    sources: list[SourceName] = []

    sql_hints = (
        "database", "table", "sql", "our brand", "our garment", "how many", "average",
        "compare", "fast fashion", "slow fashion", "mid-market", "recyclability",
        "transparency", "price", "delete", "update", "insert", "drop",
    )
    web_hints = ("latest", "recent", "news", "current", "today", "2026", "update", "announcement", "search the web")
    doc_hints = ("eu ", "pdf", "document", "law", "strategy", "circular", "waste", "cotton", "water", "co2", "epr", "microplastic", "greenwashing")

    if any(h in q for h in doc_hints):
        sources.append("doc")
    if any(h in q for h in sql_hints):
        sources.append("sql")
    if any(h in q for h in web_hints):
        sources.append("web")

    if any(h in q for h in ("greenwashing?", "this claim", "marketing claim", "slogan")):
        sources = ["claim"]
    if not sources:
        sources = ["doc"]

    return {
        "effective_query": question,
        "selected_sources": sources,
        "sub_queries": {s: question for s in sources},
        "routing_reason": "Fallback keyword routing (LLM structured router failed).",
        "direct_reply": "",
    }


def _normalize_sources(raw_sources: list[str]) -> list[SourceName]:
    """Deduplicates while preserving canonical order: doc -> sql -> web -> claim."""
    allowed = ("doc", "sql", "web", "claim")
    picked = {s for s in raw_sources if s in allowed}
    return [s for s in allowed if s in picked]  # type: ignore[return-value]


def plan_route(
    question: str,
    messages: list[BaseMessage] | None = None,
) -> tuple[dict[str, Any], dict[str, int], str | None, float]:
    """
    Runs the Orchestrator LLM to produce a normalized routing plan.
    Returns (plan_dict, usage_dict, error_or_none, latency_ms).
    """
    start = time.perf_counter()
    clean_q = (question or "").strip()
    if not clean_q:
        latency = (time.perf_counter() - start) * 1000
        return (
            {
                "effective_query": "",
                "selected_sources": [],
                "sub_queries": {},
                "routing_reason": "Empty user question.",
                "direct_reply": "Please enter a question about sustainable fashion, the EU documents, or the product database.",
            },
            empty_usage(),
            None,
            round(latency, 1),
        )

    history_block = _format_recent_history(messages or [])
    llm = get_llm(max_tokens=1024)

    user_prompt = (
        f"Recent conversation history:\n{history_block}\n\n"
        f"Current user question: {clean_q}\n\n"
        "Decide which source(s) to route to and write standalone sub-queries."
    )
    parsed, usage, err = invoke_structured(
        llm,
        RoutingPlan,
        [
            SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
    )
    latency = (time.perf_counter() - start) * 1000

    if err or parsed is None:
        return _heuristic_fallback_route(clean_q), usage, err or "Routing parse error.", round(latency, 1)

    selected = _normalize_sources(parsed.selected_sources)
    effective_q = (parsed.effective_query or clean_q).strip()

    sub_queries: dict[str, str] = {}
    raw_sub = {
        "doc": parsed.doc_query,
        "sql": parsed.sql_query,
        "web": parsed.web_query,
        "claim": parsed.claim_query,
    }
    for src in selected:
        sub_q = (raw_sub.get(src) or "").strip()
        sub_queries[src] = sub_q or effective_q

    direct_reply = ""
    if not selected:
        direct_reply = (parsed.direct_reply or "").strip() or (
            "I specialize in sustainable fashion regulations (EU PDFs), the Atelier Eco "
            "product sustainability database, and current textile industry updates. "
            "Please ask a question related to those topics."
        )

    plan = {
        "effective_query": effective_q,
        "selected_sources": selected,
        "sub_queries": sub_queries,
        "routing_reason": (parsed.routing_reason or "").strip(),
        "direct_reply": direct_reply,
    }
    return plan, usage, None, round(latency, 1)


def orchestrator_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Orchestrator node: populates routing decisions and initializes trace counters."""
    question = state.get("question", "")
    messages = state.get("messages") or []
    plan, usage, err, latency_ms = plan_route(question, messages=messages)

    allowed = state.get("allowed_sources")
    if allowed is not None and plan["selected_sources"]:
        # Ablation runs: an in-scope question is answered with whatever sources are permitted
        kept = [s for s in plan["selected_sources"] if s in allowed] or list(allowed)
        plan["selected_sources"] = kept
        plan["sub_queries"] = {s: plan["sub_queries"].get(s) or plan["effective_query"] for s in kept}

    selected = plan["selected_sources"]
    status = "fallback" if err else ("direct" if not selected else "ok")
    detail = f"sources={selected} | reason={plan['routing_reason'][:120]}"
    errors = [f"orchestrator: {err}"] if err else []

    return {
        "effective_query": plan["effective_query"],
        "selected_sources": selected,
        "sub_queries": plan["sub_queries"],
        "routing_reason": plan["routing_reason"],
        # Store direct reply inside final_answer so Synthesizer can pass it through with 0 extra LLM calls
        "final_answer": plan["direct_reply"] if not selected else "",
        "agent_calls": ["orchestrator"],
        "trace": [make_trace_event("orchestrator", status, latency_ms, usage, detail)],
        "errors": errors,
        "llm_calls": usage["llm_calls"],
        "total_input_tokens": usage["input_tokens"],
        "total_output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
    }