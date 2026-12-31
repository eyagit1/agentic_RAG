"""Synthesizer Agent: merges parallel agent outputs with strict grounding and source attribution."""

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.utils import (
    empty_usage,
    invoke_text,
    make_trace_event,
)
from src.config import get_llm
from src.rag_classic.generator import REFUSAL
from src.state import AgentState

SYNTHESIZER_SYSTEM_PROMPT = """You are the Lead Synthesis Editor for Atelier Eco (Sustainable & Slow Fashion).
Combine ONLY the verified findings from the specialized agents into ONE clear, accurate answer.

Strict grounding rules:
1. Rely EXCLUSIVELY on the agent outputs labeled `[status=ok]` below. Never use your own training memory to fill in missing facts, laws, numbers, dates, filenames, page numbers, or URLs.
2. Preserve inline PDF citations verbatim: (Source: <filename>, Page <page>).
3. Whenever SQL results are included, present key numbers accurately (use a compact Markdown table when comparing items) and explicitly state they come from the local synthetic/illustrative benchmark database (`fashion_sustainability.db`). Always keep the word "synthetic", including when rewriting.
4. Whenever Web results are included, preserve inline links `[domain](url)` and distinguish official institutional sources (`official_institution`) from general web commentary (`general_web`).
5. Explicitly reconcile comparisons across sources (e.g., EU PDF benchmark vs. database figures vs. latest web updates), highlighting any discrepancies or limits. State a gap between figures without guessing its cause (scope, lifecycle, irrigation, method) unless an agent output explicitly gives that cause.
6. CRITICAL: If any agent has `[status=error]`, `[status=insufficient]`, or `[status=blocked]`, report in ONE sentence that this source was unavailable/insufficient/blocked and STOP covering that source's topic. Do NOT provide background summaries or definitions from outside knowledge for a failed source.
7. If the Greenwashing Auditor gave a verdict, keep its risk level, its reasons and its safer wording unchanged.
8. If Evaluator feedback is provided, fix every listed defect directly."""


SYNTHETIC_NOTE = (
    "\n\n*Note: Brand and garment data come from the local synthetic/illustrative "
    "benchmark database (`fashion_sustainability.db`).*"
)


def _ensure_synthetic_note(answer: str, sql_result: dict[str, Any] | None) -> str:
    """Guarantees the disclosure in code, because a rewrite can drop it."""
    if (sql_result or {}).get("status") == "ok" and "synthetic" not in answer.lower():
        return answer + SYNTHETIC_NOTE
    return answer


def collect_unified_citations(state: AgentState) -> list[dict[str, Any]]:
    """Aggregates deduplicated citations across Document, SQL, and Web results."""
    citations: list[dict[str, Any]] = []

    seen_pdf: set[tuple[str, int]] = set()
    for doc_res in (state.get("doc_result"), state.get("claim_result")):
        if not doc_res or doc_res.get("status") != "ok":
            continue
        for c in doc_res.get("citations") or []:
            key = (str(c.get("source", "")), int(c.get("page", 0)))
            if key not in seen_pdf:
                seen_pdf.add(key)
                citations.append({
                    "type": "pdf",
                    "source": key[0],
                    "page": key[1],
                    "label": c.get("label") or f"Source: {key[0]}, Page {key[1]}",
                })

    sql_res = state.get("sql_result")
    if sql_res and sql_res.get("status") == "ok":
        citations.append({
            "type": "sql",
            "source": "fashion_sustainability.db",
            "sql": sql_res.get("sql", ""),
            "row_count": sql_res.get("row_count", 0),
            "label": "SQLite: fashion_sustainability.db (synthetic benchmark)",
        })

    web_res = state.get("web_result")
    if web_res and web_res.get("status") == "ok":
        seen_urls: set[str] = set()
        for s in web_res.get("sources") or []:
            url = str(s.get("url", ""))
            if url and url not in seen_urls:
                seen_urls.add(url)
                domain = s.get("domain", "")
                tier = s.get("source_tier", "general_web")
                citations.append({
                    "type": "web",
                    "title": s.get("title", domain),
                    "url": url,
                    "domain": domain,
                    "source_tier": tier,
                    "published_date": s.get("published_date"),
                    "label": f"{domain} ({tier})",
                })

    return citations


def _format_agent_section(label: str, result: dict[str, Any]) -> str:
    """Formats one specialized agent's result block for multi-source synthesis."""
    status = result.get("status", "unknown")
    if status != "ok":
        reason = result.get("answer") or result.get("error") or "No usable output."
        return (
            f"### {label} [status={status} — UNAVAILABLE]\n\n"
            f"Do NOT write facts or summaries from memory for this source. "
            f"Only state briefly that it returned `{status}`: {reason}"
        )

    parts = [f"### {label} [status=ok]"]

    if label == "SQL AGENT" and result.get("sql"):
        parts.append(f"Executed SQL: `{result['sql']}`")
        if result.get("formatted_table"):
            parts.append("Verified SQL Table:\n" + result["formatted_table"])

    if label == "WEB AGENT" and result.get("provider_used"):
        parts.append(
            f"Provider: {result['provider_used']} (fallback={result.get('fallback_triggered', False)})"
        )
        if result.get("sources"):
            src_lines = [
                f"- {s['title']} | domain={s['domain']} | tier={s['source_tier']} | url={s['url']}"
                for s in result["sources"]
            ]
            parts.append("Verified Web Sources:\n" + "\n".join(src_lines))

    if label == "DOCUMENT AGENT" and result.get("citations"):
        parts.append(
            "Verified PDF Citations: " + ", ".join(c["label"] for c in result["citations"])
        )

    answer = result.get("answer", "(No output)")
    table = result.get("formatted_table")
    if not (label == "SQL AGENT" and table and table in answer):
        parts.append(f"Agent Output:\n{answer}")
    return "\n\n".join(parts)


def synthesizer_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph Synthesizer node:
    - Direct route (0 agents): passes through Orchestrator's direct reply (0 extra LLM tokens).
    - Single ok agent (no errors/feedback): passes through verbatim to save latency & protect citations.
    - Zero ok agents: returns transparent abstention/refusal/error message.
    - Multi-source, mixed status, or Evaluator resynthesize pass: calls Synthesizer LLM strictly grounded.
    """
    start = time.perf_counter()
    selected = state.get("selected_sources") or []
    question = state.get("effective_query") or state.get("question") or ""
    eval_feedback = (state.get("evaluation_feedback") or "").strip()

    # Case 1: Direct reply (greetings, capabilities, out-of-scope decided by Orchestrator)
    if not selected:
        direct_answer = (state.get("final_answer") or "").strip() or (
            "I can help with EU sustainable fashion laws and documents, "
            "queries on the Atelier Eco product database, and recent textile industry news."
        )
        latency = (time.perf_counter() - start) * 1000
        return {
            "final_answer": direct_answer,
            "citations": [],
            "messages": [AIMessage(content=direct_answer)],
            "agent_calls": ["synthesizer"],
            "trace": [
                make_trace_event("synthesizer", "direct", latency, empty_usage(), "mode=direct_passthrough")
            ],
        }

    source_map = [
        ("doc", "DOCUMENT AGENT", state.get("doc_result")),
        ("sql", "SQL AGENT", state.get("sql_result")),
        ("web", "WEB AGENT", state.get("web_result")),
        ("claim", "GREENWASHING AUDITOR", state.get("claim_result")),
    ]
    active = [(key, label, res) for key, label, res in source_map if key in selected and res is not None]
    ok_results = [(key, label, res) for key, label, res in active if res.get("status") == "ok"]
    non_ok = [(key, label, res) for key, label, res in active if res.get("status") != "ok"]
    citations = collect_unified_citations(state)

    # Case 2: Single source succeeded cleanly (fast-path: 0 extra LLM tokens, zero citation drift)
    if len(ok_results) == 1 and not non_ok and not eval_feedback:
        key, _, res = ok_results[0]
        answer = (res.get("answer") or "").strip()
        answer = _ensure_synthetic_note(answer, state.get("sql_result"))
        latency = (time.perf_counter() - start) * 1000
        return {
            "final_answer": answer,
            "citations": citations,
            "messages": [AIMessage(content=answer)],
            "agent_calls": ["synthesizer"],
            "trace": [
                make_trace_event("synthesizer", "ok", latency, empty_usage(), f"mode=single_passthrough({key})")
            ],
        }

    # Case 3: No source succeeded — return honest, deterministic refusal/block/error
    if not ok_results:
        if len(active) == 1 and active[0][0] == "doc" and active[0][2].get("status") == "insufficient":
            answer = REFUSAL
            status = "insufficient"
        elif any(res.get("status") == "blocked" for _, _, res in active):
            blocked_msgs = [
                res.get("answer", "Request blocked by safety guardrail.")
                for _, _, res in active
                if res.get("status") == "blocked"
            ]
            answer = "\n\n".join(blocked_msgs)
            status = "blocked"
        else:
            details = [
                f"- **{label} ({res.get('status')})**: {res.get('answer', 'No usable output.')}"
                for _, label, res in active
            ]
            answer = (
                "I could not retrieve enough verified information to answer this question:\n\n"
                + ("\n".join(details) if details else "- No agent produced a result.")
            )
            status = "insufficient" if active and all(r.get("status") == "insufficient" for _, _, r in active) else "error"

        latency = (time.perf_counter() - start) * 1000
        return {
            "final_answer": answer,
            "citations": [],
            "messages": [AIMessage(content=answer)],
            "agent_calls": ["synthesizer"],
            "trace": [
                make_trace_event("synthesizer", status, latency, empty_usage(), "mode=no_ok_sources")
            ],
        }

    # Case 4: Multi-source synthesis, mixed statuses, or Evaluator resynthesize pass
    sections = [_format_agent_section(label, res) for _, label, res in active]
    feedback_block = (
        f"\n\nEvaluator feedback to fix:\n{eval_feedback}\n"
        if eval_feedback
        else ""
    )
    user_prompt = (
        f"User question: {question}\n\n"
        f"Specialized agent findings:\n\n" + "\n\n---\n\n".join(sections)
        + feedback_block
        + "\n\nWrite the final unified, strictly grounded answer."
    )

    llm = get_llm(max_tokens=1536)
    try:
        answer, usage = invoke_text(
            llm,
            [
                SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        )
        answer = _ensure_synthetic_note(answer, state.get("sql_result"))
        status = "ok"
        errors: list[str] = []
        detail = f"mode=multi_llm, ok={[k for k, _, _ in ok_results]}, non_ok={[k for k, _, _ in non_ok]}"
    except Exception as exc:
        fallback_parts = [
            f"**{label}** ({res.get('status')})\n\n{res.get('answer', '')}"
            for _, label, res in active
        ]
        answer = "\n\n---\n\n".join(fallback_parts)
        usage = empty_usage()
        status = "fallback"
        errors = [f"synthesizer: {exc}"]
        detail = f"mode=concat_fallback ({exc})"

    latency = (time.perf_counter() - start) * 1000
    return {
        "final_answer": answer,
        "citations": citations,
        "messages": [AIMessage(content=answer)],
        "agent_calls": ["synthesizer"],
        "trace": [make_trace_event("synthesizer", status, latency, usage, detail)],
        "errors": errors,
        "llm_calls": usage["llm_calls"],
        "total_input_tokens": usage["input_tokens"],
        "total_output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
    }