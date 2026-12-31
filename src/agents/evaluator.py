"""Evaluator Agent: deterministic checks + selective LLM-as-a-Judge for bounded self-correction."""

import re
import time
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.utils import (
    empty_usage,
    invoke_structured,
    is_daily_quota_error,
    make_trace_event,
)
from src.config import get_llm, settings
from src.state import AgentState, EvalVerdict, SourceName

EVALUATOR_SYSTEM_PROMPT = """You are the Quality Assurance Evaluator for Atelier Eco (Sustainable & Slow Fashion RAG).
Review the user's question, the specialized agent outputs, and the draft final answer.

Evaluate strictly along 4 axes:
1. faithfulness_ok: Every factual claim, number, date, URL, and citation in the draft answer is directly supported by the returned agent outputs.
   CRITICAL: If an agent returned status='error', 'insufficient', or 'blocked', the draft answer MUST NOT fill in facts for that topic from outside memory!
2. completeness_ok: Every part of the user's question requested from available sources is addressed.
3. citations_ok: PDF claims keep (Source: <file>, Page <n>), SQL results mention the synthetic `fashion_sustainability.db` benchmark, and Web claims cite retrieved URLs distinguishing official vs. general web sources.
4. Choose verdict:
   - "pass": Draft is faithful, grounded, cited, and answers the question (even if it transparently notes an unavailable source).
   - "resynthesize": Agent outputs already contain good evidence, but the draft answer has a formatting, citation, omission, or hallucination issue that the Synthesizer can fix directly without re-running tools.
   - "retry_agents": One or more agents returned poor/off-topic/empty/erroneous results that can realistically improve by re-querying those specific source(s). Populate ONLY the matching `retry_*_query` field(s).
   - "abstain": The question genuinely cannot be answered from the available sources and retrying will not help.

Be pragmatic: do NOT trigger unnecessary retries when the draft is accurate and properly cited."""


class EvaluationDecision(BaseModel):
    """Structured QA verdict emitted by the Evaluator LLM."""

    verdict: EvalVerdict = Field(
        description="One of 'pass', 'resynthesize', 'retry_agents', or 'abstain'."
    )
    faithfulness_ok: bool = Field(
        description="True if all claims are strictly grounded in returned agent outputs."
    )
    completeness_ok: bool = Field(
        description="True if all answerable parts of the user question are addressed."
    )
    citations_ok: bool = Field(
        description="True if source citations and synthetic-DB disclosures are accurate."
    )
    retry_sources: list[SourceName] = Field(
        default_factory=list,
        description="Subset of ['doc', 'sql', 'web', 'claim'] to re-run when verdict='retry_agents'; else [].",
    )
    retry_doc_query: str = Field(
        default="",
        description="Improved EU PDF query if 'doc' is in retry_sources, else ''.",
    )
    retry_sql_query: str = Field(
        default="",
        description="Clarified SQL task description if 'sql' is in retry_sources, else ''.",
    )
    retry_web_query: str = Field(
        default="",
        description="Focused general web query if 'web' is in retry_sources, else ''.",
    )
    feedback: str = Field(
        description="Concise actionable feedback describing any defect found (or 'OK' when passing)."
    )


def _extract_pdf_citations(text: str) -> set[tuple[str, int]]:
    pairs = re.findall(
        r"Source:\s*([^,;()]+?\.pdf),\s*Pages?\s*(\d+)",
        text or "",
        flags=re.IGNORECASE,
    )
    return {(p.strip(), int(pg)) for p, pg in pairs}


def _extract_urls(text: str) -> set[str]:
    raw = re.findall(r"https?://[^\s)\]>]+", text or "")
    return {u.rstrip(").,;]>").rstrip("/").lower() for u in raw}


def run_deterministic_checks(state: AgentState) -> dict[str, Any]:
    """
    Runs zero-token verification rules BEFORE calling the LLM judge:
    - Detects fabricated PDF filename/page citations.
    - Detects fabricated URLs not present in retrieved web results.
    - Detects missing synthetic-database disclosure on SQL answers.
    - Flags suspicious SQL 0-row queries (e.g., filtering fiber name on `garments.category`).
    - Flags transient agent errors (e.g., HTTP 429 / timeout) eligible for retry.
    """
    selected = state.get("selected_sources") or []
    answer = state.get("final_answer") or ""
    issues: list[str] = []
    suggested_verdict: EvalVerdict | None = None
    retry_sources: list[SourceName] = []

    doc_res = state.get("doc_result")
    sql_res = state.get("sql_result")
    web_res = state.get("web_result")
    claim_res = state.get("claim_result")

    # 1. PDF citation integrity check (the document agent and the claim auditor both cite PDFs)
    pdf_results = [
        res for key, res in (("doc", doc_res), ("claim", claim_res))
        if key in selected and res and res.get("status") == "ok"
    ]
    if pdf_results:
        allowed_pdf = {
            (str(c.get("source", "")).strip(), int(c.get("page", 0)))
            for res in pdf_results
            for c in (res.get("citations") or [])
        }
        cited_pdf = _extract_pdf_citations(answer)
        if not cited_pdf:
            issues.append(
                "Missing inline PDF citation in format `(Source: <filename>, Page <page>)`."
            )
            suggested_verdict = "resynthesize"
        elif allowed_pdf:
            bad_pdf = cited_pdf - allowed_pdf
            if bad_pdf:
                issues.append(
                    f"Unknown PDF citation(s) not retrieved: {sorted(bad_pdf)}. "
                    f"Allowed: {sorted(allowed_pdf)}."
                )
                suggested_verdict = "resynthesize"

    # 2. Web URL integrity check
    if "web" in selected and web_res and web_res.get("status") == "ok":
        allowed_urls = {
            str(s.get("url", "")).rstrip("/").lower()
            for s in (web_res.get("sources") or [])
            if s.get("url")
        }
        cited_urls = _extract_urls(answer)
        bad_urls = cited_urls - allowed_urls
        if bad_urls:
            issues.append(
                f"Fabricated or unretrieved URL(s) in answer: {sorted(bad_urls)}."
            )
            suggested_verdict = "resynthesize"
        elif not cited_urls and allowed_urls:
            issues.append("Web answer is missing inline source URLs from retrieved snippets.")
            suggested_verdict = "resynthesize"

    # 3. SQL synthetic-DB disclosure + 0-row semantic filter check
    if "sql" in selected and sql_res:
        if sql_res.get("status") == "ok":
            lower_ans = answer.lower()
            if (
                "fashion_sustainability.db" not in lower_ans
                and "synthetic" not in lower_ans
                and "benchmark" not in lower_ans
            ):
                issues.append(
                    "SQL answer omits explicit note that records come from the synthetic "
                    "benchmark database (`fashion_sustainability.db`)."
                )
                suggested_verdict = suggested_verdict or "resynthesize"

            sql_text = (sql_res.get("sql") or "").lower()
            if sql_res.get("row_count") == 0 and any(
                kw in sql_text
                for kw in ("category like", "cotton t-shirt", "cotton tee", "polyester dress", "linen shirt")
            ):
                issues.append(
                    "SQL returned 0 rows likely because fiber name was searched inside "
                    "`garments.category`. Join `materials` and filter `m.material_name LIKE '%...%'` "
                    "plus exact `g.category` (e.g., 'T-Shirt')."
                )
                retry_sources.append("sql")
                suggested_verdict = "retry_agents"

    # 4. Transient agent failures eligible for targeted retry
    for key, res in (("doc", doc_res), ("sql", sql_res), ("web", web_res), ("claim", claim_res)):
        if key in selected and res and res.get("status") == "error":
            err_l = str(res.get("error") or "").lower()
            if not is_daily_quota_error(RuntimeError(err_l)) and any(h in err_l for h in ("429", "rate limit", "timeout", "timed out", "0 usable")):
                issues.append(f"Transient error in {key}_agent: {res.get('error')}")
                if key not in retry_sources:
                    retry_sources.append(key)  # type: ignore[arg-type]
                suggested_verdict = "retry_agents"

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "suggested_verdict": suggested_verdict,
        "retry_sources": retry_sources,
    }


def _summarize_for_judge(state: AgentState) -> str:
    """Builds a compact evidence snapshot so the LLM judge uses minimal tokens."""
    selected = state.get("selected_sources") or []
    parts = [f"User Question: {state.get('effective_query') or state.get('question', '')}"]
    parts.append(f"Selected Sources: {selected}")

    for key, label, res in (
        ("doc", "DOCUMENT AGENT", state.get("doc_result")),
        ("sql", "SQL AGENT", state.get("sql_result")),
        ("web", "WEB AGENT", state.get("web_result")),
        ("claim", "GREENWASHING AUDITOR", state.get("claim_result")),
    ):
        if key not in selected:
            continue
        if not res:
            parts.append(f"\n[{label}] status=missing")
            continue
        status = res.get("status", "unknown")
        snippet = (res.get("answer") or "")[:2000]
        extra = ""
        if key == "doc":
            extra = f" | best_cos={res.get('best_similarity', 0.0):.3f} | citations={[c.get('label') for c in (res.get('citations') or [])]}"
        elif key == "sql":
            extra = f" | rows={res.get('row_count', 0)} | sql={res.get('sql', '')}"
        elif key == "web":
            extra = f" | provider={res.get('provider_used')} | urls={[s.get('url') for s in (res.get('sources') or [])[:5]]}"
        parts.append(f"\n[{label}] status={status}{extra}\nOutput:\n{snippet}")

    parts.append(f"\n[DRAFT FINAL ANSWER]\n{(state.get('final_answer') or '')[:3000]}")
    return "\n".join(parts)


def evaluator_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph Evaluator node:
    - Short-circuits with 0 LLM calls on direct routes, pure blocks, pure abstentions,
      or when the bounded `max_iterations` budget is exhausted.
    - Runs deterministic checks first, then a compact LLM-as-a-Judge call for faithfulness
      & completeness on multi-source or suspect answers.
    """
    start = time.perf_counter()
    selected = state.get("selected_sources") or []
    iteration = int(state.get("iteration") or 0)
    limit = state.get("max_iterations")
    max_iterations = 2 if limit is None else int(limit)

    # Fast-path 1: direct greeting/out-of-scope or no active sources
    if not selected:
        latency = (time.perf_counter() - start) * 1000
        return {
            "evaluation_verdict": "pass",
            "evaluation_feedback": None,
            "retry_sources": [],
            "retry_sub_queries": {},
            "eval_history": [{"iteration": iteration, "verdict": "pass", "mode": "skip_direct", "issues": []}],
            "agent_calls": ["evaluator"],
            "trace": [make_trace_event("evaluator", "skip", latency, empty_usage(), "mode=direct_skip")],
        }

    source_results = [
        res
        for key, res in (
            ("doc", state.get("doc_result")),
            ("sql", state.get("sql_result")),
            ("web", state.get("web_result")),
            ("claim", state.get("claim_result")),
        )
        if key in selected and res is not None
    ]

    # Fast-path 2: all selected agents returned blocked/insufficient (nothing safe to judge/retry)
    if source_results and all(r.get("status") in {"blocked", "insufficient"} for r in source_results):
        latency = (time.perf_counter() - start) * 1000
        return {
            "evaluation_verdict": "abstain",
            "evaluation_feedback": None,
            "retry_sources": [],
            "retry_sub_queries": {},
            "eval_history": [{"iteration": iteration, "verdict": "abstain", "mode": "skip_non_ok", "issues": []}],
            "agent_calls": ["evaluator"],
            "trace": [make_trace_event("evaluator", "abstain", latency, empty_usage(), "mode=all_blocked_or_insufficient")],
        }

    # Always compute deterministic integrity checks
    det = run_deterministic_checks(state)

    # Hard loop bound: stop retrying/resynthesizing once max_iterations is reached
    over_budget = int(state.get("total_tokens") or 0) >= settings.max_token_budget
    if iteration >= max_iterations or over_budget:
        latency = (time.perf_counter() - start) * 1000
        status = "pass" if det["ok"] else "max_iterations_reached"
        update: dict[str, Any] = {
            "evaluation_verdict": "pass" if det["ok"] else "abstain",
            "evaluation_feedback": "; ".join(det["issues"]) if det["issues"] else None,
            "retry_sources": [],
            "retry_sub_queries": {},
            "eval_history": [
                {
                    "iteration": iteration,
                    "verdict": "stop_max_iter",
                    "mode": "token_budget" if over_budget else "max_iterations",
                    "issues": det["issues"],
                }
            ],
            "agent_calls": ["evaluator"],
            "trace": [
                make_trace_event(
                    "evaluator",
                    status,
                    latency,
                    empty_usage(),
                    f"iter={iteration}/{max_iterations} det_ok={det['ok']}",
                )
            ],
        }
        if det["issues"]:
            note = (
                "\n\n> *Quality check note (retry limit reached):* "
                + " ".join(det["issues"])
            )
            update["final_answer"] = (state.get("final_answer") or "") + note
        return update

    # Fast-path 3: deterministic check already pinpointed a clear fix -> act without spending an LLM call!
    if not det["ok"] and det["suggested_verdict"] in {"retry_agents", "resynthesize"}:
        verdict: EvalVerdict = det["suggested_verdict"]
        feedback = " | ".join(det["issues"])
        retry_srcs: list[SourceName] = list(det["retry_sources"]) if verdict == "retry_agents" else []
        latency = (time.perf_counter() - start) * 1000
        return {
            "iteration": iteration + 1,
            "evaluation_verdict": verdict,
            "evaluation_feedback": feedback,
            "retry_sources": retry_srcs,
            "retry_sub_queries": {},
            "eval_history": [
                {
                    "iteration": iteration,
                    "verdict": verdict,
                    "mode": "deterministic",
                    "feedback": feedback,
                    "retry_sources": retry_srcs,
                    "issues": det["issues"],
                }
            ],
            "agent_calls": ["evaluator"],
            "trace": [
                make_trace_event(
                    "evaluator",
                    verdict,
                    latency,
                    empty_usage(),
                    f"mode=deterministic retry={retry_srcs} issues={len(det['issues'])}",
                )
            ],
        }

    # LLM-as-a-Judge check (catches semantic gaps, hallucinated memory leaks, off-topic web hits)
    llm = get_llm(max_tokens=1024)
    snapshot = _summarize_for_judge(state)
    decision, usage, err = invoke_structured(
        llm,
        EvaluationDecision,
        [
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=snapshot),
        ],
    )
    latency = (time.perf_counter() - start) * 1000

    # Fail-open safely to 'pass' if judge call itself fails (deterministic checks already passed!)
    if err or decision is None:
        return {
            "evaluation_verdict": "pass",
            "evaluation_feedback": None,
            "retry_sources": [],
            "retry_sub_queries": {},
            "eval_history": [
                {"iteration": iteration, "verdict": "pass", "mode": "judge_error_fail_open", "issues": [err or ""]}
            ],
            "agent_calls": ["evaluator"],
            "trace": [make_trace_event("evaluator", "fallback", latency, usage, f"judge_err={err}")],
            "errors": [f"evaluator: {err}"] if err else [],
            "llm_calls": usage["llm_calls"],
            "total_input_tokens": usage["input_tokens"],
            "total_output_tokens": usage["output_tokens"],
            "total_tokens": usage["total_tokens"],
        }

    verdict = decision.verdict
    retry_srcs = [s for s in decision.retry_sources if s in selected]
    retry_sub_qs: dict[str, str] = {}
    if verdict == "retry_agents":
        if not retry_srcs:
            verdict = "resynthesize"
        else:
            raw_map = {
                "doc": decision.retry_doc_query,
                "sql": decision.retry_sql_query,
                "web": decision.retry_web_query,
            }
            for s in retry_srcs:
                if raw_map.get(s, "").strip():
                    retry_sub_qs[s] = raw_map[s].strip()

    will_loop = verdict in {"retry_agents", "resynthesize"}
    return {
        "iteration": iteration + 1 if will_loop else iteration,
        "evaluation_verdict": verdict,
        "evaluation_feedback": (decision.feedback or "").strip() if will_loop else None,
        "retry_sources": retry_srcs if verdict == "retry_agents" else [],
        "retry_sub_queries": retry_sub_qs if verdict == "retry_agents" else {},
        "eval_history": [
            {
                "iteration": iteration,
                "verdict": verdict,
                "mode": "llm_judge",
                "faithfulness_ok": decision.faithfulness_ok,
                "completeness_ok": decision.completeness_ok,
                "citations_ok": decision.citations_ok,
                "retry_sources": retry_srcs,
                "feedback": decision.feedback,
            }
        ],
        "agent_calls": ["evaluator"],
        "trace": [
            make_trace_event(
                "evaluator",
                verdict,
                latency,
                usage,
                f"faith={decision.faithfulness_ok} comp={decision.completeness_ok} cite={decision.citations_ok} retry={retry_srcs}",
            )
        ],
        "llm_calls": usage["llm_calls"],
        "total_input_tokens": usage["input_tokens"],
        "total_output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
    }