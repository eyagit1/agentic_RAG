"""Pinned adapter binding the Phase 3/4 Classic RAG baseline (`VectorStore` + `generator`)."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

from src.agents.utils import (
    DEFAULT_CALL_TIMEOUT_SECONDS,
    MAX_RATE_LIMIT_RETRIES,
    _run_with_timeout,
    is_daily_quota_error,
    is_rate_limit_error,
    parse_retry_after_seconds,
)
from src.config import settings
from src.rag_classic import generator as classic_gen
from src.rag_classic.vector_store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "chroma_db"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.30

_vector_store: VectorStore | None = None


@dataclass
class ClassicBinding:
    """Resolved callable pointing at the repository's existing Classic RAG implementation."""

    label: str
    fn: Callable[[str], dict[str, Any]]


def _get_vector_store(persist_dir: Path | None = None) -> VectorStore:
    """Lazily initializes and caches the ChromaDB + BM25 VectorStore once per benchmark run."""
    global _vector_store
    if _vector_store is None:
        target = persist_dir or DEFAULT_PERSIST_DIR
        _vector_store = VectorStore(persist_dir=str(target))
    return _vector_store


def _chunks_to_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extracts deduplicated PDF citation records from retrieved VectorStore chunks."""
    seen: set[tuple[str, int]] = set()
    citations: list[dict[str, Any]] = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        src = str(chunk.get("source") or meta.get("source") or "").strip()
        raw_page = chunk.get("page") if chunk.get("page") is not None else meta.get("page", 0)
        try:
            page = int(raw_page or 0)
        except (TypeError, ValueError):
            page = 0
        if src and (src, page) not in seen:
            seen.add((src, page))
            citations.append({
                "type": "pdf",
                "source": src,
                "page": page,
                "label": f"Source: {src}, Page {page}",
            })
    return citations


def _call_groq_with_retry(
    messages: list[dict[str, Any]],
    model: str,
    timeout_s: float = DEFAULT_CALL_TIMEOUT_SECONDS,
) -> tuple[str, int, int, int]:
    """Calls Classic RAG's Groq SDK client with identical params to `generate_answer`, timeout, and fast-fail on daily quota."""
    client = classic_gen.get_client().with_options(max_retries=0)
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            response = _run_with_timeout(
                lambda: client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=1024,
                    # same reasoning setting as the agentic systems, for comparable conditions
                    **({"reasoning_effort": settings.llm_reasoning_effort} if "gpt-oss" in model else {}),
                ),
                timeout_s=timeout_s,
            )
            content = (response.choices[0].message.content or "").strip()
            usage = getattr(response, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            tot_tok = int(getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
            return content, in_tok, out_tok, tot_tok
        except Exception as exc:
            if is_daily_quota_error(exc):
                print(
                    f"    [LLM QUOTA] Daily Groq limit reached (skipping retry): {str(exc)[:320]}",
                    flush=True,
                )
                raise
            if attempt >= MAX_RATE_LIMIT_RETRIES or not is_rate_limit_error(exc):
                raise
            wait_s = parse_retry_after_seconds(str(exc), attempt)
            print(
                f"    [LLM 429] Waiting {wait_s:.1f}s before retry {attempt + 1}/{MAX_RATE_LIMIT_RETRIES}...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit.")


def run_classic_baseline(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    persist_dir: Path | None = None,
) -> dict[str, Any]:
    """Executes the exact System A Classic RAG baseline with latency, citation, and token tracking."""
    t0 = time.perf_counter()
    store = _get_vector_store(persist_dir=persist_dir)
    chunks = store.retrieve(question, top_k=top_k)
    citations = _chunks_to_citations(chunks)
    best_sim = max((float(c.get("similarity", 0.0)) for c in chunks), default=0.0)

    if not classic_gen.has_enough_context(chunks, min_similarity=min_similarity):
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        answer = classic_gen.REFUSAL
        return {
            "system": "classic_rag",
            "status": "insufficient",
            "final_answer": answer,
            "selected_sources": ["doc"],
            "agent_calls": ["classic_rag"],
            "citations": [],
            "doc_result": {
                "status": "insufficient",
                "best_similarity": best_sim,
                "citations": [],
                "answer": answer,
            },
            "sql_result": None,
            "web_result": None,
            "llm_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": latency_ms,
            "iteration": 0,
            "evaluation_verdict": None,
            "errors": [],
        }

    messages = classic_gen.build_messages(question, chunks)
    answer, in_tok, out_tok, tot_tok = _call_groq_with_retry(messages, model=classic_gen.MODEL)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    is_refusal = classic_gen.REFUSAL.lower() in answer.lower()
    status = "insufficient" if is_refusal else "ok"

    return {
        "system": "classic_rag",
        "status": status,
        "final_answer": answer,
        "selected_sources": ["doc"],
        "agent_calls": ["classic_rag"],
        "citations": [] if is_refusal else citations,
        "doc_result": {
            "status": status,
            "best_similarity": best_sim,
            "citations": [] if is_refusal else citations,
            "answer": answer,
        },
        "sql_result": None,
        "web_result": None,
        "llm_calls": 1,
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_tokens": tot_tok,
        "total_latency_ms": latency_ms,
        "iteration": 0,
        "evaluation_verdict": None,
        "errors": [],
    }


def discover_classic_rag() -> ClassicBinding:
    """Returns the pinned System A Classic RAG binding (VectorStore + generator)."""
    if not DEFAULT_PERSIST_DIR.exists():
        from src.tools.document_tool import get_vector_store

        get_vector_store()  # fresh clone: build the PDF index first
    return ClassicBinding(
        label="src.rag_classic.vector_store:VectorStore.retrieve -> src.rag_classic.generator:build_messages/Groq",
        fn=run_classic_baseline,
    )