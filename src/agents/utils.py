"""Shared LLM invocation, HTTP 429 retry/backoff, hard timeout, token-accounting & trace helpers."""

import queue
import re
import threading
import time
from typing import Any, Callable, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

MAX_RATE_LIMIT_RETRIES = 2
MAX_RETRY_WAIT_SECONDS = 25.0
DEFAULT_CALL_TIMEOUT_SECONDS = 45.0


def empty_usage() -> dict[str, int]:
    """Returns a zeroed token-usage dictionary."""
    return {
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def extract_usage(message: BaseMessage | None) -> dict[str, int]:
    """Extracts token counts safely from a LangChain AIMessage."""
    if message is None:
        return empty_usage()
    meta = getattr(message, "usage_metadata", None) or {}
    in_tok = int(meta.get("input_tokens") or 0)
    out_tok = int(meta.get("output_tokens") or 0)
    tot_tok = int(meta.get("total_tokens") or (in_tok + out_tok))
    return {
        "llm_calls": 1,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
    }


def sum_usage(*usages: dict[str, int]) -> dict[str, int]:
    """Sums multiple usage dictionaries into one aggregate dict."""
    total = empty_usage()
    for u in usages:
        if not u:
            continue
        total["llm_calls"] += int(u.get("llm_calls", 0))
        total["input_tokens"] += int(u.get("input_tokens", 0))
        total["output_tokens"] += int(u.get("output_tokens", 0))
        total["total_tokens"] += int(u.get("total_tokens", 0))
    return total


def is_rate_limit_error(exc: Exception) -> bool:
    """Detects Groq / HTTP 429 rate-limit exceptions cleanly without importing provider internals."""
    text = str(exc).lower()
    return (
        "429" in text
        or "rate_limit_exceeded" in text
        or "rate limit reached" in text
        or type(exc).__name__ == "RateLimitError"
    )


def is_daily_quota_error(exc: Exception) -> bool:
    """Detects daily quota caps (TPD / RPD) where short retries will only waste time."""
    text = str(exc).lower()
    return (
        "tokens per day" in text
        or "(tpd)" in text
        or "requests per day" in text
        or "(rpd)" in text
    )


def parse_retry_after_seconds(err_text: str, attempt: int) -> float:
    """Parses Groq's 'try again in Xs/ms/m' guidance, falling back to capped exponential backoff."""
    m = re.search(
        r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m)",
        err_text,
        flags=re.IGNORECASE,
    )
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "ms":
            return min(val / 1000.0 + 0.3, MAX_RETRY_WAIT_SECONDS)
        if unit == "m":
            return min(val * 60.0 + 0.5, MAX_RETRY_WAIT_SECONDS)
        return min(val + 0.5, MAX_RETRY_WAIT_SECONDS)
    return min(2.5 * (2**attempt), 15.0)


def _run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    """Runs a blocking call inside a daemon thread so a hung socket never blocks forever."""
    result_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def _target() -> None:
        try:
            result_q.put((True, fn()))
        except Exception as exc:
            result_q.put((False, exc))

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    try:
        ok, payload = result_q.get(timeout=timeout_s)
    except queue.Empty:
        raise TimeoutError(f"LLM call timed out after {timeout_s:.0f}s.")
    if ok:
        return payload
    raise payload


def _call_with_rate_limit_retry(
    fn: Callable[[], Any],
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
    timeout_s: float = DEFAULT_CALL_TIMEOUT_SECONDS,
) -> Any:
    """Retries transient Groq HTTP 429 errors with visible logs and a hard per-call timeout."""
    for attempt in range(max_retries + 1):
        try:
            return _run_with_timeout(fn, timeout_s=timeout_s)
        except Exception as exc:
            if is_daily_quota_error(exc):
                print(
                    f"    [LLM QUOTA] Daily Groq limit reached (skipping retry): {str(exc)[:320]}",
                    flush=True,
                )
                raise
            if attempt >= max_retries or not is_rate_limit_error(exc):
                raise
            wait_s = parse_retry_after_seconds(str(exc), attempt)
            print(
                f"    [LLM 429] Waiting {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit.")


def invoke_text(llm: Any, messages: list[BaseMessage]) -> tuple[str, dict[str, int]]:
    """Invokes a chat LLM with HTTP 429 backoff, visible logs, and timeout."""
    msg = _call_with_rate_limit_retry(lambda: llm.invoke(messages))
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    return content.strip(), extract_usage(msg)


def invoke_structured(
    llm: Any,
    schema: type[T],
    messages: list[BaseMessage],
    method: str = "json_schema",
) -> tuple[T | None, dict[str, int], str | None]:
    """
    Invokes Groq structured output with HTTP 429 backoff, visible logs, timeout, and `include_raw=True`.
    Returns (parsed_model_or_none, usage_dict, error_or_none).
    """
    structured = llm.with_structured_output(
        schema,
        method=method,
        include_raw=True,
    )
    try:
        result = _call_with_rate_limit_retry(lambda: structured.invoke(messages))
        raw_msg = result.get("raw")
        parsed = result.get("parsed")
        parsing_error = result.get("parsing_error")
        usage = extract_usage(raw_msg)
        if parsing_error is not None or parsed is None:
            return None, usage, str(parsing_error or "Structured output returned None.")
        return parsed, usage, None
    except Exception as exc:
        return None, empty_usage(), str(exc)


def make_trace_event(
    node: str,
    status: str,
    latency_ms: float,
    usage: dict[str, int],
    detail: str = "",
) -> dict[str, Any]:
    """Creates a normalized trace entry for AgentState.trace and Phase 9 observability."""
    return {
        "node": node,
        "status": status,
        "latency_ms": round(latency_ms, 1),
        "llm_calls": int(usage.get("llm_calls", 0)),
        "input_tokens": int(usage.get("input_tokens", 0)),
        "output_tokens": int(usage.get("output_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "detail": detail,
    }


def resolve_agent_query(state: dict[str, Any], source_key: str) -> str:
    """Chooses the sub-query for this agent, falling back to effective_query or question."""
    sub_queries = state.get("sub_queries") or {}
    candidate = (
        sub_queries.get(source_key)
        or state.get("effective_query")
        or state.get("question")
        or ""
    )
    return str(candidate).strip()