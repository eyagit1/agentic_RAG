"""Streamlit demo for Atelier Eco. Run with: streamlit run app.py"""

import re
from typing import Any

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.utils import is_daily_quota_error
from src.config import settings
from src.eval.classic_adapter import discover_classic_rag
from src.graph import run_agentic_rag
from src.single_agent import run_single_agent
from src.tools.document_tool import get_vector_store

AGENTIC, SINGLE, CLASSIC = "Agentic RAG (multi-agent)", "Agentic RAG (single agent)", "Classic RAG"
MEMORY_TURNS = 3  # recent question/answer pairs passed to the orchestrator
MAX_ITERATIONS = 1  # same bound as the benchmark, to limit Groq requests


def redact(text: str) -> str:
    """Hides account identifiers and keys that provider error messages can contain."""
    return re.sub(r"\b(org|gsk)_\w+", r"\1_***", str(text))


def safe_markdown(text: str) -> str:
    """Model and web text is untrusted: no remote images, and no accidental LaTeX."""
    return text.replace("![", "[").replace("$", "\\$").replace("<br>", " ")


def recent_history(turns: list[dict[str, Any]]) -> list:
    messages = []
    for turn in [t for t in turns if t["ok"]][-MEMORY_TURNS:]:
        messages += [HumanMessage(content=turn["question"]), AIMessage(content=turn["answer"])]
    return messages


def answer_question(mode: str, question: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    turn = {"question": question, "mode": mode, "ok": False, "result": {}}
    try:
        if mode in (AGENTIC, SINGLE):
            result = (run_agentic_rag if mode == AGENTIC else run_single_agent)(
                question=question,
                max_iterations=MAX_ITERATIONS,
                history_messages=recent_history(turns),
            )
        else:  # the baseline stays single-turn, exactly as benchmarked
            get_vector_store()  # builds the PDF index on first use
            result = discover_classic_rag().fn(question)
    except Exception as exc:
        turn["answer"] = f"The request failed: {redact(exc)}"
        turn["quota"] = is_daily_quota_error(exc)
        return turn
    errors = [str(e) for e in result.get("errors") or []]
    turn.update(
        result=result,
        answer=result.get("final_answer") or "No answer was produced.",
        ok=not errors,
        quota=any(is_daily_quota_error(RuntimeError(e)) for e in errors),
    )
    return turn


def render_trace(turn: dict[str, Any]) -> None:
    result = turn["result"]
    cols = st.columns(4)
    cols[0].metric("LLM calls", result.get("llm_calls", 0))
    cols[1].metric("Tokens", result.get("total_tokens", 0),
                   help=f"Input {result.get('total_input_tokens', 0)}, output {result.get('total_output_tokens', 0)}")
    cols[2].metric("Latency", f"{result.get('total_latency_ms', 0) / 1000:.1f} s")
    cols[3].metric("Retries", result.get("iteration", 0))
    st.markdown(f"**Routed sources:** {', '.join(result.get('selected_sources') or []) or 'none (direct reply)'}")
    if result.get("routing_reason"):
        st.caption(result["routing_reason"])
    for source, query in (result.get("sub_queries") or {}).items():
        st.text(f"{source}: {query}")
    if result.get("trace"):
        st.dataframe(
            pd.DataFrame(result["trace"]).assign(detail=lambda d: d["detail"].map(redact)),
            hide_index=True,
        )
    for entry in result.get("eval_history") or []:
        note = entry.get("feedback") or "; ".join(entry.get("issues") or []) or "OK"
        st.text(f"Evaluator ({entry.get('mode')}): {entry.get('verdict')}. {redact(note)}")
    for error in result.get("errors") or []:
        st.warning(redact(error))


def render_turn(turn: dict[str, Any]) -> None:
    result = turn["result"]
    with st.chat_message("user"):
        st.markdown(safe_markdown(turn["question"]))
    with st.chat_message("assistant"):
        st.caption(turn["mode"])
        if turn.get("quota"):
            st.warning("The Groq daily request limit is reached. Try again later.")
        sql = result.get("sql_result") or {}
        table = sql.get("formatted_table") or ""
        answer = turn["answer"].replace(table, "") if table else turn["answer"]
        st.markdown(safe_markdown(answer))

        if sql.get("status") == "ok":
            st.caption("SQL result from the synthetic database `fashion_sustainability.db`")
            st.dataframe(pd.DataFrame(sql["rows"], columns=sql["columns"]), hide_index=True)
            st.code(sql["sql"], language="sql")

        citations = result.get("citations") or []
        pdfs = [c for c in citations if c.get("type") == "pdf"]
        webs = [c for c in citations if c.get("type") == "web"]
        if pdfs:
            st.markdown("**Retrieved PDF pages**\n" + "\n".join(f"- {c['label']}" for c in pdfs))
        if webs:
            # Search returns unrelated pages too: list the ones the answer links to, if any.
            cited = [c for c in webs if c["url"] in turn["answer"]]
            title = "Web sources" if cited else "Retrieved web results"
            st.markdown(f"**{title}**\n" + "\n".join(f"- {c['url']} ({c.get('source_tier')})" for c in cited or webs))

        if result:
            with st.expander("Agent trace"):
                render_trace(turn)


st.set_page_config(page_title="Atelier Eco", page_icon="🌿")
st.title("🌿 Atelier Eco")
st.caption("Sustainable and slow fashion assistant")

turns = st.session_state.setdefault("turns", [])

with st.sidebar:
    mode = st.radio("System", [AGENTIC, SINGLE, CLASSIC])
    if mode == CLASSIC:
        st.caption("PDF documents only. Each question is answered on its own.")
    elif mode == SINGLE:
        st.caption("One agent calls the document, SQL and web tools itself, step by step.")
    else:
        st.caption("An orchestrator delegates to document, SQL, web and greenwashing agents.")
    if st.button("Clear Chat"):
        turns.clear()
    st.info(
        "Brand, material and garment data are synthetic (`fashion_sustainability.db`). "
        "The free Groq tier limits requests per day and tokens per minute, so answers can "
        "pause or fail."
    )
    st.caption(f"Model: {settings.llm_model}")

for past in turns:
    render_turn(past)

question = st.chat_input("Ask about EU textile rules, the product database, recent news, or paste a marketing claim", submit_mode="disable")
if question and question.strip():
    with st.status("Working...") as status:
        turn = answer_question(mode, question.strip(), turns)
        status.update(label="Done" if turn["ok"] else "Finished with problems",
                      state="complete" if turn["ok"] else "error")
    turns.append(turn)
    render_turn(turn)
