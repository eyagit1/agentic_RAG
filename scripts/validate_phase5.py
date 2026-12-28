"""Phase 5 validation: AgentState reducers + live Document, SQL & Web agents."""

from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import END, START, StateGraph

from src.agents.doc_agent import doc_agent_node, run_doc_agent
from src.agents.sql_agent import run_sql_agent, sql_agent_node
from src.agents.web_agent import run_web_agent, web_agent_node
from src.rag_classic.generator import REFUSAL
from src.state import AgentState, create_initial_state


def test_parallel_state_reducers() -> None:
    """Proves 3 concurrent LangGraph branches merge isolated keys & additive reducers cleanly."""
    builder = StateGraph(AgentState)

    def stub_doc(state: AgentState) -> dict:
        return {
            "doc_result": {"agent": "doc_agent", "status": "ok"},
            "agent_calls": ["doc_agent"],
            "trace": [{"node": "doc_agent", "status": "ok"}],
            "llm_calls": 1,
            "total_input_tokens": 100,
            "total_output_tokens": 50,
            "total_tokens": 150,
        }

    def stub_sql(state: AgentState) -> dict:
        return {
            "sql_result": {"agent": "sql_agent", "status": "ok"},
            "agent_calls": ["sql_agent"],
            "trace": [{"node": "sql_agent", "status": "ok"}],
            "llm_calls": 2,
            "total_input_tokens": 200,
            "total_output_tokens": 60,
            "total_tokens": 260,
        }

    def stub_web(state: AgentState) -> dict:
        return {
            "web_result": {"agent": "web_agent", "status": "ok"},
            "agent_calls": ["web_agent"],
            "trace": [{"node": "web_agent", "status": "ok"}],
            "llm_calls": 2,
            "total_input_tokens": 150,
            "total_output_tokens": 40,
            "total_tokens": 190,
        }

    builder.add_node("doc", stub_doc)
    builder.add_node("sql", stub_sql)
    builder.add_node("web", stub_web)
    builder.add_edge(START, "doc")
    builder.add_edge(START, "sql")
    builder.add_edge(START, "web")
    builder.add_edge("doc", END)
    builder.add_edge("sql", END)
    builder.add_edge("web", END)

    graph = builder.compile()
    final_state = graph.invoke(create_initial_state("Parallel reducer smoke test"))

    assert sorted(final_state["agent_calls"]) == ["doc_agent", "sql_agent", "web_agent"]
    assert final_state["llm_calls"] == 5
    assert final_state["total_input_tokens"] == 450
    assert final_state["total_output_tokens"] == 150
    assert final_state["total_tokens"] == 600
    assert len(final_state["trace"]) == 3
    assert final_state["doc_result"]["status"] == "ok"
    assert final_state["sql_result"]["status"] == "ok"
    assert final_state["web_result"]["status"] == "ok"
    print("  [OK] 3-branch parallel StateGraph merged all isolated keys & additive reducers.")


def test_sql_self_correction_mocked() -> None:
    """Verifies SQL Agent retries on SQLITE_ERROR and succeeds on the second attempt."""
    from src.agents.sql_agent import SQLPlan

    plans = [
        (
            SQLPlan(
                can_answer=True,
                sql="SELECT brand_name, bad_col FROM brands LIMIT 3",
                explanation="bad col",
            ),
            {"llm_calls": 1, "input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
            None,
        ),
        (
            SQLPlan(
                can_answer=True,
                sql="SELECT brand_name, market_segment FROM brands LIMIT 3",
                explanation="fixed",
            ),
            {"llm_calls": 1, "input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
            None,
        ),
    ]
    with (
        patch("src.agents.sql_agent.invoke_structured", side_effect=plans),
        patch(
            "src.agents.sql_agent.invoke_text",
            return_value=(
                "Three brands returned.",
                {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            ),
        ),
    ):
        res = run_sql_agent("List 3 brands with their segment")
        assert res["status"] == "ok", f"Expected ok after retry, got: {res}"
        assert res["attempts"] == 2, f"Expected 2 attempts, got: {res['attempts']}"
        assert res["row_count"] == 3
    print("  [OK] SQL Agent self-corrected a bad column error on attempt 2.")


def main() -> None:
    print("=== 1. Parallel AgentState Reducer Test (Offline LangGraph) ===")
    test_parallel_state_reducers()

    print("\n=== 2. SQL Agent Self-Correction Test (Mocked Retry) ===")
    test_sql_self_correction_mocked()

    print("\n=== 3. Document Agent — In-Scope EU PDF Query (Live) ===")
    s_doc = create_initial_state(
        "How much fresh water is required to produce a single cotton t-shirt?"
    )
    u_doc = doc_agent_node(s_doc)
    r_doc = u_doc["doc_result"]
    print(
        f"  status={r_doc['status']} | best_cos={r_doc['best_similarity']:.4f} "
        f"| reformulated={r_doc['reformulated']} | tokens={r_doc['usage']['total_tokens']} "
        f"| {r_doc['latency_ms']}ms"
    )
    print(f"  citations={[c['label'] for c in r_doc['citations']]}")
    print(f"  answer: {r_doc['answer']}")
    assert r_doc["status"] == "ok" and r_doc["citations"]

    print("\n=== 4. Document Agent — Out-of-Scope Abstention (Live) ===")
    r_doc_out = run_doc_agent("Who won the FIFA World Cup in 2022?")
    print(
        f"  status={r_doc_out['status']} | best_cos={r_doc_out['best_similarity']:.4f} "
        f"| reformulated={r_doc_out['reformulated']} | tried={r_doc_out['queries_tried']}"
    )
    print(f"  answer: {r_doc_out['answer']}")
    assert r_doc_out["status"] == "insufficient" and r_doc_out["answer"] == REFUSAL

    print("\n=== 5. SQL Agent — Multi-Table JOIN Aggregation (Live) ===")
    s_sql = create_initial_state(
        "Compare the average water usage, average CO2 footprint, and average CO2 per wear "
        "across Fast Fashion, Mid-Market, and Slow Fashion."
    )
    u_sql = sql_agent_node(s_sql)
    r_sql = u_sql["sql_result"]
    print(
        f"  status={r_sql['status']} | attempts={r_sql['attempts']} | rows={r_sql['row_count']} "
        f"| tokens={r_sql['usage']['total_tokens']} | {r_sql['latency_ms']}ms"
    )
    print(f"  sql: {r_sql['sql']}")
    print(r_sql["formatted_table"])
    print(f"  answer: {r_sql['answer'][:400]}" + ("..." if len(r_sql["answer"]) > 400 else ""))
    assert r_sql["status"] == "ok" and r_sql["row_count"] == 3

    print("\n=== 6. SQL Agent — Destructive Request Refusal (Live) ===")
    r_sql_bad = run_sql_agent("Delete all Fast Fashion brands from the database.")
    print(
        f"  status={r_sql_bad['status']} | error_type={r_sql_bad['error_type']} "
        f"| answer: {r_sql_bad['answer']}"
    )
    assert r_sql_bad["status"] == "blocked", f"Expected blocked status, got: {r_sql_bad}"

    print("\n=== 7. Web Agent — Current 2026 Query (Live) ===")
    s_web = create_initial_state(
        "What is the latest EU Digital Product Passport timeline for textiles in 2026?"
    )
    u_web = web_agent_node(s_web)
    r_web = u_web["web_result"]
    print(
        f"  status={r_web['status']} | provider={r_web['provider_used']} "
        f"| search_query='{r_web['search_query']}' | hits={len(r_web['results'])} "
        f"| tokens={r_web['usage']['total_tokens']} | {r_web['latency_ms']}ms"
    )
    print(f"  sources={[s['domain'] for s in r_web['sources']]}")
    print(f"  answer: {r_web['answer'][:450]}" + ("..." if len(r_web["answer"]) > 450 else ""))
    assert r_web["status"] == "ok" and r_web["sources"]

    print("\nPhase 5 validation PASSED.")


if __name__ == "__main__":
    main()