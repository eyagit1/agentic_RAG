"""Phase 7 validation: 429 retry, deterministic checks, bounded loop & live self-correction."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage

from src.agents.evaluator import (
    EvaluationDecision,
    evaluator_node,
    run_deterministic_checks,
)
from src.agents.utils import is_rate_limit_error, parse_retry_after_seconds
from src.graph import get_graph_mermaid, run_agentic_rag
from src.state import create_initial_state


def test_rate_limit_helpers() -> None:
    assert is_rate_limit_error(RuntimeError("Error code: 429 - rate_limit_exceeded"))
    assert not is_rate_limit_error(RuntimeError("No such column: foo"))
    assert abs(parse_retry_after_seconds("Please try again in 6s.", 0) - 6.5) < 1e-6
    assert abs(parse_retry_after_seconds("Please try again in 800ms.", 0) - 1.1) < 1e-6
    print("  [OK] HTTP 429 detector and retry-after parser passed.")


def test_deterministic_checks() -> None:
    # 1. Fake PDF citation caught
    s_pdf = create_initial_state("Water for cotton t-shirt?")
    s_pdf["selected_sources"] = ["doc"]
    s_pdf["doc_result"] = {
        "status": "ok",
        "citations": [{"source": "01_eu_fast_fashion_laws.pdf", "page": 2}],
    }
    s_pdf["final_answer"] = "2,700 L (Source: fake_doc.pdf, Page 9)."
    c1 = run_deterministic_checks(s_pdf)
    assert not c1["ok"] and c1["suggested_verdict"] == "resynthesize"

    # 2. Fake Web URL caught
    s_web = create_initial_state("DPP updates?")
    s_web["selected_sources"] = ["web"]
    s_web["web_result"] = {
        "status": "ok",
        "sources": [{"url": "https://circulareconomy.europa.eu/real"}],
    }
    s_web["final_answer"] = "See https://hallucinated.example.com/fake."
    c2 = run_deterministic_checks(s_web)
    assert not c2["ok"] and c2["suggested_verdict"] == "resynthesize"

    # 3. SQL 0-row category LIKE 'cotton t-shirt' caught -> retry sql
    s_sql = create_initial_state("Cotton t-shirts?")
    s_sql["selected_sources"] = ["sql"]
    s_sql["sql_result"] = {
        "status": "ok",
        "sql": "SELECT * FROM garments WHERE category LIKE '%cotton t-shirt%'",
        "row_count": 0,
    }
    s_sql["final_answer"] = "No data in fashion_sustainability.db."
    c3 = run_deterministic_checks(s_sql)
    assert not c3["ok"] and c3["suggested_verdict"] == "retry_agents" and c3["retry_sources"] == ["sql"]

    # 4. Transient 429 error caught -> retry failed source only
    s_err = create_initial_state("EPR status?")
    s_err["selected_sources"] = ["doc", "sql"]
    s_err["doc_result"] = {"status": "error", "error": "Error code: 429 rate_limit_exceeded"}
    s_err["sql_result"] = {"status": "ok", "sql": "SELECT 1", "row_count": 1}
    s_err["final_answer"] = "Database shows 1 row in fashion_sustainability.db."
    c4 = run_deterministic_checks(s_err)
    assert not c4["ok"] and c4["retry_sources"] == ["doc"]

    print("  [OK] Deterministic checks caught fake PDF citation, fake URL, SQL 0-row, and transient 429.")


def test_bounded_loop_termination() -> None:
    """Guarantees evaluator stops looping unconditionally once iteration >= max_iterations."""
    state = create_initial_state("Cotton t-shirt?", max_iterations=1)
    state["selected_sources"] = ["doc"]
    state["doc_result"] = {"status": "ok", "citations": [{"source": "01_eu_fast_fashion_laws.pdf", "page": 2}]}
    state["final_answer"] = "Answer missing citation."
    state["iteration"] = 1

    out = evaluator_node(state)
    assert out["evaluation_verdict"] == "abstain"
    assert out["retry_sources"] == []
    assert "Quality check note" in out["final_answer"]
    print("  [OK] Evaluator terminated unconditionally at max_iterations with limitation note.")


def test_targeted_retry_graph_mocked() -> None:
    """Tests full LangGraph retry loop: SQL misses on pass 1 -> Evaluator -> prepare_retry -> SQL succeeds on pass 2."""
    from src.graph import build_graph

    sql_calls = [0]

    def mock_orch(state):
        return {
            "effective_query": state["question"],
            "selected_sources": ["doc", "sql"],
            "sub_queries": {"doc": "cotton water", "sql": "cotton t-shirts"},
            "routing_reason": "test",
            "agent_calls": ["orchestrator"],
        }

    def mock_doc(state):
        return {
            "doc_result": {
                "agent": "doc_agent",
                "status": "ok",
                "answer": "2,700 L (Source: 01_eu_fast_fashion_laws.pdf, Page 2).",
                "citations": [{"source": "01_eu_fast_fashion_laws.pdf", "page": 2, "label": "Source: 01_eu_fast_fashion_laws.pdf, Page 2"}],
            },
            "agent_calls": ["doc_agent"],
        }

    def mock_sql(state):
        sql_calls[0] += 1
        if sql_calls[0] == 1:
            return {
                "sql_result": {
                    "agent": "sql_agent",
                    "status": "ok",
                    "sql": "SELECT * FROM garments WHERE category LIKE '%cotton t-shirt%'",
                    "row_count": 0,
                    "formatted_table": "0 rows",
                    "answer": "No rows found in fashion_sustainability.db.",
                },
                "agent_calls": ["sql_agent"],
            }
        return {
            "sql_result": {
                "agent": "sql_agent",
                "status": "ok",
                "sql": "SELECT AVG(water_usage_liters) FROM garments g JOIN materials m ON g.material_id=m.material_id WHERE g.category='T-Shirt' AND m.material_name LIKE '%Cotton%'",
                "row_count": 1,
                "formatted_table": "| avg |\n| --- |\n| 1648.75 |",
                "answer": "Average is 1,648.75 L in fashion_sustainability.db.",
            },
            "agent_calls": ["sql_agent"],
        }

    def mock_synth(state):
        d = state["doc_result"]["answer"]
        s = state["sql_result"]["answer"]
        return {"final_answer": f"{d} {s}", "agent_calls": ["synthesizer"]}

    judge_pass = (
        EvaluationDecision(
            verdict="pass",
            faithfulness_ok=True,
            completeness_ok=True,
            citations_ok=True,
            feedback="OK",
        ),
        {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        None,
    )

    with (
        patch("src.graph.orchestrator_node", mock_orch),
        patch("src.graph.doc_agent_node", mock_doc),
        patch("src.graph.sql_agent_node", mock_sql),
        patch("src.graph.synthesizer_node", mock_synth),
        patch("src.agents.evaluator.invoke_structured", return_value=judge_pass),
    ):
        g = build_graph()
        res = g.invoke(create_initial_state("Compare cotton t-shirt water use", max_iterations=2))

    assert sql_calls[0] == 2, f"Expected SQL retried once, got {sql_calls[0]}"
    assert res["agent_calls"].count("doc_agent") == 1, "doc_agent should NOT have re-run!"
    assert res["agent_calls"].count("prepare_retry") == 1
    assert res["evaluation_verdict"] == "pass"
    assert res["iteration"] == 1
    assert "1,648.75" in res["final_answer"]
    print("  [OK] Targeted retry re-ran ONLY sql_agent (kept doc_agent cached) and passed on iteration 1.")


def main() -> None:
    print("=== 1. Mermaid Topology (with Evaluator & Bounded Retry Loop) ===")
    print(get_graph_mermaid())

    print("=== 2. Offline Tests (429 Backoff, Deterministic QA, Loop Bound & Targeted Retry) ===")
    test_rate_limit_helpers()
    test_deterministic_checks()
    test_bounded_loop_termination()
    test_targeted_retry_graph_mocked()

    print("\n=== 3. Live Test A — Multi-Turn Cotton T-Shirt Follow-Up (Previously 0 SQL Rows!) ===")
    history = [
        HumanMessage(content="How much fresh water does one cotton t-shirt need according to EU PDFs?"),
        AIMessage(content="About 2,700 litres of fresh water (Source: 01_eu_fast_fashion_laws.pdf, Page 2)."),
    ]
    r1 = run_agentic_rag(
        "And how does that compare to the average water usage of cotton t-shirts in our database?",
        history_messages=history,
        max_iterations=1,
    )
    print(f"  agent_calls : {r1['agent_calls']}")
    print(f"  iteration   : {r1['iteration']} | verdict={r1['evaluation_verdict']} | tokens={r1['total_tokens']} | wall_ms={r1['total_latency_ms']}")
    print(f"  sql         : {(r1.get('sql_result') or {}).get('sql', '')}")
    print(f"  answer      :\n{r1['final_answer'][:650]}" + ("..." if len(r1['final_answer']) > 650 else ""))
    assert (r1.get("sql_result") or {}).get("row_count", 0) >= 1, "Expected SQL to return cotton t-shirt rows!"

    print("\n  (Cooling down 10s to respect Groq 10 RPM tier...)")
    time.sleep(10)

    print("\n=== 4. Live Test B — Direct Greeting Fast-Path (Evaluator Skipped, 0 Extra LLM Calls) ===")
    r2 = run_agentic_rag("Hi! What can Atelier Eco do?", max_iterations=1)
    print(f"  agent_calls : {r2['agent_calls']} | llm_calls={r2['llm_calls']} | verdict={r2['evaluation_verdict']}")
    assert r2["llm_calls"] == 1 and r2["evaluation_verdict"] == "pass"

    print("\nPhase 7 validation PASSED.")


if __name__ == "__main__":
    main()