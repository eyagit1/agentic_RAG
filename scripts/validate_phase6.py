"""Phase 6 validation: Mermaid graph, true parallel fan-out, direct route & live multi-source tests."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agents.synthesizer import synthesizer_node
from src.graph import get_graph_mermaid, route_to_agents, run_agentic_rag
from src.state import AgentState, create_initial_state


def test_parallel_fanout_timing() -> None:
    """Proves LangGraph Send executes 3 agents concurrently and invokes Synthesizer ONCE."""
    synth_calls = [0]

    def stub_orch(state: AgentState) -> dict:
        return {
            "selected_sources": ["doc", "sql", "web"],
            "sub_queries": {"doc": "d", "sql": "s", "web": "w"},
            "routing_reason": "parallel timing test",
            "agent_calls": ["orchestrator"],
            "trace": [{"node": "orchestrator", "status": "ok", "latency_ms": 0.0, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "detail": ""}],
        }

    def make_slow_stub(name: str, key: str, delay: float = 0.4):
        def _node(state: AgentState) -> dict:
            time.sleep(delay)
            return {
                key: {"agent": name, "status": "ok", "answer": f"{name} ok", "citations": [], "sources": [], "sql": "SELECT 1", "row_count": 1, "formatted_table": ""},
                "agent_calls": [name],
                "trace": [{"node": name, "status": "ok", "latency_ms": delay * 1000, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "detail": ""}],
            }
        return _node

    def counting_synth(state: AgentState) -> dict:
        synth_calls[0] += 1
        return {
            "final_answer": "merged",
            "agent_calls": ["synthesizer"],
        }

    builder = StateGraph(AgentState)
    builder.add_node("orchestrator", stub_orch)
    builder.add_node("doc_agent", make_slow_stub("doc_agent", "doc_result", 0.4))
    builder.add_node("sql_agent", make_slow_stub("sql_agent", "sql_result", 0.4))
    builder.add_node("web_agent", make_slow_stub("web_agent", "web_result", 0.4))
    builder.add_node("synthesizer", counting_synth)
    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        route_to_agents,
        ["doc_agent", "sql_agent", "web_agent", "synthesizer"],
    )
    builder.add_edge("doc_agent", "synthesizer")
    builder.add_edge("sql_agent", "synthesizer")
    builder.add_edge("web_agent", "synthesizer")
    builder.add_edge("synthesizer", END)

    g = builder.compile()
    t0 = time.perf_counter()
    res = g.invoke(create_initial_state("parallel test"))
    elapsed = time.perf_counter() - t0

    assert synth_calls[0] == 1, f"Expected synthesizer once, got {synth_calls[0]}"
    assert sorted(res["agent_calls"]) == ["doc_agent", "orchestrator", "sql_agent", "synthesizer", "web_agent"]
    assert elapsed < 0.95, f"Expected parallel <0.95s (vs ~1.2s sequential), got {elapsed:.2f}s"
    print(f"  [OK] 3x 0.4s stubs finished in {elapsed:.2f}s (parallel!), synthesizer called {synth_calls[0]} time.")


def test_direct_route_offline() -> None:
    """Verifies empty selected_sources skips all 3 agents cleanly."""
    state = create_initial_state("Hello!")
    state["selected_sources"] = []
    state["final_answer"] = "Hello! I am Atelier Eco."
    route = route_to_agents(state)
    assert route == "synthesizer"
    out = synthesizer_node(state)
    assert out["final_answer"] == "Hello! I am Atelier Eco."
    assert out["citations"] == []
    print("  [OK] Direct route bypassed all 3 agents with 0 extra LLM calls.")


def _print_run(label: str, state: dict) -> None:
    print(f"\n--- {label} ---")
    print(f"  selected_sources : {state['selected_sources']}")
    print(f"  agent_calls      : {state['agent_calls']}")
    print(f"  routing_reason   : {state['routing_reason']}")
    print(f"  llm_calls        : {state['llm_calls']} | total_tokens={state['total_tokens']} | wall_ms={state['total_latency_ms']}")
    sum_agent_ms = sum(t["latency_ms"] for t in state["trace"] if t["node"].endswith("_agent"))
    if len(state["selected_sources"]) >= 2:
        print(f"  parallel check   : sum_agent_ms={sum_agent_ms:.1f} vs wall_ms={state['total_latency_ms']}")
    print(f"  citations ({len(state['citations'])})    : {[c['label'] for c in state['citations'][:4]]}")
    ans_preview = state["final_answer"].replace("\n", "\n    ")
    print(f"  answer preview   :\n    {ans_preview[:500]}" + ("..." if len(ans_preview) > 500 else ""))
    if state["errors"]:
        print(f"  errors           : {state['errors']}")


def main() -> None:
    print("=== 1. Compiled Graph Mermaid Diagram ===")
    print(get_graph_mermaid())

    print("=== 2. Offline True Parallel Fan-Out & Single-Synthesizer Test ===")
    test_parallel_fanout_timing()

    print("\n=== 3. Offline Direct Route Test ===")
    test_direct_route_offline()

    print("\n=== 4. Live Routing Suite (Single, Parallel Hybrid, Direct & Follow-Up) ===")

    # 4a. Direct greeting
    r_hi = run_agentic_rag("Hello! What can you help me with?")
    _print_run("Direct Greeting", r_hi)
    assert r_hi["selected_sources"] == []

    # 4b. Out-of-scope refusal
    r_oos = run_agentic_rag("Who won the FIFA World Cup in 2022?")
    _print_run("Out-of-Scope", r_oos)
    assert r_oos["selected_sources"] in ([], ["doc"])

    # 4c. Doc-only
    r_doc = run_agentic_rag("How much fresh water is needed to make a single cotton t-shirt according to EU documents?")
    _print_run("Doc-Only", r_doc)
    assert r_doc["selected_sources"] == ["doc"]

    # 4d. SQL-only
    r_sql = run_agentic_rag("Which 3 materials in our database have the highest recyclability score?")
    _print_run("SQL-Only", r_sql)
    assert r_sql["selected_sources"] == ["sql"]

    # 4e. Web-only
    r_web = run_agentic_rag("What are the latest 2026 EU Digital Product Passport news updates for textiles?")
    _print_run("Web-Only", r_web)
    assert "web" in r_web["selected_sources"]

    # 4f. 2-source parallel (Doc + SQL)
    r_doc_sql = run_agentic_rag(
        "Compare the EU document water figure for a single cotton t-shirt against the cotton t-shirts in our database."
    )
    _print_run("2-Source Hybrid (Doc + SQL)", r_doc_sql)
    assert set(["doc", "sql"]).issubset(set(r_doc_sql["selected_sources"]))

    # 4g. 3-source parallel (Doc + SQL + Web)
    r_all = run_agentic_rag(
        "Explain Extended Producer Responsibility (EPR) from the EU documents, "
        "check which brands in our database are EPR-ready, and search the web for the latest 2026 textile EPR updates."
    )
    _print_run("3-Source Hybrid (Doc + SQL + Web)", r_all)
    assert set(["doc", "sql", "web"]).issubset(set(r_all["selected_sources"]))

    # 4h. Multi-turn follow-up resolution
    history = [
        HumanMessage(content="How much fresh water does one cotton t-shirt need according to EU PDFs?"),
        AIMessage(content="About 2,700 litres of fresh water (Source: 01_eu_fast_fashion_laws.pdf, Page 2)."),
    ]
    r_fu = run_agentic_rag(
        "And how does that compare to the average water usage of cotton t-shirts in our database?",
        history_messages=history,
    )
    _print_run("Multi-Turn Follow-Up", r_fu)
    print(f"  effective_query  : {r_fu['effective_query']}")
    assert "sql" in r_fu["selected_sources"]

    print("\nPhase 6 validation PASSED.")


if __name__ == "__main__":
    main()