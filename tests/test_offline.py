"""Mocked tests: no Groq, web or embedding calls."""

from unittest.mock import patch

import pytest

from src.agents import evaluator, sql_agent, synthesizer, utils
from src.agents.orchestrator import ORCHESTRATOR_SYSTEM_PROMPT
from src.eval import benchmark, metrics
from src.eval.dataset import build_benchmark_cases

RPD = "429 rate_limit_exceeded on requests per day (RPD): org_abc123"
USAGE = {"llm_calls": 1, "input_tokens": 1, "output_tokens": 1, "total_tokens": 2}


def test_daily_quota_fails_fast():
    calls = []

    def fail():
        calls.append(1)
        raise RuntimeError(RPD)

    with pytest.raises(RuntimeError):
        utils._call_with_rate_limit_retry(fail)
    assert len(calls) == 1


def test_dataset_and_prompt_rules():
    ids = [c.id for c in build_benchmark_cases()]
    assert len(ids) == len(set(ids)) == 20
    assert "2,700" not in ORCHESTRATOR_SYSTEM_PROMPT


def test_full_refusal_rule():
    cited = "Goals are durability (Source: a.pdf, Page 1)."
    assert metrics.is_full_refusal("") and metrics.is_full_refusal(metrics.REFUSAL)
    assert not metrics.is_full_refusal(f"{cited} {metrics.REFUSAL}")


def test_term_recall_ignores_hyphens():
    assert metrics.check_term_recall("tackle green\u2011washing", ["greenwash"]) == 1.0
    assert metrics.check_term_recall("Mid-Market", ["Mid-Market"]) == 1.0
    assert metrics.check_term_recall("nothing", ["greenwash"]) == 0.0


def test_web_question_needs_a_linked_source():
    case = next(c for c in build_benchmark_cases() if c.id == "WEB-1")
    result = {"system": "agentic_rag", "selected_sources": ["web"], "final_answer": "There were several updates."}
    truth = {"numbers": [], "terms": []}
    assert not metrics.evaluate_result(case, result, truth, use_judge=False)["deterministic_pass"]
    result["final_answer"] += " [europa.eu](https://europa.eu/a)"
    assert metrics.evaluate_result(case, result, truth, use_judge=False)["deterministic_pass"]


def test_resume_skips_saved_and_never_saves_quota_rows(tmp_path):
    def run(fn, resume):
        return benchmark.run_benchmark(
            mode="agentic", use_judge=False, cooldown_seconds=0, case_ids=["DIR-1", "OOS-1"],
            output_dir=tmp_path, agentic_fn=fn, resume=resume,
        )

    ok = {"system": "agentic_rag", "final_answer": "Hello", "selected_sources": [], "total_tokens": 5}
    first = run(lambda c: {**ok, "errors": [RPD], "total_tokens": 0} if c.id == "DIR-1" else ok, False)
    assert [r["case_id"] for r in first["records"]] == ["OOS-1"]
    assert len(run(lambda c: ok, True)["records"]) == 2


def test_sql_node_skips_summary_call():
    plan = sql_agent.SQLPlan(can_answer=True, sql="SELECT material_name FROM materials LIMIT 2", explanation="x")
    with patch.object(sql_agent, "get_llm"), \
         patch.object(sql_agent, "invoke_structured", return_value=(plan, USAGE, None)), \
         patch.object(sql_agent, "invoke_text", side_effect=AssertionError):
        assert sql_agent.sql_agent_node({"question": "materials"})["llm_calls"] == 1


def test_rewrite_keeps_synthetic_disclosure():
    state = {
        "selected_sources": ["sql"],
        "sql_result": {"status": "ok", "answer": "t", "formatted_table": "t", "sql": "SELECT 1"},
        "evaluation_feedback": "fix",
    }
    rewritten = ("From fashion_sustainability.db: 9", USAGE)
    with patch.object(synthesizer, "get_llm"), patch.object(synthesizer, "invoke_text", return_value=rewritten):
        assert "synthetic" in synthesizer.synthesizer_node(state)["final_answer"]


def test_deterministic_feedback_is_kept():
    state = {"selected_sources": ["sql"], "max_iterations": 1, "final_answer": "9",
             "sql_result": {"status": "ok", "row_count": 1, "sql": "SELECT 1"}}
    assert evaluator.evaluator_node(state)["eval_history"][0]["feedback"]
