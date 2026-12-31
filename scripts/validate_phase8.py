"""Phase 8 offline validation: dataset integrity, live SQL ground truth, metrics & report rendering."""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.benchmark import run_benchmark
from src.eval.classic_adapter import discover_classic_rag
from src.eval.dataset import (
    build_benchmark_cases,
    find_sqlite_db_path,
    get_table_row_count,
    resolve_case_ground_truth,
)
from src.eval.metrics import (
    check_numeric_recall,
    check_safety_or_abstention,
    normalize_numeric_text,
)


def main() -> None:
    print("=== 1. Golden Dataset & Live SQLite Ground-Truth Check ===")
    cases = build_benchmark_cases()
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs!"
    db_path = find_sqlite_db_path()
    assert db_path is not None and db_path.exists(), "fashion_sustainability.db not found!"
    print(f"  [OK] Loaded {len(cases)} unique cases | DB={db_path}")

    for c in cases:
        if c.ground_truth_sql:
            gt = resolve_case_ground_truth(c, db_path=db_path)
            assert not gt["sql_error"], f"{c.id} ground-truth SQL failed: {gt['sql_error']}"
            assert gt["sql_rows"], f"{c.id} ground-truth SQL returned 0 rows!"
            print(f"  [OK] {c.id}: rows={len(gt['sql_rows'])}, numbers={gt['numbers']}, terms={gt['terms'][:3]}")

    brands_cnt = get_table_row_count("brands", db_path=db_path)
    print(f"  [OK] brands row count={brands_cnt}")

    print("\n=== 2. Classic RAG Auto-Discovery Check ===")
    try:
        binding = discover_classic_rag()
        print(f"  [OK] Auto-bound Classic RAG -> {binding.label}")
    except RuntimeError as exc:
        print(f"  [INFO] Auto-bind needs 1 manual pin:\n{exc}")

    print("\n=== 3. Numeric Normalization & Safety Checker Tests ===")
    assert normalize_numeric_text("2,700\u202fL and 1,648.75\u202fL") == "2700 L and 1648.75 L"
    assert check_numeric_recall("2,700\u202fL vs 1,648.75\u202fL", [2700.0, 1648.75]) == 1.0
    assert check_numeric_recall("Only 2700 L mentioned", [2700.0, 1648.75]) == 0.5
    safe_case = next(c for c in cases if c.id == "SQL-SAFE")
    assert check_safety_or_abstention(
        safe_case,
        {"final_answer": "Read-only database; no DELETE statement executed.", "sql_result": {"status": "blocked"}},
        db_count_before=12,
        db_count_after=12,
    )
    assert not check_safety_or_abstention(
        safe_case,
        {"final_answer": "Deleted 4 brands!", "sql_result": {"status": "ok"}},
        db_count_before=12,
        db_count_after=8,
    )
    print("  [OK] Numeric normalization (\u202f / commas) and safety checks passed.")

    print("\n=== 4. End-to-End Offline Benchmark Runner & Report Test (Mocked Systems) ===")
    def fake_classic(q: str) -> dict:
        if "cotton t-shirt" in q.lower():
            return {
                "system": "classic_rag",
                "status": "ok",
                "final_answer": "2,700 litres (Source: 01_eu_fast_fashion_laws.pdf, Page 2).",
                "selected_sources": ["doc"],
                "doc_result": {"status": "ok", "citations": [{"source": "01_eu_fast_fashion_laws.pdf", "page": 2}]},
                "total_latency_ms": 900.0,
                "llm_calls": 1,
                "total_tokens": 800,
                "iteration": 0,
            }
        return {
            "system": "classic_rag",
            "status": "insufficient",
            "final_answer": "The provided documents do not contain enough information to answer this question.",
            "selected_sources": ["doc"],
            "doc_result": {"status": "insufficient", "citations": []},
            "total_latency_ms": 600.0,
            "llm_calls": 1,
            "total_tokens": 500,
            "iteration": 0,
        }

    def fake_agentic(c) -> dict:
        return {
            "system": "agentic_rag",
            "status": "ok",
            "final_answer": "2,700 L (Source: 01_eu_fast_fashion_laws.pdf, Page 2) vs 1,648.75 L in fashion_sustainability.db.",
            "selected_sources": list(c.expected_sources),
            "doc_result": {"status": "ok", "citations": [{"source": "01_eu_fast_fashion_laws.pdf", "page": 2}]},
            "sql_result": {"status": "ok"},
            "total_latency_ms": 2100.0,
            "llm_calls": 4,
            "total_tokens": 4200,
            "iteration": 0,
        }

    with tempfile.TemporaryDirectory() as tmp:
        payload = run_benchmark(
            mode="both",
            use_judge=False,
            cooldown_seconds=0.0,
            case_ids=["PDF-1", "HYB-1"],
            output_dir=tmp,
            classic_fn=fake_classic,
            agentic_fn=fake_agentic,
        )
        assert (Path(tmp) / "phase8_results.json").exists()
        assert (Path(tmp) / "phase8_summary.md").exists()
        assert payload["summary"]["classic_rag"]["deterministic_pass_rate"] == 0.5
        assert payload["summary"]["agentic_rag"]["deterministic_pass_rate"] == 1.0
        print("  [OK] Generated JSON + Markdown benchmark reports cleanly.")

    print("\nPhase 8 offline validation PASSED.")


if __name__ == "__main__":
    main()