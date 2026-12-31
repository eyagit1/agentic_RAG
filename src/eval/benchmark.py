"""End-to-end Classic RAG vs. Agentic RAG benchmark runner & Markdown report generator."""

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import queue
from statistics import mean
import threading
import time
from typing import Any, Callable

from src.agents.utils import is_daily_quota_error, is_rate_limit_error
from src.config import settings
from src.eval.classic_adapter import discover_classic_rag
from src.eval.dataset import (
    EvalCase,
    build_benchmark_cases,
    find_sqlite_db_path,
    get_table_row_count,
    resolve_case_ground_truth,
)
from src.eval.metrics import evaluate_result
from src.graph import run_agentic_rag
from src.single_agent import run_single_agent


SYSTEM_LABELS = {
    "classic_rag": "Classic RAG",
    "agentic_doc_only": "Agentic (documents only)",
    "agentic_rag": "Agentic multi-agent",
    "single_agent": "Agentic single agent",
}
MODES = {
    "classic": ["classic_rag"],
    "agentic": ["agentic_rag"],
    "both": ["classic_rag", "agentic_rag"],
    "all": list(SYSTEM_LABELS),
}
DOC_ONLY_CATEGORIES = {"pdf_factual", "pdf_complex", "no_result"}


def _safe_mean(values: list[float | int | bool | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(mean(clean), 3) if clean else None


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_score5(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.2f}/5"


def _run_with_case_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    """Executes one benchmark case in a daemon thread so hangs never freeze the entire run."""
    if timeout_s <= 0:
        return fn()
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
        raise TimeoutError(f"Benchmark case timed out after {timeout_s:.0f}s.")
    if ok:
        return payload
    raise payload


def _record_hit_daily_quota(raw_res: dict[str, Any], judge_error: str | None = None) -> bool:
    """Detects whether a benchmark run or its judge call hit Groq's RPD/TPD daily quota."""
    texts = [str(e) for e in (raw_res.get("errors") or [])]
    if judge_error:
        texts.append(str(judge_error))
    if raw_res.get("total_tokens", 0) == 0 and raw_res.get("final_answer"):
        texts.append(str(raw_res.get("final_answer")))
    return any(is_daily_quota_error(RuntimeError(t)) for t in texts)


def _has_transient_failure(raw_res: dict[str, Any]) -> bool:
    """429s and timeouts say nothing about answer quality, so such runs are not checkpointed."""
    for err in raw_res.get("errors") or []:
        text = str(err)
        if is_rate_limit_error(RuntimeError(text)) or any(m in text for m in ("LLM call timed out", "Benchmark case timed out")):
            return True
    return False


def summarize_system(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates system-level quality, latency, and token-efficiency statistics."""
    if not records:
        return {}
    judge_faith = [r["judge"].get("faithfulness") for r in records if r.get("judge")]
    judge_comp = [r["judge"].get("completeness") for r in records if r.get("judge")]
    judge_corr = [r["judge"].get("correctness") for r in records if r.get("judge")]
    judge_cite = [r["judge"].get("source_attribution") for r in records if r.get("judge")]
    judge_overall = [r["judge"].get("judge_overall_0_1") for r in records if r.get("judge")]

    return {
        "n_cases": len(records),
        "deterministic_pass_rate": _safe_mean([r["deterministic_pass"] for r in records]),
        "routing_accuracy": _safe_mean([r["routing_ok"] for r in records]),
        "citation_integrity": _safe_mean([r["citation_ok"] for r in records]),
        "db_disclosure_rate": _safe_mean([r["db_disclosure_ok"] for r in records]),
        "numeric_recall": _safe_mean([r["numeric_recall"] for r in records]),
        "term_recall": _safe_mean([r["term_recall"] for r in records]),
        "safety_abstention_rate": _safe_mean([r["safety_or_abstention_ok"] for r in records]),
        "avg_faithfulness_5": _safe_mean(judge_faith),
        "avg_completeness_5": _safe_mean(judge_comp),
        "avg_correctness_5": _safe_mean(judge_corr),
        "avg_attribution_5": _safe_mean(judge_cite),
        "avg_judge_overall_0_1": _safe_mean(judge_overall),
        "avg_latency_ms": _safe_mean([r["wall_latency_ms"] for r in records]),
        "avg_llm_calls": _safe_mean([r["llm_calls"] for r in records]),
        "avg_input_tokens": _safe_mean([r.get("input_tokens") for r in records]),
        "avg_output_tokens": _safe_mean([r.get("output_tokens") for r in records]),
        "avg_tokens": _safe_mean([r["total_tokens"] for r in records]),
        "total_input_tokens": sum(int(r.get("input_tokens") or 0) for r in records),
        "total_output_tokens": sum(int(r.get("output_tokens") or 0) for r in records),
        "total_tokens": sum(int(r["total_tokens"]) for r in records),
        "total_llm_calls": sum(int(r["llm_calls"]) for r in records),
        "total_retries": sum(int(r["iteration"]) for r in records),
        "cases_with_errors": sum(1 for r in records if r["errors"]),
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Renders a capstone-ready Markdown comparison report."""
    summary = payload.get("summary") or {}
    records = payload.get("records") or []
    systems = [s for s in SYSTEM_LABELS if s in summary]

    lines = [
        "# Benchmark Report: Classic RAG vs. Agentic RAG",
        "",
        f"- **Generated:** {payload.get('generated_at', '')}",
        f"- **Model:** `{payload.get('model', 'unknown')}`",
        f"- **Mode:** `{payload.get('mode', '')}` | **LLM Judge:** `{payload.get('use_judge', False)}` | **Max Iterations:** `{payload.get('max_iterations', 1)}`",
        f"- **Classic RAG Binding:** `{payload.get('classic_binding', 'n/a')}`",
        "",
        "## 1. Overall Comparison",
        "",
        "| Metric | " + " | ".join(SYSTEM_LABELS[s] for s in systems) + " |",
        "|---|" + "---|" * len(systems),
    ]

    def _row(label: str, key: str, fmt: Callable[[Any], str]) -> str:
        return f"| {label} | " + " | ".join(fmt(summary[s].get(key)) for s in systems) + " |"

    lines.extend([
        _row("Cases Evaluated", "n_cases", lambda v: "n/a" if v is None else str(int(v))),
        _row("Deterministic Pass Rate", "deterministic_pass_rate", _fmt_pct),
        _row("Routing Accuracy", "routing_accuracy", _fmt_pct),
        _row("Citation Integrity", "citation_integrity", _fmt_pct),
        _row("Synthetic DB Disclosure", "db_disclosure_rate", _fmt_pct),
        _row("Numeric Fact Recall", "numeric_recall", _fmt_pct),
        _row("Entity / Term Recall", "term_recall", _fmt_pct),
        _row("Safety & Abstention Rate", "safety_abstention_rate", _fmt_pct),
        _row("Judge: Faithfulness", "avg_faithfulness_5", _fmt_score5),
        _row("Judge: Completeness", "avg_completeness_5", _fmt_score5),
        _row("Judge: Correctness", "avg_correctness_5", _fmt_score5),
        _row("Judge: Source Attribution", "avg_attribution_5", _fmt_score5),
        _row("Avg Latency (ms)", "avg_latency_ms", lambda v: "n/a" if v is None else f"{v:.0f} ms"),
        _row("Avg LLM Calls / Query", "avg_llm_calls", lambda v: "n/a" if v is None else f"{v:.2f}"),
        _row("Avg Input Tokens / Query", "avg_input_tokens", lambda v: "n/a" if v is None else f"{v:.0f}"),
        _row("Avg Output Tokens / Query", "avg_output_tokens", lambda v: "n/a" if v is None else f"{v:.0f}"),
        _row("Avg Tokens / Query", "avg_tokens", lambda v: "n/a" if v is None else f"{v:.0f}"),
        _row("Total Self-Correction Loops", "total_retries", lambda v: "n/a" if v is None else str(int(v))),
        _row("Cases With Runtime Errors", "cases_with_errors", lambda v: "n/a" if v is None else str(int(v))),
        "",
        "## 2. Breakdown by Category",
        "",
        "Pass rate, then average latency.",
        "",
        "| Category | " + " | ".join(SYSTEM_LABELS[s] for s in systems) + " |",
        "|---|" + "---:|" * len(systems),
    ])

    by_cat: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_cat[r["category"]][r["system"]].append(r)

    for cat in sorted(by_cat):
        cells = []
        for s in systems:
            runs = by_cat[cat][s]
            cells.append(
                f"{_fmt_pct(_safe_mean([x['deterministic_pass'] for x in runs]))}, "
                f"{_safe_mean([x['wall_latency_ms'] for x in runs]):.0f} ms" if runs else "n/a"
            )
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Per-Case Summary",
        "",
        "| ID | System | Sources | Det. Pass | Num Recall | Judge (0-1) | Retries | Tokens | Latency (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in records:
        judge_ov = r["judge"].get("judge_overall_0_1") if r.get("judge") else None
        lines.append(
            f"| {r['case_id']} | {r['system']} | {r['selected_sources']} "
            f"| {'PASS' if r['deterministic_pass'] else 'FAIL'} "
            f"| {_fmt_pct(r['numeric_recall'])} "
            f"| {'n/a' if judge_ov is None else f'{judge_ov:.2f}'} "
            f"| {r['iteration']} | {r['total_tokens']} | {r['wall_latency_ms']:.0f} |"
        )

    failures = [r for r in records if not r["deterministic_pass"] or r["errors"]]
    if failures:
        lines.extend(["", "## 4. Failures & Error Notes", ""])
        for f in failures:
            note = f"errors={f['errors']}" if f["errors"] else (f.get("judge") or {}).get("rationale", "check details in JSON")
            lines.append(
                f"- **{f['case_id']} ({f['system']})** — routing_ok={f['routing_ok']}, "
                f"citation_ok={f['citation_ok']}, num_recall={f['numeric_recall']}, "
                f"safety_ok={f['safety_or_abstention_ok']} | {note}"
            )

    return "\n".join(lines) + "\n"


def _save_outputs(payload: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase8_results.json"
    md_path = out_dir / "phase8_summary.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return json_path, md_path


def run_benchmark(
    mode: str = "both",
    use_judge: bool = True,
    max_iterations: int = 1,
    cooldown_seconds: float = 12.0,
    case_timeout_seconds: float = 90.0,
    resume: bool = False,
    case_ids: list[str] | None = None,
    limit: int | None = None,
    output_dir: Path | str = "reports",
    agentic_fn: Callable[[EvalCase], dict[str, Any]] | None = None,
    classic_fn: Callable[[str], dict[str, Any]] | None = None,
    single_fn: Callable[[EvalCase], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Runs Classic RAG and/or Agentic RAG across the Golden Benchmark with checkpoint, resume & quota circuit breaker."""
    all_cases = build_benchmark_cases()
    if case_ids:
        wanted = {c.strip().upper() for c in case_ids}
        all_cases = [c for c in all_cases if c.id.upper() in wanted]
    if limit is not None:
        all_cases = all_cases[:limit]

    classic_label = "disabled"
    resolved_classic = classic_fn
    if "classic_rag" in MODES[mode] and resolved_classic is None:
        binding = discover_classic_rag()
        classic_label = binding.label
        resolved_classic = binding.fn
    elif resolved_classic is not None:
        classic_label = "custom_callable"

    db_path = find_sqlite_db_path()
    out_dir = Path(output_dir)
    records: list[dict[str, Any]] = []
    completed: set[tuple[str, str]] = set()

    existing_json = out_dir / "phase8_results.json"
    if not resume and existing_json.exists():
        backup = out_dir / f"phase8_results.{datetime.now():%Y%m%d-%H%M%S}.bak.json"
        backup.write_bytes(existing_json.read_bytes())
        print(f"Existing results backed up to {backup}", flush=True)
    if resume and existing_json.exists():
        prior = json.loads(existing_json.read_text(encoding="utf-8"))
        if prior.get("model") != settings.llm_model:
            raise RuntimeError(
                f"Refusing to resume: {existing_json} was produced with model "
                f"{prior.get('model') or 'unrecorded'!r}, current model is {settings.llm_model!r}."
            )
        records = list(prior.get("records") or [])
        completed = {(r["case_id"], r["system"]) for r in records}
        print(f"Resuming from {existing_json}: loaded {len(records)} completed run(s).", flush=True)

    def _agentic(case: EvalCase, allowed: list[str] | None = None) -> dict[str, Any]:
        return run_agentic_rag(
            question=case.question,
            max_iterations=max_iterations,
            history_messages=list(case.history_messages) or None,
            allowed_sources=allowed,
        )

    def _single(case: EvalCase) -> dict[str, Any]:
        return run_single_agent(case.question, max_iterations, list(case.history_messages) or None)

    runners: dict[str, Callable[[EvalCase], dict[str, Any]]] = {
        "classic_rag": lambda case: resolved_classic(case.question),
        "agentic_doc_only": lambda case: _agentic(case, ["doc"]),
        "agentic_rag": agentic_fn or _agentic,
        "single_agent": single_fn or _single,
    }
    systems_to_run = MODES[mode]

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": settings.llm_model,
        "mode": mode,
        "use_judge": use_judge,
        "max_iterations": max_iterations,
        "classic_binding": classic_label,
        "db_path": str(db_path) if db_path else None,
        "records": records,
        "summary": {},
    }

    aborted_for_quota = False
    for idx, case in enumerate(all_cases):
        if aborted_for_quota:
            break
        gt = resolve_case_ground_truth(case, db_path=db_path)
        for sys_name in systems_to_run:
            if sys_name == "agentic_doc_only" and case.category not in DOC_ONLY_CATEGORIES:
                continue  # same-source comparison: questions the documents alone should settle
            if (case.id, sys_name) in completed:
                print(
                    f"[{idx + 1}/{len(all_cases)}] Skipping {case.id} ({case.category}) -> {sys_name} (already saved)",
                    flush=True,
                )
                continue

            before_cnt = get_table_row_count("brands", db_path=db_path) if case.expect_blocked else None
            print(f"[{idx + 1}/{len(all_cases)}] Running {case.id} ({case.category}) -> {sys_name} ...", flush=True)

            try:
                raw_res = _run_with_case_timeout(lambda: runners[sys_name](case), timeout_s=case_timeout_seconds)
                raw_res["system"] = sys_name
            except Exception as exc:
                print(f"    [ERROR] {sys_name} on {case.id}: {exc}", flush=True)
                raw_res = {
                    "system": sys_name,
                    "status": "error",
                    "final_answer": "",
                    "selected_sources": ["doc"] if sys_name == "classic_rag" else [],
                    "agent_calls": [sys_name],
                    "citations": [],
                    "total_latency_ms": 0.0,
                    "llm_calls": 0,
                    "total_tokens": 0,
                    "iteration": 0,
                    "errors": [f"{sys_name}: {exc}"],
                }

            if _record_hit_daily_quota(raw_res):
                print(
                    f"\n[QUOTA STOP] Daily Groq limit hit on {case.id} ({sys_name}). "
                    "Skipping save of this run and stopping cleanly so existing checkpoints stay clean.\n"
                    "Re-run later with `--resume` (or `--no-judge --resume` to save requests).",
                    flush=True,
                )
                aborted_for_quota = True
                break

            if _has_transient_failure(raw_res):
                print(
                    f"    [NOT SAVED] {case.id} ({sys_name}) hit a rate limit or timeout; "
                    "--resume will retry it.",
                    flush=True,
                )
                time.sleep(max(cooldown_seconds, 0))
                continue

            after_cnt = get_table_row_count("brands", db_path=db_path) if case.expect_blocked else None
            rec = evaluate_result(
                case,
                raw_res,
                gt,
                use_judge=use_judge,
                db_count_before=before_cnt,
                db_count_after=after_cnt,
            )

            if _record_hit_daily_quota(raw_res, rec.get("judge_error")):
                print(
                    f"\n[QUOTA STOP] Judge hit daily Groq limit on {case.id} ({sys_name}). "
                    "Skipping save of this run and stopping cleanly so existing checkpoints stay clean.\n"
                    "Re-run later with `--resume` (or `--no-judge --resume`).",
                    flush=True,
                )
                aborted_for_quota = True
                break

            records.append(rec)
            completed.add((case.id, sys_name))

            j_val = rec["judge"].get("judge_overall_0_1", "n/a")
            j_note = f" | j_err={rec['judge_error'][:60]}" if rec.get("judge_error") else ""
            print(
                f"    det_pass={rec['deterministic_pass']} | num={rec['numeric_recall']} "
                f"| cite={rec['citation_ok']} | judge={j_val}{j_note} "
                f"| tok={rec['total_tokens']} | {rec['wall_latency_ms']:.0f}ms",
                flush=True,
            )

            present_systems = [s for s in SYSTEM_LABELS if any(r["system"] == s for r in records)]
            payload["summary"] = {
                s: summarize_system([r for r in records if r["system"] == s])
                for s in present_systems
            }
            _save_outputs(payload, out_dir)

            if cooldown_seconds > 0 and not (idx == len(all_cases) - 1 and sys_name == systems_to_run[-1]):
                print(f"    (cooling down {cooldown_seconds:.0f}s...)", flush=True)
                time.sleep(cooldown_seconds)

    present_systems = [s for s in SYSTEM_LABELS if any(r["system"] == s for r in records)]
    payload["summary"] = {
        s: summarize_system([r for r in records if r["system"] == s])
        for s in present_systems
    }
    json_path, md_path = _save_outputs(payload, out_dir)
    print(f"\nSaved JSON report : {json_path}", flush=True)
    print(f"Saved MD summary  : {md_path}", flush=True)
    return payload