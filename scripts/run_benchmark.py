"""CLI entrypoint for Phase 8 Classic RAG vs. Agentic RAG evaluation benchmark."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Atelier Eco Phase 8 benchmark.")
    parser.add_argument("--mode", choices=["both", "agentic", "classic", "all"], default="both",
                        help="all = classic, agentic on documents only, multi-agent and single agent")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-a-Judge to save Groq RPM/tokens.")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--cooldown", type=float, default=12.0, help="Seconds to pause between runs (Groq 10 RPM).")
    parser.add_argument("--case-timeout", type=float, default=90.0, help="Hard timeout in seconds per case run.")
    parser.add_argument("--resume", action="store_true", help="Skip (case_id, system) pairs already saved in JSON.")
    parser.add_argument("--ids", nargs="*", help="Optional subset of case IDs (e.g., PDF-1 SQL-1 HYB-1).")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N benchmark cases.")
    parser.add_argument("--out", default="reports", help="Output folder for JSON and Markdown reports.")
    args = parser.parse_args()

    run_benchmark(
        mode=args.mode,
        use_judge=not args.no_judge,
        max_iterations=args.max_iterations,
        cooldown_seconds=args.cooldown,
        case_timeout_seconds=args.case_timeout,
        resume=args.resume,
        case_ids=args.ids,
        limit=args.limit,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()