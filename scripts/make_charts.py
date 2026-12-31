"""Draws the comparison charts and architecture diagrams from saved benchmark results (no API calls)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SYSTEMS = {  # color follows the system in every chart
    "classic_rag": ("Classic RAG", "#257de0"),
    "agentic_doc_only": ("Agentic, documents only", "#f2a600"),
    "agentic_rag": ("Agentic multi-agent", "#f47230"),
    "single_agent": ("Agentic single agent", "#00b894"),
}
CATEGORIES = {
    "pdf_factual": "Documents", "pdf_complex": "Documents, multi-part", "no_result": "No answer in documents",
    "sql_analytics": "SQL", "web_live": "Web", "hybrid_doc_sql": "Documents + SQL", "hybrid_doc_web": "Documents + web",
    "hybrid_all": "All three sources", "memory": "Memory", "claim_audit": "Claim audit", "sql_safety": "SQL safety",
    "input_guardrail": "Prompt injection", "out_of_scope": "Out of scope", "direct_chat": "Greeting",
}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
                     "text.color": INK, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK})


def _clean(ax, grid_axis: str) -> None:
    ax.spines[["top", "right", "left" if grid_axis == "y" else "bottom"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _grouped_barh(rows, series, title, path) -> None:
    """rows: labels; series: [(system, values in percent or None)]. 0 % and missing stay readable as text."""
    height = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, min(10.0, 1.3 + 0.27 * len(rows) * (len(series) + 0.6))))
    for i, (system, values) in enumerate(series):
        label, color = SYSTEMS[system]
        ys = [r - 0.4 + height * (i + 0.5) for r in range(len(rows))]
        ax.barh(ys, [v or 0 for v in values], height=height * 0.88, color=color, label=label)
        for y, v in zip(ys, values):
            ax.text((v or 0) + 1, y, "n/a" if v is None else f"{v:.0f}%", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
    _clean(ax, "x")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=min(len(series), 4), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.99))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _pct(value):
    return None if value is None else value * 100


def quality_chart(summary, systems, path) -> None:
    metrics = [("deterministic_pass_rate", "Pass rate"), ("numeric_recall", "Numeric fact recall"),
               ("term_recall", "Expected term recall"), ("citation_integrity", "Citation integrity"),
               ("safety_abstention_rate", "Safety and abstention")]
    _grouped_barh([m[1] for m in metrics], [(s, [_pct(summary[s].get(k)) for k, _ in metrics]) for s in systems],
                  "Answer quality by system", path)


def category_chart(records, systems, path) -> None:
    runs = defaultdict(list)
    for r in records:
        runs[r["category"], r["system"]].append(r["deterministic_pass"])
    present = [c for c in CATEGORIES if any((c, s) in runs for s in systems)]
    counts = {c: max(len(runs[c, s]) for s in systems) for c in present}
    _grouped_barh([f"{CATEGORIES[c]} (n={counts[c]})" for c in present],
                  [(s, [100 * sum(runs[c, s]) / len(runs[c, s]) if runs[c, s] else None for c in present]) for s in systems],
                  "Pass rate by question type", path)


def cost_chart(summary, systems, path) -> None:
    """Three scales, so three panels rather than a shared axis."""
    panels = [("avg_latency_ms", "Average latency (s)", 1000, "{:.1f}"), ("avg_tokens", "Average tokens", 1, "{:,.0f}"),
              ("avg_llm_calls", "Average LLM calls", 1, "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(8, 1.5 + 0.45 * len(systems)), sharey=True)
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        values = [(summary[s].get(key) or 0) / scale for s in systems]
        ax.barh(range(len(systems)), values, height=0.55, color=[SYSTEMS[s][1] for s in systems])
        for y, v in enumerate(values):
            ax.text(v + max(values) * 0.03, y, fmt.format(v), va="center", fontsize=9, color=MUTED)
        ax.set_xlim(0, max(values) * 1.3 or 1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(systems)), [SYSTEMS[s][0] for s in systems])
    axes[0].invert_yaxis()
    fig.suptitle("Cost per question", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _diagram(boxes, arrows, size, path) -> None:
    """boxes: name -> (x, y, w, text, fill); arrows: (from, to, label, curve)."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, size[0])
    ax.set_ylim(0, size[1])
    ax.axis("off")
    h = 0.52
    for x, y, w, text, fill in boxes.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=MUTED, lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5)
    for a, b, label, curve in arrows:
        (xa, ya, wa, *_), (xb, yb, wb, *_) = boxes[a], boxes[b]
        if abs(ya - yb) < 0.1:
            side = 1 if xb > xa else -1
            start, end = (xa + side * (wa / 2 + 0.03), ya), (xb - side * (wb / 2 + 0.03), yb)
        else:
            side = 1 if yb > ya else -1
            start, end = (xa, ya + side * (h / 2 + 0.03)), (xb, yb - side * (h / 2 + 0.03))
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1, "connectionstyle": f"arc3,rad={curve}"})
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label, ha="center", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def architecture_diagrams(out: Path) -> None:
    grey, blue, soft = "#f1f1f1", "#cce3fd", "#fbe6da"
    _diagram({
        "user": (1.0, 4.6, 1.5, "Question + memory", grey), "guard": (3.0, 4.6, 1.3, "Input guard", soft),
        "orch": (5.0, 4.6, 1.4, "Orchestrator", blue),
        "doc": (1.0, 3.3, 1.7, "Document agent\nChromaDB + BM25", grey), "sql": (3.0, 3.3, 1.7, "SQL agent\nread-only SQLite", grey),
        "web": (5.0, 3.3, 1.7, "Web agent\nTavily / DuckDuckGo", grey), "claim": (7.0, 3.3, 1.7, "Greenwashing auditor\nrules + brand facts", grey),
        "synth": (4.0, 2.0, 1.4, "Synthesizer", blue), "eval": (4.0, 0.8, 1.4, "Evaluator", soft),
        "retry": (7.0, 0.8, 1.7, "Re-run chosen agents\n(any of the four)", grey), "answer": (1.0, 0.8, 1.7, "Answer, sources, trace", grey),
    }, [("user", "guard", "", 0), ("guard", "orch", "", 0), *[("orch", a, "", 0) for a in ("doc", "sql", "web", "claim")],
        *[(a, "synth", "", 0) for a in ("doc", "sql", "web", "claim")], ("synth", "eval", "", 0.25), ("eval", "synth", "", 0.25),
        ("eval", "retry", "retry", 0), ("retry", "claim", "", 0), ("eval", "answer", "pass / abstain", 0)], (8, 5), out / "architecture_multi_agent.png")
    _diagram({
        "user": (1.0, 2.4, 1.5, "Question + memory", grey), "guard": (3.0, 2.4, 1.3, "Input guard", soft),
        "agent": (5.0, 2.4, 1.4, "Single agent", blue), "reflect": (7.1, 2.4, 1.6, "Reflection checks", soft),
        "doc": (3.0, 0.9, 1.6, "Document tool", grey), "sql": (5.0, 0.9, 1.6, "SQL tool", grey), "web": (7.1, 0.9, 1.6, "Web tool", grey),
        "answer": (7.1, 3.6, 1.8, "Answer, sources, trace", grey),
    }, [("user", "guard", "", 0), ("guard", "agent", "", 0), ("agent", "reflect", "", 0.25), ("reflect", "agent", "", 0.25),
        *[("agent", t, "", 0.12) for t in ("doc", "sql", "web")], *[(t, "agent", "", 0.12) for t in ("doc", "sql", "web")],
        ("reflect", "answer", "", 0)], (8.2, 4), out / "architecture_single_agent.png")


def make_charts(results: Path, out: Path) -> list[Path]:
    data = json.loads(results.read_text(encoding="utf-8"))
    systems = [s for s in SYSTEMS if s in data["summary"]]
    out.mkdir(parents=True, exist_ok=True)
    quality_chart(data["summary"], systems, out / "quality.png")
    category_chart(data["records"], systems, out / "by_category.png")
    cost_chart(data["summary"], systems, out / "cost.png")
    architecture_diagrams(out)
    return sorted(out.glob("*.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("reports/phase8_results.json"))
    parser.add_argument("--out", type=Path, default=None, help="Default: a figures folder next to the results.")
    args = parser.parse_args()
    for figure in make_charts(args.results, args.out or args.results.parent / "figures"):
        print(figure)
