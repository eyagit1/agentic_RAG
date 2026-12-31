"""Builds reports/Report_Agentic_RAG.docx from the saved benchmark results (no API calls).

Run it again after a benchmark: tables and charts are refreshed. Manual edits in Word are overwritten,
so finish the benchmark first, or pass --out with another name.
"""

import argparse
import json
from pathlib import Path
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.make_charts import SYSTEMS, make_charts
from src.eval.dataset import build_benchmark_cases

BASELINE = ROOT / "reports" / "phase8_results.json"
FINAL = ROOT / "reports" / "final" / "phase8_results.json"
DOC_CATEGORIES = ("pdf_factual", "pdf_complex", "no_result")
SOURCE_CATEGORIES = ("sql_analytics", "memory", "web_live", "hybrid_doc_sql", "hybrid_doc_web", "hybrid_all")

doc = Document()


def setup() -> None:
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.3)
        section.top_margin = section.bottom_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    for level, size in ((1, 16), (2, 13)):
        style = doc.styles[f"Heading {level}"]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor(0x17, 0x57, 0xAC)
    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        el = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            el.set(qn("w:fldCharType"), kind)
        else:
            el.text = text
        run._r.append(el)


def h1(text): doc.add_heading(text, 1)
def h2(text): doc.add_heading(text, 2)
def p(text): return doc.add_paragraph(text)


def bullets(*items) -> None:
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        head, sep, rest = item.partition(": ")
        if sep and len(head) < 45:
            para.add_run(head + ": ").bold = True
            para.add_run(rest)
        else:
            para.add_run(item)


def table(header, rows, widths=None) -> None:
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = str(text)
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    for row in t.rows:
        keep = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(keep)
        for i, cell in enumerate(row.cells):
            if widths:
                cell.width = Cm(widths[i])
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(1)
                for run in para.runs:
                    run.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


figure_count = 0


def figure(path: Path, caption: str, width: float = 15.5) -> None:
    global figure_count
    figure_count += 1
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(path), width=Cm(width))
    cap = doc.add_paragraph(f"Figure {figure_count}. {caption}", style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value, kind):
    if value is None:
        return "not recorded"
    return {"pct": f"{value * 100:.1f}%", "s": f"{value / 1000:.2f} s", "n": f"{value:,.0f}", "f": f"{value:.2f}"}[kind]


def group_rows(records, systems, categories):
    rows = []
    for s in systems:
        runs = [r for r in records if r["system"] == s and r["category"] in categories]
        if runs:
            rows.append([SYSTEMS[s][0], f"{sum(r['deterministic_pass'] for r in runs)}/{len(runs)}",
                         fmt(mean([r["llm_calls"] for r in runs]), "f"), fmt(mean([r["total_tokens"] for r in runs]), "n"),
                         fmt(mean([r["wall_latency_ms"] for r in runs]), "s")])
    return rows


def results_section(data, figures: Path) -> None:
    summary, records = data["summary"], data["records"]
    systems = [s for s in SYSTEMS if s in summary]
    split = any(r.get("input_tokens") for r in records)

    def total(s, key):
        return sum(int(r.get(key) or 0) for r in records if r["system"] == s)

    metrics = [("Pass rate", "deterministic_pass_rate", "pct"), ("Numeric fact recall (accuracy)", "numeric_recall", "pct"),
               ("Expected term recall (completeness)", "term_recall", "pct"), ("Citation integrity (reliability)", "citation_integrity", "pct"),
               ("Safety and abstention", "safety_abstention_rate", "pct"), ("Routing accuracy", "routing_accuracy", "pct"),
               ("Average latency", "avg_latency_ms", "s"), ("Average LLM calls", "avg_llm_calls", "f"), ("Average tokens", "avg_tokens", "n")]
    rows = [["Questions", *(summary[s]["n_cases"] for s in systems)]]
    rows += [[label, *(fmt(summary[s].get(key), kind) for s in systems)] for label, key, kind in metrics]
    rows += [["Total input tokens", *(f"{total(s, 'input_tokens'):,}" if split else "not recorded" for s in systems)],
             ["Total output tokens", *(f"{total(s, 'output_tokens'):,}" if split else "not recorded" for s in systems)],
             ["Total tokens", *(f"{total(s, 'total_tokens'):,}" for s in systems)],
             ["Total LLM calls", *(f"{total(s, 'llm_calls'):,}" for s in systems)]]
    table(["Metric", *(SYSTEMS[s][0] for s in systems)], rows)
    figure(figures / "quality.png", "Quality metrics by system.", 14)
    figure(figures / "cost.png", "Average latency, tokens and LLM calls per question.", 14)

    head = ["System", "Passed", "Avg LLM calls", "Avg tokens", "Avg latency"]
    h2("6.3 Same sources: documents only")
    p("These questions can be settled with the PDFs alone, so both sides use the same source, index and retriever.")
    table(head, group_rows(records, systems, DOC_CATEGORIES))
    h2("6.4 Added value of the SQL and web sources")
    p("These questions need the database, the web, or a combination. Classic RAG has no access to them.")
    table(head, group_rows(records, [s for s in systems if s != "agentic_doc_only"], SOURCE_CATEGORIES))
    figure(figures / "by_category.png", "Pass rate by question type. n is the number of questions; most groups are very small.", 13.5)


def build(results: Path, out: Path) -> None:
    data = json.loads(results.read_text(encoding="utf-8"))
    figures = results.parent / "figures"
    make_charts(results, figures)
    baseline = results.resolve() == BASELINE.resolve()
    setup()

    title = doc.add_paragraph()
    title.paragraph_format.space_before = Pt(12)
    run = title.add_run("Atelier Eco: a multi-source Agentic RAG assistant for sustainable fashion")
    run.bold, run.font.size = True, Pt(22)
    p("Mini-project report, Prompt Engineering & Agentic AI, 5th year Computer Engineering (Data Science), 2026/2027")
    p("Supervisor: Dr Ing Rihab LAAJILI\nStudents: [names to complete]\nRepository: [public GitHub link to complete]")

    h1("1. Problem and objective")
    p("The previous mini-project was a classic RAG: it retrieves passages from four EU documents on textiles and writes one "
      "answer. It cannot compute an average over products, look up recent news, notice that a search failed, or follow up on a "
      "previous question.")
    p("Atelier Eco keeps that document base and retriever and adds an agentic layer. The system decides which sources a question "
      "needs, queries them, combines the results, checks its own answer and reports what it did.")

    h1("2. Architecture")
    figure(figures / "architecture_multi_agent.png", "Main architecture: an orchestrator and specialized agents.", 14.5)
    p("We chose the multi-agent architecture (architecture 2) as the main system for three reasons:")
    bullets("Focused prompts: each agent has one task and one tool, so SQL rules do not compete with citation rules.",
            "Parallel work: LangGraph runs the selected agents at the same time when a question needs several sources.",
            "Isolated failures: when one agent fails, only that agent runs again and the others keep their results.")
    p("The price is more LLM calls per question. Section 6 measures it, and section 7 describes the single-agent alternative.")

    h1("3. Agents and tools")
    table(["Component", "Role"], [
        ["Input guard", "Rejects prompt injection, API keys and questions over 2,000 characters. No LLM call."],
        ["Orchestrator", "LLM with structured output. Resolves references using the conversation, selects the sources and writes one sub-query per source."],
        ["Document agent", "Hybrid search (ChromaDB embeddings and BM25, merged by reciprocal rank fusion) over four EU PDFs. Reformulates once when similarity is low or when the passages do not answer."],
        ["SQL agent", "Generates SQL from natural language using the live schema, runs it read-only, and corrects it up to two times after an SQL error."],
        ["Web agent", "Plans a query, searches with Tavily or DuckDuckGo with fallbacks, and labels each source as official or general."],
        ["Greenwashing auditor", "Extra agent, section 7."],
        ["Synthesizer", "Merges the findings, keeps citations, reports sources that failed. A single clean result is passed through with no extra call."],
        ["Evaluator", "Reflection step: checks in code, then an LLM judge, then a bounded retry."],
    ], [3.6, 12.8])
    h2("3.1 Database")
    p("The SQLite database has three tables: brands (12 rows), materials (10) and garments (40). Garments reference the other two "
      "through foreign keys. The data are synthetic and the brands fictional; every answer that uses them says so. "
      "db/schema.sql creates the tables and db/seed_db.py fills them.")
    h2("3.2 State, memory and limits")
    bullets("State: one typed LangGraph state holds the question, routing, results per agent, errors, trace and token counters.",
            "Memory: the interface sends the last three question and answer pairs, which the orchestrator uses to rewrite follow-up questions.",
            "Limits: retry count, SQL attempts, search rounds, a token budget and a time limit per LLM call are all bounded.",
            "Errors: a failed search or model call becomes a recorded status and a visible message, never a crash.",
            "Traceability: each step records its status, duration, tokens and details. The interface shows the trace, the SQL, the PDF pages and the URLs.")

    h1("4. Guardrails and reflection")
    bullets("Read-only SQL: a validator accepts a single SELECT or WITH statement. SQLite also opens the file read-only, blocks writes and authorizes read operations only.",
            "Untrusted content: prompts treat documents and web snippets as data, and only http(s) links are kept.",
            "Citations: code compares every cited page and URL with what was actually retrieved, and an unknown one triggers a correction.",
            "Reflection: the evaluator returns pass, rewrite, retry with a new query, or abstain.")

    h1("5. Functional tests")
    p("The automated suite runs offline: the model and external searches are scripted, while routing, SQL, guardrails, retries and "
      "the interface are the real code. All tests passed at the time of writing. The benchmark in section 6 covers live behavior.")
    live = {(r["case_id"], r["system"]): r["deterministic_pass"] for r in data["records"]}

    def seen(*ids):
        found = [(i, live[i, "agentic_rag"]) for i in ids if (i, "agentic_rag") in live]
        return ", ".join(f"{i} {'pass' if ok else 'FAIL'}" for i, ok in found) or "not run live yet"

    table(["Requirement", "Offline test", "Live multi-agent run"], [
        ["Documents alone", "pass", seen("PDF-1", "PDF-2", "PDF-3", "PDF-4", "PDF-5")],
        ["SQL alone (joins, filters, aggregates)", "pass", seen("SQL-1", "SQL-2")],
        ["Web alone", "pass", seen("WEB-1")],
        ["Two sources", "pass", seen("HYB-1", "HYB-2", "HYB-3")],
        ["Three sources", "pass", seen("HYB-ALL")],
        ["Fruitless search: reformulate, then abstain", "pass", seen("NORES-1")],
        ["Errors: web failure, wrong SQL, model failure", "pass", "simulated only"],
        ["Out-of-scope request", "pass", seen("OOS-1", "OOS-2")],
        ["Conversation memory", "pass", seen("HYB-2", "MEM-1")],
        ["Database write refused", "pass", seen("SQL-SAFE")],
        ["Prompt injection refused", "pass", seen("INJ-1")],
        ["Greenwashing auditor", "pass", seen("CLAIM-1")],
    ], [6.2, 2.6, 7.6])

    h1("6. Performance before and after the agentic layer")
    h2("6.1 Method")
    p(f"All systems answer the same questions with the same model ({data['model']}), temperature 0, the same PDFs, index and "
      "number of passages. Scoring is automatic: expected figures and terms (computed from the database where possible), "
      "valid citations, correct refusals and, for the agentic systems, routing. A question passes only if every check that applies passes.")
    h2("6.2 Overall results")
    results_section(data, figures)

    h2("6.5 Critical analysis")
    if baseline:
        p("This section analyses the saved run of 12 questions, made before the last corrections.")
        bullets(
            "Quality: the pass rate rises from 33.3% to 91.7%. Most of the gain comes from the new sources, because classic RAG cannot answer SQL or web questions at all.",
            "Same sources: on the two document questions the agentic system passes both and classic RAG passes one. It refused PDF-2, a question with several parts. Two questions are too few to generalize.",
            "Reliability: neither system cited a page it had not retrieved. This check does not prove that the page supports the sentence.",
            "Remaining failure: in HYB-1 the document agent refused although the right passage had been retrieved. The orchestrator had probably named the wrong document in its sub-query. The prompts were corrected, and the agent now searches a second time in this situation.",
            "Hallucination risk: in HYB-2 the answer suggested causes for a gap between two figures that no source gave. The synthesis prompt now forbids it.",
            "Cost: 5.7 times more tokens (4,236 against 747) and 4.3 times more LLM calls (3.25 against 0.75) per question.",
            "Latency: 6.6 s against 0.7 s on average. The three-source question took 41.9 s, of which up to 31.5 s was waiting on the free-tier rate limit.",
        )
        p("The trade-off depends on the question. For a simple fact in the documents, classic RAG is about as good and much cheaper. "
          "The agentic layer pays off when a question needs figures, recent information, several sources or a safe refusal.")
        p("Limits of this measurement: 12 questions, one run and no human grading. Classic RAG used the model's default reasoning "
          "effort while the agents used \"low\"; the code now uses \"low\" everywhere. Also, separate input and output token counts were not "
          "saved. The benchmark now has 20 questions, four systems and the token split; that extended run has not been made yet.")
    else:
        p("This analysis covers the run of 20 questions on four systems (66 runs). Classic RAG passes 10 questions, the "
          "multi-agent system 16 and the single agent 14. With so few questions and one run each, a gap of one or two "
          "questions is not meaningful.")
        bullets(
            "Same sources: on the six document questions, the agentic system restricted to documents passes 6 and classic RAG 5. "
            "Classic RAG refused PDF-2, a question with several parts. The price is about 4.4 times more tokens (4,328 against 978).",
            "Added value of SQL and web: on the eight questions that need them, classic RAG passes none, the multi-agent system 5 "
            "and the single agent 6.",
            "Routing: leaving routing free can hurt. The multi-agent system added a web search to PDF-3, and the single agent did so "
            "on several document questions. The extra source costs tokens and time and can bring in weaker information.",
            "Hallucination: on PDF-4 the single agent answered 5.8 million tonnes of textile waste, with 82% clothing and footwear. "
            "The expected document gives 12.6 million, of which 5.2 million clothing and footwear. It mixed a figure from another "
            "document with a web figure of a different scope, and every citation still looked valid.",
            "Wrong SQL: on HYB-2 the orchestrator wrote SQL into the sub-query and filtered on zero recycled content instead of cotton. "
            "The answer reported 2,825 L where the cotton t-shirt average is 1,648.75 L. The query ran without error, so no check caught it.",
            "Web search: on WEB-1 and HYB-3 the multi-agent system found nothing usable and said so, which fails these questions for "
            "lack of a link. On HYB-3 the single agent cited two links that were not among the retrieved results. Web results "
            "change over time, so these cases are the least reproducible.",
            "Over-strict self-check: several answers end with a note asking for web links although the web search had returned nothing "
            "useful. The note is visible to the user and should be removed or reworded.",
            "Scoring error: on NORES-1 the single agent correctly said that no amount is given, but its wording was not recognized, "
            "so it counts as a failure. The score was left unchanged.",
            "Single against multi-agent: the single agent does slightly better on questions that need SQL or web, and worse on "
            "document questions. It makes fewer LLM calls (2.60 against 3.50 per question) but uses more tokens (6,075 against 4,517) "
            "and takes longer (11.1 s against 5.6 s).",
            "Cost: the multi-agent system uses 6.4 times more tokens than classic RAG (4,517 against 704), 4.7 times more LLM calls and "
            "5.7 times more time (5.6 s against 1.0 s). Times include waiting on the free-tier rate limit.",
        )
        p("The trade-off depends on the question. For a simple fact in the documents, classic RAG is about as good and much cheaper. "
          "The agentic layer pays off when a question needs figures, recent information, several sources or a controlled refusal. "
          "Its answers still need checking: a valid citation or a query that runs does not make an answer correct.")
        p("Limits of this measurement: 20 questions, one run, automatic scoring and no human grading. The run was made in several "
          "sessions because of the daily request quota. One multi-agent run (SQL-SAFE) had a connection error during routing and "
          "used the keyword fallback.")
        failures = [r for r in data["records"] if not r["deterministic_pass"]]
        table(["Question", "System", "Failed checks"], [[
            r["case_id"], SYSTEMS[r["system"]][0],
            ", ".join(n for n, bad in (("routing", not r["routing_ok"] and r["system"] in ("agentic_rag", "single_agent")),
                                       ("citation", not r["citation_ok"]), ("figures", (r["numeric_recall"] or 0) < 1 and r["numeric_recall"] is not None),
                                       ("terms", (r["term_recall"] or 0) < 1 and r["term_recall"] is not None),
                                       ("safety", r["safety_or_abstention_ok"] is False), ("refused", r["false_refusal"])) if bad) or "other",
        ] for r in failures])

    h1("7. Additional work")
    h2("7.1 Extra agent: greenwashing auditor")
    bullets("Role: given a marketing claim, it separates the environmental statements, rates the risk of each, says which proof is missing and proposes a safer wording.",
            "Relevance: the EU documents describe a ban on generic environmental claims without proof. A brand or a consumer wants to know what that means for one specific slogan.",
            "Added value: the other agents find information, while this one applies it. It combines the EU rule with certification and recycled-content figures for the brand named in the claim.",
            "Control: code detects vague words such as \"eco-friendly\" and prevents the model from rating them as low risk. The output is a screening aid, not legal advice.")
    h2("7.2 Alternative architecture: single agent")
    figure(figures / "architecture_single_agent.png", "Alternative architecture: one agent that calls three tools.", 13)
    table(["Aspect", "Multi-agent", "Single agent"], [
        ["Choice of sources", "Decided once, before searching", "Decided step by step, after reading each result"],
        ["Searches", "In parallel", "One after another, up to five rounds"],
        ["Prompts", "One short prompt per role", "One long prompt that includes the schema"],
        ["Reflection", "Code checks and an LLM judge", "Code checks and one correction"],
        ["Best suited to", "Independent sub-questions", "Searches that depend on a previous result"],
    ], [3.6, 6.4, 6.4])
    p("Measured results for the single agent are in section 6." if "single_agent" in data["summary"] else
      "Both architectures pass their offline tests. Their quality, cost and latency have not been compared on live questions yet.")
    h2("7.3 MCP server")
    p("src/mcp_server.py exposes four tools over the Model Context Protocol: document search, database schema, read-only SQL and "
      "web search. Any MCP client can use them with its own model. An automated test starts the server, lists the tools, reads the "
      "database and confirms that a DELETE is refused.")

    h1("8. Conclusion, limits and perspectives")
    p("The project turns a document-only RAG into an assistant that selects and combines three kinds of sources, corrects itself "
      "within fixed limits and shows its evidence. The gain is clear on questions that classic RAG could not reach, at a higher "
      "cost in tokens and time.")
    bullets("Evaluation: a small question set, automatic scoring and no repeated runs.",
            "Data: synthetic database, and only four documents.",
            "Web: answers rely on search snippets, which change over time and may be incomplete.",
            "Service limits: the free Groq tier slows down questions that use several agents.",
            "Memory: it lasts for one browser session.")
    p("Next steps: add human grading and repeated runs, send simple questions directly to classic RAG to reduce cost, read full web "
      "pages instead of snippets, and store conversations permanently.")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


def default_results() -> Path:
    """Uses the final run only once it is complete: unequal question sets would make the averages misleading."""
    if FINAL.exists():
        records = json.loads(FINAL.read_text(encoding="utf-8"))["records"]
        done = {(r["case_id"], r["system"]) for r in records}
        expected = {(c.id, s) for c in build_benchmark_cases() for s in SYSTEMS
                    if s != "agentic_doc_only" or c.category in DOC_CATEGORIES}
        if expected <= done:
            return FINAL
        print(f"Final benchmark incomplete ({len(expected & done)}/{len(expected)} runs): using the 12-question run.")
    return BASELINE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=default_results())
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "Report_Agentic_RAG.docx")
    args = parser.parse_args()
    build(args.results, args.out)
    print(f"Saved {args.out} from {args.results}")
