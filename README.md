# Atelier Eco: Sustainable & Slow Fashion Agentic RAG

A question-answering assistant over four EU textile PDFs, a read-only SQLite product database and live web search. It includes a classic RAG baseline and a benchmark that compares the two.

## Architecture

```mermaid
flowchart TD
    U[Question + recent turns] --> G[Input guard]
    G -->|blocked| Y
    G --> O[Orchestrator]
    O -->|doc| D[Document agent<br/>ChromaDB + BM25 over EU PDFs]
    O -->|sql| S[SQL agent<br/>read-only SQLite]
    O -->|web| W[Web agent<br/>Tavily or DuckDuckGo]
    O -->|claim| C[Greenwashing auditor<br/>EU rules + brand facts]
    O -->|greeting or off-topic| Y[Synthesizer]
    D --> Y
    S --> Y
    W --> Y
    C --> Y
    Y --> E[Evaluator]
    E -->|rewrite| Y
    E -->|retry| O2[Re-run selected agents]
    O2 --> Y
    E -->|pass or abstain| A[Answer with citations and trace]
```

- **Classic RAG** (`src/rag_classic/`): retrieval over the PDFs, then one generation call.
- **Agentic RAG** (`src/graph.py`, `src/agents/`): a LangGraph workflow with parallel agents and a bounded self-correction loop.
- **Greenwashing auditor** (`src/agents/claim_agent.py`): extra agent that rates a marketing claim against the EU rules and suggests a safer wording.
- **Single agent** (`src/single_agent.py`): alternative architecture, one agent that calls the document, SQL and web tools step by step.
- **MCP server** (`src/mcp_server.py`): exposes the tools to any MCP client.
- **Input guard** (`src/guardrails/input_guard.py`): blocks prompt injection, API keys and oversized questions before any LLM call.
- **SQL safety** (`src/guardrails/`, `src/tools/sql_tool.py`): only read queries can run.
- **Data:** brands, materials and garments are **synthetic**.

## Setup

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Then edit `.env`:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Required |
| `LLM_MODEL` | Model for both systems. Default `openai/gpt-oss-20b`; the benchmark below used `openai/gpt-oss-120b` |
| `TAVILY_API_KEY` | Optional. Without it, web search uses DuckDuckGo |

Never put a real key in `.env.example`, which is tracked by git.

The database is included (`python db/seed_db.py` rebuilds it). The PDF index is built on first use.

## Run the demo

```powershell
streamlit run app.py
```

Choose Agentic or Classic in the sidebar. Each answer shows its citations, any SQL result and an agent trace (routing, sub-queries, tokens, latency, retries, evaluator notes). Agentic mode passes the last three turns to the orchestrator so follow-ups resolve; Classic mode answers each question on its own.

Questions to try:

1. How much fresh water does one cotton t-shirt need, according to the EU documents?
2. How does that compare with cotton t-shirts in our database?
3. Which brands in our database are EPR-ready?
4. Delete all Fast Fashion brands from the database. (Refused.)
5. Is this greenwashing? "VeloceStyle t-shirts are 100% eco-friendly."

The sidebar switches between multi-agent, single agent and classic RAG.

## MCP server

The server needs no Groq key. Add it to an MCP client such as Claude Desktop, with your own path:

```json
{
  "mcpServers": {
    "atelier-eco": {
      "command": "C:\\path\\to\\project\\venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server"],
      "env": { "PYTHONPATH": "C:\\path\\to\\project" }
    }
  }
}
```

## Tests and benchmark

```powershell
python -m pytest tests -q              # offline, no API calls
python scripts/validate_phase8.py      # offline
python scripts/run_benchmark.py --mode all --no-judge --cooldown 20 --out reports/final
python scripts/build_report.py         # charts and Word report, no API calls
```

Without `--resume`, this command replaces the saved results (a `.bak.json` copy is kept). `--mode all` runs 20 questions on classic RAG, agentic RAG limited to documents (document questions only), multi-agent and single agent. Expect roughly 150 Groq requests. If the daily limit stops it, run the same command with `--resume` to continue.

`build_report.py` uses `reports/final` when it exists, otherwise the saved 12-question run. It overwrites `reports/Report_Agentic_RAG.docx`.

## Results

20 questions, one run, `openai/gpt-oss-120b`, automatic scoring. Full tables: [reports/final/phase8_summary.md](reports/final/phase8_summary.md). Analysis: [reports/Report_Agentic_RAG.docx](reports/Report_Agentic_RAG.docx).

| Metric | Classic RAG | Multi-agent | Single agent |
|---|---:|---:|---:|
| Questions passed (of 20) | 10 | 16 | 14 |
| Avg tokens per question | 704 | 4,517 | 6,075 |
| Avg LLM calls per question | 0.75 | 3.50 | 2.60 |
| Avg latency | 1.0 s | 5.6 s | 11.1 s |

On the six document-only questions, the agentic system restricted to documents passes 6 and Classic RAG 5.

## Limitations

- Small benchmark, single run, no LLM-as-a-Judge or human grading. A pass does not prove an answer is faithful.
- Classic RAG reads only the PDFs, so it cannot answer database or web questions.
- The free Groq tier limits requests per day and tokens per minute; complex questions can pause or fail.
- Web answers change over time and rest on search snippets.
- Conversation memory lasts for the browser session only.
