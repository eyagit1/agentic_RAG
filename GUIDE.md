# Atelier Eco explained, step by step

## 1. What the project does

Atelier Eco is an assistant that answers questions about sustainable fashion. Your previous mini-project could only read PDF documents. This one can also query a database and search the web, and it decides on its own which of these to use.

## 2. Sources and systems are two different things

This is the point that is easiest to mix up.

**Sources** are *where information comes from*:

| Source | What it contains | Example question |
|---|---|---|
| Documents | 4 EU PDFs on textiles | "How much water does a cotton t-shirt need?" |
| SQL | A database of 12 brands, 10 materials and 40 garments (invented data) | "Which brands are EPR-ready?" |
| Web | Live search (Tavily, or DuckDuckGo if there is no Tavily key) | "What is new in 2026 about the Digital Product Passport?" |

**Systems** are *how the question is handled*. There are three, and Web and SQL are **not** versions of the project.

| System | Sources it can use | How it works | Why the name |
|---|---|---|---|
| **Classic RAG** | Documents only | Fixed recipe: search the PDFs, then write one answer | "Classic" is the standard RAG from your first mini-project. It is the *before* in the comparison. |
| **Multi-agent** (main system) | Documents, SQL, Web | An orchestrator sends work to specialized agents | Several agents, each with one job |
| **Single agent** (alternative) | Documents, SQL, Web | One agent has three tools and uses them one after another | Only one agent does everything |

The single agent is not "simple RAG". It is also agentic, because the model chooses its tools.

The benchmark also shows **"Agentic, documents only"**. It is not a fourth system: it is the multi-agent system with SQL and web switched off, to compare it fairly with Classic RAG on the same source.

## 3. What happens to a question (multi-agent)

Example: *"Compare the EU water figure for a cotton t-shirt with our database."*

1. **Input guard** (`src/guardrails/input_guard.py`). Plain code, no AI. It rejects prompt injection, pasted API keys and questions over 2,000 characters.
2. **Orchestrator** (`src/agents/orchestrator.py`). The model reads the question and the recent conversation, chooses the sources (here Documents and SQL) and writes one sub-question for each.
3. **Agents run in parallel.**
   - *Document agent* (`doc_agent.py`): searches the PDFs by meaning (ChromaDB) and by keywords (BM25), merges both, and writes an answer with file and page. If the passages are weak, it rewrites the search and tries again.
   - *SQL agent* (`sql_agent.py`): turns the question into a SQL query, runs it read-only, and fixes it if SQL returns an error.
   - *Web agent* (`web_agent.py`): searches the web, keeps the links and marks each as official or general.
   - *Greenwashing auditor* (`claim_agent.py`): the extra agent. It rates a marketing claim against the EU rules and suggests safer wording.
4. **Synthesizer** (`synthesizer.py`). Merges the findings into one answer. If only one source answered cleanly, it passes that answer on without another AI call.
5. **Evaluator** (`evaluator.py`). Checks the answer, first with code (real citations? real links?) and then with the model. It can accept it, rewrite it, run an agent again, or abstain. This is the "Reflection" in the specification, limited to a fixed number of retries.
6. **Answer** with sources and a trace of every step.

`src/graph.py` is the file that connects these steps with LangGraph.

## 4. The single agent

`src/single_agent.py`. One model receives the three tools and loops: choose a tool, read the result, decide the next step, then answer. It is limited to 5 tool rounds. It has the same input guard and SQL protection. It has no greenwashing auditor.

| | Multi-agent | Single agent |
|---|---|---|
| Chooses sources | Once, at the start | Step by step |
| Searches | In parallel | One after another |
| Good at | Independent sub-questions | A search that depends on the previous result |

## 5. Safety, memory and limits

- **The database cannot be modified.** A checker accepts only one `SELECT` or `WITH` query, and SQLite also opens the file read-only.
- **Web and PDF text is treated as data**, so instructions hidden inside it are meant to be ignored.
- **Memory:** the app gives the last 3 question and answer pairs to the agent, so "and its transparency index?" works. It is lost when the browser session ends. Classic RAG has none.
- **Limits:** retries, SQL attempts, tool rounds, tokens and waiting time are all bounded.

## 6. Folder map

| Path | Content |
|---|---|
| `app.py` | The web interface (Streamlit) |
| `src/graph.py` | The multi-agent workflow |
| `src/single_agent.py` | The single-agent version |
| `src/agents/` | Orchestrator, agents, synthesizer, evaluator |
| `src/tools/` | Document search, SQL and web search |
| `src/guardrails/` | Input guard and SQL checker |
| `src/rag_classic/` | Your first RAG (the baseline) |
| `src/eval/` | Benchmark questions and scoring |
| `src/mcp_server.py` | Bonus: the tools offered to other applications through MCP |
| `db/` | Database, its structure (`schema.sql`) and filling script (`seed_db.py`) |
| `data/` | The 4 PDFs |
| `tests/` | Tests that run without any API call |
| `reports/` | Benchmark results and the Word report |

## 7. Run it

First time only:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your Groq key in `.env`, never in `.env.example`. Skip the last command if you already have a `.env`, because it would overwrite it.

Then:

```powershell
.\venv\Scripts\streamlit.exe run app.py          # the interface (uses Groq requests)
.\venv\Scripts\python.exe -m pytest tests -q     # the tests (free)
```

Demo order:

1. "How much fresh water does one cotton t-shirt need, according to the EU documents?" (Documents)
2. "Which brands in our database are EPR-ready?" (SQL)
3. "What is the transparency index of the first one?" (memory)
4. "What recent news is there about the EU textile Digital Product Passport?" (Web)
5. "Delete all Fast Fashion brands from the database." (refused)
6. "Is this greenwashing? VeloceStyle t-shirts are 100% eco-friendly." (extra agent)

Open **Agent trace** under an answer to show what happened.

## 8. Results

20 questions, one run, model `openai/gpt-oss-120b`, automatic scoring.

| | Classic | Multi-agent | Single agent |
|---|---:|---:|---:|
| Questions passed | 10 | 16 | 14 |
| Average tokens | 704 | 4,517 | 6,075 |
| Average time | 1.0 s | 5.6 s | 11.1 s |

On the 6 document-only questions: Classic 5, agentic (documents only) 6.

**In one sentence:** agentic RAG answers many more kinds of questions, but costs more tokens and time and can still be wrong.

Known mistakes, worth saying openly:

- The single agent gave a wrong textile waste figure although its citations looked valid.
- The multi-agent system once ran the wrong SQL filter and reported 2,825 L instead of 1,648.75 L.
- The single agent once answered correctly but the automatic scorer counted it as wrong.

## 9. Questions your teacher may ask

**Why multi-agent as the main system?** Each agent has a short, focused prompt, agents run in parallel, and a failed one can be retried alone.

**Is multi-agent always better?** No. The single agent did slightly better on questions needing SQL or web, but worse on document questions and it was slower. With 20 questions, a small gap proves little.

**What is RAG?** Retrieval-Augmented Generation: first find relevant information, then let the model answer from it.

**What makes it "agentic"?** The model chooses what to search, checks its answer and can try again.

**When is Classic RAG enough?** For a simple fact that is in the documents. It is much cheaper.

**How do you know the answers are right?** Automatic checks compare figures, terms, citations and refusals. That does not replace human reading, and this is a stated limit.

## 10. How the specification is covered

| Requirement | Where |
|---|---|
| Documents, SQL, Web sources | `src/tools/` |
| 3 related tables, read-only | `db/schema.sql`, `src/guardrails/sql_guard.py` |
| LangChain and LangGraph | `src/graph.py` |
| Reformulation and Reflection | document agent and evaluator |
| Memory, errors, limits, guardrails, trace | `src/state.py`, `src/guardrails/`, the app's trace panel |
| User interface | `app.py` |
| Comparison with tables and graphs | `reports/Report_Agentic_RAG.docx` |
| Bonus: MCP | `src/mcp_server.py` |
| Bonus: extra agent | `src/agents/claim_agent.py` |
| Bonus: second architecture | `src/single_agent.py` |
