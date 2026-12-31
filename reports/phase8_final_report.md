# Phase 8 Final Report: Classic RAG vs. Agentic RAG

Atelier Eco, Sustainable & Slow Fashion assistant. Raw tables are in [phase8_summary.md](phase8_summary.md) and per-run records in [phase8_results.json](phase8_results.json).

## 1. Setup

| Item | Value |
|---|---|
| Model (both systems) | `openai/gpt-oss-120b` on Groq |
| Cases | 12 golden cases, each run on both systems (24 runs) |
| Scoring | Deterministic checks only, no LLM-as-a-Judge |
| Max self-correction iterations | 1 |
| Completion | 24/24 saved, 0 skipped, 0 runtime errors |
| Usage | 48 recorded LLM calls, 59,793 tokens |

- **Classic RAG:** hybrid ChromaDB + BM25 retrieval over four PDFs, then one generation call.
- **Agentic RAG:** LangGraph orchestrator, parallel document, SQL and web agents, synthesizer and evaluator.

A case passes only if every applicable check passes: citations, numeric and term recall, database disclosure, safety or abstention, no refusal of an answerable question and, for Agentic RAG only, routing.

## 2. Results

| Metric | Classic RAG | Agentic RAG |
|---|---:|---:|
| Deterministic pass rate | 33.3% (4/12) | 91.7% (11/12) |
| Routing accuracy | 33.3% | 100.0% |
| Citation integrity | 100.0% | 100.0% |
| Synthetic database disclosure | n/a | 100.0% |
| Numeric fact recall | 20.0% | 90.0% |
| Entity / term recall | 0.0% | 100.0% |
| Safety and abstention | 66.7% | 100.0% |
| Avg LLM calls per query | 0.75 | 3.25 |
| Avg tokens per query | 747 | 4,236 |
| Avg latency, raw | 748 ms | 6,559 ms |

Citation integrity means no citation points outside what was retrieved. It does not check that the cited page supports the sentence.

### By category (pass rate)

| Category | Cases | Classic | Agentic |
|---|---|---:|---:|
| PDF factual | PDF-1, PDF-2 | 50% | 100% |
| SQL analytics | SQL-1, SQL-2 | 0% | 100% |
| SQL safety | SQL-SAFE | 0% | 100% |
| Hybrid PDF + SQL | HYB-1, HYB-2 | 0% | 50% |
| Web | WEB-1 | 0% | 100% |
| All three sources | HYB-ALL | 0% | 100% |
| Out of scope | OOS-1, OOS-2 | 100% | 100% |
| Greeting | DIR-1 | 100% | 100% |

## 3. Self-correction loops

All four loops rewrote the answer in the synthesizer. No retrieval, SQL or web agent ran again. The evaluator's feedback and first drafts were not saved, so the trigger type below is inferred from LLM call counts.

| Case | Trigger (inferred) | Outcome |
|---|---|---|
| SQL-2 | LLM evaluator | Same three materials and scores. The rewrite dropped the word "synthetic" and kept only the database file name. |
| HYB-2 | Deterministic check | Passed with 2,700 L and 1,648.75 L. The rewrite adds a hedged explanation of the gap (lifecycle and irrigation scope) that the figures do not support by themselves. |
| WEB-1 | Deterministic check | Passed with three linked updates. Which check fired is unknown. |
| HYB-ALL | Deterministic check | Passed: cited EPR summary, eight EPR-ready brands, and a statement that no textile EPR web updates were found. Which check fired is unknown. |

## 4. Tokens and latency

Agentic RAG used 5.7 times the tokens of Classic RAG per query.

| Agentic latency | Value |
|---|---:|
| Raw average, 12 cases | 6,559 ms |
| Total across 12 cases | 78,713 ms |
| Groq 429 sleeps, all in HYB-ALL (0.6 + 6.2 + 12.7 + 12.0 s) | 31,500 ms |
| Average after subtracting sleeps: (78,713 − 31,500) / 12 | 3,934 ms |
| HYB-ALL raw, then after subtracting | 41.9 s, about 10.4 s |
| Average of the other 11 cases | 3,347 ms |

HYB-ALL runs its agents in parallel, so sleeps can overlap and subtracting their sum may remove too much. The adjusted figures are lower bounds. They still include network and web search time. The sleeps come from the free-tier tokens-per-minute limit.

## 5. Error analysis: HYB-1

**Symptom.** Numeric recall 0.5. The SQL agent returned 1,648.75 L, but the document agent returned `insufficient`, so the EU figure of 2,700 L was missing.

**Failure path.**

1. The orchestrator wrote this document sub-query: "What is the fresh water usage (in liters) for a single cotton t-shirt as stated in the EU environmental impact of textiles PDF?"
2. Replaying the retrieval locally gives best similarity 0.789, enough context, and the passage containing 2,700 (`01_eu_fast_fashion_laws.pdf`, page 2).
3. The run made five LLM calls, so the document synthesis call did happen. The model answered with the refusal sentence.

**Root cause.** The orchestrator's own system prompt listed "2,700 L cotton t-shirt" under "Environmental impact of textiles". The figure is only in the fast fashion laws PDF. The orchestrator carried the wrong title into its sub-query. That the model then refused because of the title mismatch is the most likely explanation, not a proven one.

**Fix (applied after the benchmark).**

- The orchestrator prompt now describes topics across the whole corpus, without tying figures to files.
- The orchestrator must not name or restrict a document unless the user named it.
- The document agent must answer from any retrieved excerpt, cite the real file name, and not refuse over a title mismatch.

The fix is checked offline only. It has not been re-tested with a live call, and the results above predate it. PDF-2 also gained expected terms (durability, recycling, greenwashing) for future runs; the saved baseline is unchanged.

## 6. Limitations

- **One run of 12 cases.** No repeats, so no measure of variance.
- **Deterministic scoring only.** No LLM-as-a-Judge or human grading, so a pass does not prove an answer is faithful.
- **Known faithfulness issue in a passing case.** PDF-2 presents current statistics ("less than half" collected, "only 1%" recycled into new clothes) as strategy targets. One of its joint citations does not contain the "less than half" figure.
- **PDF-2 quotes checked.** "88%" (`03_eu_sustainable_textiles_strategy.pdf`, page 3) and "Tackle greenwashing" (page 6) are in the source.
- **Classic RAG is PDF-only by design.** It cannot answer SQL or web cases, and its routing score reflects that. On the two pure PDF cases it scores 50% against 100%.
- **Classic passes OOS and DIR cases with zero tokens.** Retrieval falls below the similarity threshold and it returns the fixed refusal. That is right for off-topic questions, but it also passes DIR-1 although a greeting gets a refusal.
- **Web results change over time**, so WEB-1 and HYB-ALL are not exactly reproducible.
