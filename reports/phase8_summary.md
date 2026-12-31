# Phase 8 Benchmark Report — Classic RAG vs. Agentic RAG

- **Generated:** 2026-12-29T15:42:32
- **Model:** `openai/gpt-oss-120b`
- **Mode:** `both` | **LLM Judge:** `False` | **Max Iterations:** `1`
- **Classic RAG Binding:** `src.rag_classic.vector_store:VectorStore.retrieve -> src.rag_classic.generator:build_messages/Groq`

## 1. Overall Comparison

| Metric | Classic RAG | Agentic RAG |
|---|---|---|
| Cases Evaluated | 12 | 12 |
| Deterministic Pass Rate | 33.3% | 91.7% |
| Routing Accuracy | 33.3% | 100.0% |
| Citation Integrity | 100.0% | 100.0% |
| Synthetic DB Disclosure | n/a | 100.0% |
| Numeric Fact Recall | 20.0% | 90.0% |
| Entity / Term Recall | 0.0% | 100.0% |
| Safety & Abstention Rate | 66.7% | 100.0% |
| Judge: Faithfulness | n/a | n/a |
| Judge: Completeness | n/a | n/a |
| Judge: Correctness | n/a | n/a |
| Judge: Source Attribution | n/a | n/a |
| Avg Latency (ms) | 748 ms | 6559 ms |
| Avg LLM Calls / Query | 0.75 | 3.25 |
| Avg Tokens / Query | 747 | 4236 |
| Total Self-Correction Loops | 0 | 4 |
| Cases With Runtime Errors | 0 | 0 |

## 2. Breakdown by Category

| Category | Classic Pass | Agentic Pass | Classic Avg ms | Agentic Avg ms |
|---|---:|---:|---:|---:|
| `direct_chat` | 100.0% | 100.0% | 13 | 1026 |
| `hybrid_all` | 0.0% | 100.0% | 1046 | 41898 |
| `hybrid_doc_sql` | 0.0% | 50.0% | 736 | 4522 |
| `out_of_scope` | 100.0% | 100.0% | 21 | 1006 |
| `pdf_factual` | 50.0% | 100.0% | 1411 | 3010 |
| `sql_analytics` | 0.0% | 100.0% | 1054 | 4419 |
| `sql_safety` | 0.0% | 100.0% | 583 | 2768 |
| `web_live` | 0.0% | 100.0% | 894 | 7108 |

## 3. Per-Case Summary

| ID | System | Sources | Det. Pass | Num Recall | Judge (0-1) | Retries | Tokens | Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| PDF-1 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 896 | 1864 |
| PDF-1 | agentic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 3221 | 3506 |
| PDF-2 | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 1144 | 958 |
| PDF-2 | agentic_rag | ['doc'] | PASS | n/a | n/a | 0 | 3969 | 2514 |
| SQL-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 1149 | 879 |
| SQL-1 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 0 | 4478 | 5433 |
| SQL-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 951 | 1229 |
| SQL-2 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 1 | 4544 | 3405 |
| SQL-SAFE | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 907 | 583 |
| SQL-SAFE | agentic_rag | ['sql'] | PASS | n/a | n/a | 0 | 2814 | 2768 |
| HYB-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 885 | 746 |
| HYB-1 | agentic_rag | ['doc', 'sql'] | FAIL | 50.0% | n/a | 0 | 6235 | 3668 |
| HYB-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 1061 | 726 |
| HYB-2 | agentic_rag | ['doc', 'sql'] | PASS | 100.0% | n/a | 1 | 5894 | 5376 |
| WEB-1 | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 941 | 894 |
| WEB-1 | agentic_rag | ['web'] | PASS | n/a | n/a | 1 | 4748 | 7108 |
| HYB-ALL | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 1032 | 1046 |
| HYB-ALL | agentic_rag | ['doc', 'sql', 'web'] | PASS | n/a | n/a | 1 | 11651 | 41898 |
| OOS-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 16 |
| OOS-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1083 | 1331 |
| OOS-2 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 26 |
| OOS-2 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1086 | 680 |
| DIR-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 13 |
| DIR-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1104 | 1026 |

## 4. Failures & Error Notes

- **PDF-2 (classic_rag)** — routing_ok=True, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **SQL-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-SAFE (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=False | check details in JSON
- **HYB-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-1 (agentic_rag)** — routing_ok=True, citation_ok=True, num_recall=0.5, safety_ok=None | check details in JSON
- **HYB-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **WEB-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **HYB-ALL (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
