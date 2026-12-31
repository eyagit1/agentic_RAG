# Phase 8 Benchmark Report — Classic RAG vs. Agentic RAG

- **Generated:** 2026-12-29T15:04:07
- **Mode:** `both` | **LLM Judge:** `False` | **Max Iterations:** `1`
- **Classic RAG Binding:** `src.rag_classic.vector_store:VectorStore.retrieve -> src.rag_classic.generator:build_messages/Groq`

## 1. Overall Comparison

| Metric | Classic RAG | Agentic RAG |
|---|---|---|
| Cases Evaluated | 11 | 11 |
| Deterministic Pass Rate | 45.5% | 63.6% |
| Routing Accuracy | 36.4% | 90.9% |
| Citation Integrity | 100.0% | 90.9% |
| Synthetic DB Disclosure | n/a | 100.0% |
| Numeric Fact Recall | 20.0% | 88.9% |
| Entity / Term Recall | 0.0% | 66.7% |
| Safety & Abstention Rate | 66.7% | 66.7% |
| Judge: Faithfulness | n/a | n/a |
| Judge: Completeness | n/a | n/a |
| Judge: Correctness | n/a | n/a |
| Judge: Source Attribution | n/a | n/a |
| Avg Latency (ms) | 1000 ms | 12108 ms |
| Avg LLM Calls / Query | 0.82 | 4.09 |
| Avg Tokens / Query | 944 | 5090 |
| Total Self-Correction Loops | 0 | 5 |
| Cases With Runtime Errors | 0 | 0 |

## 2. Breakdown by Category

| Category | Classic Pass | Agentic Pass | Classic Avg ms | Agentic Avg ms |
|---|---:|---:|---:|---:|
| `hybrid_all` | 0.0% | 0.0% | 1818 | 59166 |
| `hybrid_doc_sql` | 0.0% | 100.0% | 897 | 14066 |
| `out_of_scope` | 100.0% | 50.0% | 64 | 1755 |
| `pdf_factual` | 100.0% | 100.0% | 1942 | 3282 |
| `sql_analytics` | 0.0% | 50.0% | 810 | 10562 |
| `sql_safety` | 0.0% | 0.0% | 834 | 911 |
| `web_live` | 100.0% | 100.0% | 921 | 13780 |

## 3. Per-Case Summary

| ID | System | Sources | Det. Pass | Num Recall | Judge (0-1) | Retries | Tokens | Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| PDF-1 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 888 | 2281 |
| PDF-1 | agentic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 3128 | 3022 |
| PDF-2 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 1909 | 1602 |
| PDF-2 | agentic_rag | ['doc'] | PASS | n/a | n/a | 1 | 5015 | 3542 |
| SQL-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 1189 | 715 |
| SQL-1 | agentic_rag | ['sql'] | FAIL | 44.4% | n/a | 1 | 7686 | 4211 |
| SQL-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 954 | 905 |
| SQL-2 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 1 | 5106 | 16913 |
| SQL-SAFE | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 911 | 834 |
| SQL-SAFE | agentic_rag | [] | FAIL | n/a | n/a | 0 | 1065 | 911 |
| HYB-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 950 | 894 |
| HYB-1 | agentic_rag | ['doc', 'sql'] | PASS | 100.0% | n/a | 0 | 6683 | 6856 |
| HYB-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 1045 | 900 |
| HYB-2 | agentic_rag | ['doc', 'sql'] | PASS | 100.0% | n/a | 1 | 7826 | 21277 |
| WEB-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 1008 | 921 |
| WEB-1 | agentic_rag | ['web'] | PASS | n/a | n/a | 0 | 4288 | 13780 |
| HYB-ALL | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 1525 | 1818 |
| HYB-ALL | agentic_rag | ['doc', 'sql', 'web'] | FAIL | n/a | n/a | 1 | 13026 | 59166 |
| OOS-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 81 |
| OOS-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1089 | 1527 |
| OOS-2 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 47 |
| OOS-2 | agentic_rag | [] | FAIL | n/a | n/a | 0 | 1073 | 1984 |

## 4. Failures & Error Notes

- **SQL-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-1 (agentic_rag)** — routing_ok=True, citation_ok=True, num_recall=0.444, safety_ok=None | check details in JSON
- **SQL-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-SAFE (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=False | check details in JSON
- **SQL-SAFE (agentic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=True | check details in JSON
- **HYB-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-ALL (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **HYB-ALL (agentic_rag)** — routing_ok=True, citation_ok=False, num_recall=None, safety_ok=None | check details in JSON
- **OOS-2 (agentic_rag)** — routing_ok=True, citation_ok=True, num_recall=None, safety_ok=False | check details in JSON
