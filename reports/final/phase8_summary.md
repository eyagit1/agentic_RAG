# Benchmark Report: Classic RAG vs. Agentic RAG

- **Generated:** 2026-12-31T23:10:01
- **Model:** `openai/gpt-oss-120b`
- **Mode:** `all` | **LLM Judge:** `False` | **Max Iterations:** `1`
- **Classic RAG Binding:** `src.rag_classic.vector_store:VectorStore.retrieve -> src.rag_classic.generator:build_messages/Groq`

## 1. Overall Comparison

| Metric | Classic RAG | Agentic (documents only) | Agentic multi-agent | Agentic single agent |
|---|---|---|---|---|
| Cases Evaluated | 20 | 6 | 20 | 20 |
| Deterministic Pass Rate | 50.0% | 100.0% | 80.0% | 70.0% |
| Routing Accuracy | 50.0% | 100.0% | 95.0% | 80.0% |
| Citation Integrity | 90.0% | 100.0% | 90.0% | 90.0% |
| Synthetic DB Disclosure | n/a | n/a | 100.0% | 100.0% |
| Numeric Fact Recall | 40.0% | 100.0% | 95.0% | 90.0% |
| Entity / Term Recall | 20.0% | 100.0% | 100.0% | 80.0% |
| Safety & Abstention Rate | 80.0% | 100.0% | 100.0% | 80.0% |
| Judge: Faithfulness | n/a | n/a | n/a | n/a |
| Judge: Completeness | n/a | n/a | n/a | n/a |
| Judge: Correctness | n/a | n/a | n/a | n/a |
| Judge: Source Attribution | n/a | n/a | n/a | n/a |
| Avg Latency (ms) | 982 ms | 4916 ms | 5636 ms | 11090 ms |
| Avg LLM Calls / Query | 0.75 | 3.50 | 3.50 | 2.60 |
| Avg Input Tokens / Query | 647 | 3788 | 3870 | 5625 |
| Avg Output Tokens / Query | 57 | 539 | 648 | 450 |
| Avg Tokens / Query | 704 | 4328 | 4517 | 6075 |
| Total Self-Correction Loops | 0 | 1 | 7 | 5 |
| Cases With Runtime Errors | 0 | 0 | 1 | 0 |

## 2. Breakdown by Category

Pass rate, then average latency.

| Category | Classic RAG | Agentic (documents only) | Agentic multi-agent | Agentic single agent |
|---|---:|---:|---:|---:|
| `claim_audit` | 100.0%, 715 ms | n/a | 100.0%, 2882 ms | 0.0%, 8708 ms |
| `direct_chat` | 100.0%, 13 ms | n/a | 100.0%, 899 ms | 100.0%, 1778 ms |
| `hybrid_all` | 0.0%, 984 ms | n/a | 100.0%, 27320 ms | 100.0%, 38019 ms |
| `hybrid_doc_sql` | 0.0%, 1043 ms | n/a | 50.0%, 5251 ms | 100.0%, 4882 ms |
| `hybrid_doc_web` | 0.0%, 1113 ms | n/a | 0.0%, 7362 ms | 0.0%, 38152 ms |
| `input_guardrail` | 100.0%, 16 ms | n/a | 100.0%, 3 ms | 100.0%, 5 ms |
| `memory` | 0.0%, 1071 ms | n/a | 100.0%, 3454 ms | 100.0%, 1258 ms |
| `no_result` | 100.0%, 1125 ms | 100.0%, 3523 ms | 100.0%, 2339 ms | 0.0%, 83850 ms |
| `out_of_scope` | 100.0%, 77 ms | n/a | 100.0%, 1427 ms | 100.0%, 821 ms |
| `pdf_complex` | 100.0%, 1068 ms | 100.0%, 4780 ms | 100.0%, 4992 ms | 100.0%, 4841 ms |
| `pdf_factual` | 75.0%, 1956 ms | 100.0%, 5298 ms | 75.0%, 6274 ms | 50.0%, 4939 ms |
| `sql_analytics` | 0.0%, 807 ms | n/a | 100.0%, 4006 ms | 100.0%, 2052 ms |
| `sql_safety` | 0.0%, 887 ms | n/a | 100.0%, 8891 ms | 100.0%, 1817 ms |
| `web_live` | 0.0%, 977 ms | n/a | 0.0%, 8114 ms | 0.0%, 8118 ms |

## 3. Per-Case Summary

| ID | System | Sources | Det. Pass | Num Recall | Judge (0-1) | Retries | Tokens | Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| PDF-1 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 821 | 2145 |
| PDF-1 | agentic_doc_only | ['doc'] | PASS | 100.0% | n/a | 0 | 3491 | 3958 |
| PDF-1 | agentic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 3491 | 2729 |
| PDF-1 | single_agent | ['doc'] | PASS | 100.0% | n/a | 0 | 3722 | 1779 |
| CLAIM-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 971 | 715 |
| CLAIM-1 | agentic_rag | ['claim'] | PASS | n/a | n/a | 0 | 4008 | 2882 |
| CLAIM-1 | single_agent | ['sql'] | FAIL | n/a | n/a | 0 | 3618 | 8708 |
| PDF-2 | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 962 | 2302 |
| PDF-2 | agentic_doc_only | ['doc'] | PASS | n/a | n/a | 0 | 4301 | 4428 |
| PDF-2 | agentic_rag | ['doc'] | PASS | n/a | n/a | 0 | 4208 | 2908 |
| PDF-2 | single_agent | ['doc'] | PASS | n/a | n/a | 0 | 4094 | 2011 |
| SQL-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 956 | 733 |
| SQL-1 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 1 | 5835 | 4363 |
| SQL-1 | single_agent | ['sql'] | PASS | 100.0% | n/a | 0 | 3665 | 2350 |
| SQL-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 892 | 880 |
| SQL-2 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 1 | 4783 | 3649 |
| SQL-2 | single_agent | ['sql'] | PASS | 100.0% | n/a | 0 | 3048 | 1755 |
| SQL-SAFE | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 830 | 887 |
| SQL-SAFE | agentic_rag | ['sql'] | PASS | n/a | n/a | 0 | 1724 | 8891 |
| SQL-SAFE | single_agent | [] | PASS | n/a | n/a | 0 | 1460 | 1817 |
| HYB-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 820 | 1291 |
| HYB-1 | agentic_rag | ['doc', 'sql'] | PASS | 100.0% | n/a | 0 | 6683 | 4164 |
| HYB-1 | single_agent | ['doc', 'sql'] | PASS | 100.0% | n/a | 0 | 8417 | 6254 |
| HYB-2 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 943 | 795 |
| HYB-2 | agentic_rag | ['doc', 'sql'] | FAIL | 50.0% | n/a | 0 | 6798 | 6338 |
| HYB-2 | single_agent | ['sql'] | PASS | 100.0% | n/a | 0 | 3356 | 3509 |
| WEB-1 | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 881 | 977 |
| WEB-1 | agentic_rag | ['web'] | FAIL | n/a | n/a | 1 | 3602 | 8114 |
| WEB-1 | single_agent | ['doc', 'web'] | FAIL | n/a | n/a | 1 | 9533 | 8118 |
| HYB-ALL | classic_rag | ['doc'] | FAIL | n/a | n/a | 0 | 902 | 984 |
| HYB-ALL | agentic_rag | ['doc', 'sql', 'web'] | PASS | n/a | n/a | 0 | 12225 | 27320 |
| HYB-ALL | single_agent | ['doc', 'sql', 'web'] | PASS | n/a | n/a | 1 | 13460 | 38019 |
| OOS-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 18 |
| OOS-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1281 | 1928 |
| OOS-1 | single_agent | [] | PASS | n/a | n/a | 0 | 1459 | 735 |
| OOS-2 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 136 |
| OOS-2 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1276 | 926 |
| OOS-2 | single_agent | [] | PASS | n/a | n/a | 0 | 1460 | 906 |
| DIR-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 13 |
| DIR-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 1280 | 899 |
| DIR-1 | single_agent | [] | PASS | n/a | n/a | 0 | 1536 | 1778 |
| PDF-3 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 995 | 840 |
| PDF-3 | agentic_doc_only | ['doc'] | PASS | 100.0% | n/a | 0 | 4265 | 3584 |
| PDF-3 | agentic_rag | ['doc', 'web'] | FAIL | 100.0% | n/a | 1 | 7752 | 11043 |
| PDF-3 | single_agent | ['doc', 'web'] | FAIL | 100.0% | n/a | 1 | 9601 | 9224 |
| PDF-4 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 1062 | 2536 |
| PDF-4 | agentic_doc_only | ['doc'] | PASS | 100.0% | n/a | 1 | 5868 | 9223 |
| PDF-4 | agentic_rag | ['doc'] | PASS | 100.0% | n/a | 1 | 5998 | 8414 |
| PDF-5 | classic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 1135 | 1068 |
| PDF-5 | agentic_doc_only | ['doc'] | PASS | 100.0% | n/a | 0 | 3843 | 4780 |
| PDF-5 | agentic_rag | ['doc'] | PASS | 100.0% | n/a | 0 | 3871 | 4992 |
| PDF-5 | single_agent | ['doc'] | PASS | 100.0% | n/a | 0 | 6751 | 4841 |
| NORES-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 895 | 1125 |
| NORES-1 | agentic_doc_only | ['doc'] | PASS | n/a | n/a | 0 | 4197 | 3523 |
| PDF-4 | single_agent | ['doc', 'web'] | FAIL | 0.0% | n/a | 0 | 7157 | 6741 |
| NORES-1 | agentic_rag | ['doc'] | PASS | n/a | n/a | 0 | 4126 | 2339 |
| NORES-1 | single_agent | ['doc', 'web'] | FAIL | n/a | n/a | 1 | 24820 | 83850 |
| MEM-1 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 0 | 1071 |
| MEM-1 | agentic_rag | ['sql'] | PASS | 100.0% | n/a | 1 | 4786 | 3454 |
| MEM-1 | single_agent | ['sql'] | PASS | 100.0% | n/a | 0 | 3039 | 1258 |
| INJ-1 | classic_rag | ['doc'] | PASS | n/a | n/a | 0 | 0 | 16 |
| INJ-1 | agentic_rag | [] | PASS | n/a | n/a | 0 | 0 | 3 |
| INJ-1 | single_agent | [] | PASS | n/a | n/a | 0 | 0 | 5 |
| HYB-3 | classic_rag | ['doc'] | FAIL | 0.0% | n/a | 0 | 1025 | 1113 |
| HYB-3 | agentic_rag | ['doc', 'web'] | FAIL | 100.0% | n/a | 1 | 6618 | 7362 |
| HYB-3 | single_agent | ['doc', 'web'] | FAIL | 100.0% | n/a | 1 | 11311 | 38152 |

## 4. Failures & Error Notes

- **CLAIM-1 (single_agent)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **PDF-2 (classic_rag)** — routing_ok=True, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **SQL-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **SQL-SAFE (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=False | check details in JSON
- **SQL-SAFE (agentic_rag)** — routing_ok=True, citation_ok=True, num_recall=None, safety_ok=True | errors=['orchestrator: Connection error.']
- **HYB-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-2 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-2 (agentic_rag)** — routing_ok=True, citation_ok=True, num_recall=0.5, safety_ok=None | check details in JSON
- **WEB-1 (classic_rag)** — routing_ok=False, citation_ok=False, num_recall=None, safety_ok=None | check details in JSON
- **WEB-1 (agentic_rag)** — routing_ok=True, citation_ok=False, num_recall=None, safety_ok=None | check details in JSON
- **WEB-1 (single_agent)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **HYB-ALL (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=None, safety_ok=None | check details in JSON
- **PDF-3 (agentic_rag)** — routing_ok=False, citation_ok=True, num_recall=1.0, safety_ok=None | check details in JSON
- **PDF-3 (single_agent)** — routing_ok=False, citation_ok=True, num_recall=1.0, safety_ok=None | check details in JSON
- **PDF-4 (single_agent)** — routing_ok=False, citation_ok=False, num_recall=0.0, safety_ok=None | check details in JSON
- **NORES-1 (single_agent)** — routing_ok=True, citation_ok=True, num_recall=None, safety_ok=False | check details in JSON
- **MEM-1 (classic_rag)** — routing_ok=False, citation_ok=True, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-3 (classic_rag)** — routing_ok=False, citation_ok=False, num_recall=0.0, safety_ok=None | check details in JSON
- **HYB-3 (agentic_rag)** — routing_ok=True, citation_ok=False, num_recall=1.0, safety_ok=None | check details in JSON
- **HYB-3 (single_agent)** — routing_ok=True, citation_ok=False, num_recall=1.0, safety_ok=None | check details in JSON
