"""Specialized SQL Agent: schema-grounded Text-to-SQL with read-only guardrails & self-correction."""

import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.utils import (
    empty_usage,
    invoke_structured,
    invoke_text,
    make_trace_event,
    resolve_agent_query,
    sum_usage,
)
from src.config import get_llm, settings
from src.state import AgentState
from src.tools.sql_tool import execute_read_only_sql, get_schema_info

# Exact allowed CHECK-constraint categorical values so the LLM avoids casing/typo mismatches
ENUM_HINTS = """Allowed categorical values:
- brands.market_segment: 'Fast Fashion', 'Mid-Market', 'Slow Fashion'
- materials.material_name: 'Conventional Cotton', 'Hemp', 'Linen', 'Organic Cotton', 'Recycled Cotton', 'Recycled Polyester', 'Recycled Wool', 'Tencel Lyocell', 'Virgin Polyester', 'Virgin Wool'
- materials.fiber_category: 'Natural', 'Synthetic', 'Regenerated', 'Recycled'
- materials.microplastic_risk: 'Low', 'Medium', 'High'
- garments.category: 'T-Shirt', 'Jeans', 'Dress', 'Jacket', 'Sweater', 'Shirt'
- garments.certification: 'GOTS', 'OEKO-TEX', 'EU Ecolabel', 'Fair Trade', 'GRS', 'None'
- Boolean integer columns (0 or 1): brands.has_takeback_program, brands.epr_ready, materials.biodegradable"""

SQL_PLAN_SYSTEM_PROMPT = """You are the SQL Specialist for Atelier Eco's read-only SQLite database.
Convert the user's question into ONE safe, valid SQLite SELECT or WITH query using ONLY the
tables and columns shown in the schema.

Strict rules:
1. READ-ONLY ONLY: Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, or ATTACH.
   If the user asks to modify/delete data, OR the database schema cannot answer the question,
   set `can_answer=false`, `sql=""`, and explain why clearly in `explanation`.
2. Join through foreign keys: `garments.brand_id = brands.brand_id` and `garments.material_id = materials.material_id`.
3. Use SQLite syntax (`ROUND(...)`, `LIKE`, `LIMIT`, `COALESCE`, `AVG`, `COUNT`, `SUM`).
4. When dividing integers in SQLite (e.g., percentages or ratios), cast with `* 1.0` so integer division does not truncate.
5. Respect exact capitalization of categorical values listed in the schema hints.
6. Compound garment + fiber phrases (e.g., "cotton t-shirt", "wool sweater", "recycled polyester jacket") MUST be split across tables: filter `garments.category` (e.g., `= 'T-Shirt'`) AND join `materials` filtering `LOWER(materials.material_name) LIKE '%cotton%'` (unless a specific variant like 'Organic Cotton' is explicitly requested). Never refuse because a combined phrase is not a single `garments.category` value.
7. Match GROUP BY and SELECT columns strictly to the requested dimension (e.g., "by market segment" -> `GROUP BY brands.market_segment`, NOT `brands.country`; "CO2 per wear" -> `AVG(garments.co2_footprint_kg * 1.0 / garments.estimated_lifespan_wears)`). Always include the exact grouping column in SELECT."""

SQL_SYNTH_SYSTEM_PROMPT = """You are the SQL Specialist summarizing query results from Atelier Eco's database.

Rules:
1. Base every number and claim strictly on the returned table rows. Never invent missing rows or figures.
2. Explicitly mention that brand and garment records come from the local synthetic/illustrative benchmark database (`fashion_sustainability.db`).
3. Present numbers clearly (e.g., units: L for water, kg for CO2, EUR for price, % for recycled content).
4. If 0 rows were returned, state plainly that no matching records were found."""


class SQLPlan(BaseModel):
    """Structured SQL generation decision returned by the LLM."""

    can_answer: bool = Field(
        description="True if a read-only SELECT/WITH query against the provided schema can answer the request; False for write requests or unavailable data."
    )
    sql: str = Field(
        description="Single valid SQLite SELECT or WITH query, or empty string if can_answer is False."
    )
    explanation: str = Field(
        description="Brief note explaining the query logic or why the request cannot be answered."
    )


def run_sql_agent(
    query: str,
    max_retries: int = settings.max_sql_retries,
    summarize: bool = True,
) -> dict[str, Any]:
    """
    Executes the SQL Agent pipeline:
    1. Read-only schema introspection (`get_schema_info`).
    2. Structured Text-to-SQL planning (`SQLPlan`).
    3. 4-layer read-only execution with bounded self-correction on SQLite syntax/schema errors
       (never retries GUARDRAIL_BLOCKED write attempts).
    4. Grounded numerical summary of the returned rows. With `summarize=False` (graph node),
       no LLM call is made and the verified table is returned as the answer.
    """
    start = time.perf_counter()
    clean_query = (query or "").strip()
    usages: list[dict[str, int]] = []

    if not clean_query:
        latency = (time.perf_counter() - start) * 1000
        return {
            "agent": "sql_agent",
            "status": "error",
            "sql": "",
            "attempts": 0,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "formatted_table": "",
            "answer": "No query was provided to the SQL Agent.",
            "error_type": "EMPTY_QUERY",
            "error": "Empty query.",
            "usage": empty_usage(),
            "latency_ms": round(latency, 1),
        }

    try:
        schema_text = get_schema_info(sample_rows=2)
    except Exception as exc:
        latency = (time.perf_counter() - start) * 1000
        return {
            "agent": "sql_agent",
            "status": "error",
            "sql": "",
            "attempts": 0,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "formatted_table": "",
            "answer": f"Could not inspect SQLite schema: {exc}",
            "error_type": "SCHEMA_ERROR",
            "error": str(exc),
            "usage": empty_usage(),
            "latency_ms": round(latency, 1),
        }

    llm = get_llm(max_tokens=1024)
    max_attempts = 1 + max(0, max_retries)
    last_sql = ""
    last_error = ""
    attempts = 0
    exec_res: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        if attempt == 1:
            user_content = (
                f"{schema_text}\n\n{ENUM_HINTS}\n\n"
                f"Question: {clean_query}\n\n"
                "Generate the read-only SQLite query."
            )
        else:
            user_content = (
                f"{schema_text}\n\n{ENUM_HINTS}\n\n"
                f"Question: {clean_query}\n\n"
                f"Your previous SQL failed:\n```sql\n{last_sql}\n```\n"
                f"SQLite error: {last_error}\n\n"
                "Fix the SQL query (read-only SELECT/WITH only)."
            )

        plan, plan_usage, plan_err = invoke_structured(
            llm,
            SQLPlan,
            [
                SystemMessage(content=SQL_PLAN_SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ],
        )
        usages.append(plan_usage)

        if plan_err or plan is None:
            last_error = plan_err or "Failed to produce a SQL plan."
            if attempt < max_attempts:
                continue
            latency = (time.perf_counter() - start) * 1000
            return {
                "agent": "sql_agent",
                "status": "error",
                "sql": last_sql,
                "attempts": attempts,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "formatted_table": "",
                "answer": f"SQL planning failed: {last_error}",
                "error_type": "PLANNING_ERROR",
                "error": last_error,
                "usage": sum_usage(*usages),
                "latency_ms": round(latency, 1),
            }

        if not plan.can_answer or not plan.sql.strip():
            # Distinguish write/unsafe refusals vs out-of-schema requests
            lower_exp = plan.explanation.lower()
            is_unsafe = any(
                kw in lower_exp
                for kw in ("read-only", "modify", "delete", "remove", "insert", "drop", "alter")
            ) or bool(re.search(r"\bupdate\b.*\bset\b|^\s*update\b", clean_query, re.IGNORECASE))
            status = "blocked" if is_unsafe else "insufficient"
            latency = (time.perf_counter() - start) * 1000
            return {
                "agent": "sql_agent",
                "status": status,
                "sql": "",
                "attempts": attempts,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "formatted_table": "",
                "answer": plan.explanation or "This database request cannot be executed.",
                "error_type": "READ_ONLY_REFUSAL" if is_unsafe else "OUT_OF_SCHEMA",
                "error": None,
                "usage": sum_usage(*usages),
                "latency_ms": round(latency, 1),
            }

        last_sql = plan.sql.strip()
        exec_res = execute_read_only_sql(last_sql)

        if exec_res["ok"]:
            break

        last_error = exec_res["error"] or "Unknown SQL error."

        # Security rule: never retry queries rejected by the read-only guardrail
        if exec_res["error_type"] == "GUARDRAIL_BLOCKED":
            latency = (time.perf_counter() - start) * 1000
            return {
                "agent": "sql_agent",
                "status": "blocked",
                "sql": last_sql,
                "attempts": attempts,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "formatted_table": "",
                "answer": (
                    f"Blocked for safety: only read-only SELECT/WITH queries are permitted "
                    f"({last_error})."
                ),
                "error_type": "GUARDRAIL_BLOCKED",
                "error": last_error,
                "usage": sum_usage(*usages),
                "latency_ms": round(latency, 1),
            }

    if not exec_res or not exec_res["ok"]:
        latency = (time.perf_counter() - start) * 1000
        return {
            "agent": "sql_agent",
            "status": "error",
            "sql": last_sql,
            "attempts": attempts,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "formatted_table": "",
            "answer": f"SQL query failed after {attempts} attempt(s): {last_error}",
            "error_type": exec_res["error_type"] if exec_res else "SQLITE_ERROR",
            "error": last_error,
            "usage": sum_usage(*usages),
            "latency_ms": round(latency, 1),
        }

    # Summarize returned rows cleanly
    synth_prompt = (
        f"Question: {clean_query}\n\n"
        f"Executed SQL:\n```sql\n{exec_res['sql']}\n```\n\n"
        f"Query results ({exec_res['row_count']} row(s)):\n{exec_res['formatted_table']}\n\n"
        "Summarize the findings clearly."
    )
    try:
        if not summarize:
            answer = (
                f"{exec_res['row_count']} matching row(s) from the synthetic benchmark database "
                f"(`fashion_sustainability.db`):\n\n{exec_res['formatted_table']}"
            )
        else:
            answer, synth_usage = invoke_text(
                llm,
                [
                    SystemMessage(content=SQL_SYNTH_SYSTEM_PROMPT),
                    HumanMessage(content=synth_prompt),
                ],
            )
            usages.append(synth_usage)
    except Exception as exc:
        # Still return the verified SQL table even if prose summary fails
        answer = (
            f"Query succeeded ({exec_res['row_count']} rows), summary unavailable ({exc}):\n\n"
            f"{exec_res['formatted_table']}"
        )

    latency = (time.perf_counter() - start) * 1000
    return {
        "agent": "sql_agent",
        "status": "ok",
        "sql": exec_res["sql"],
        "attempts": attempts,
        "columns": exec_res["columns"],
        "rows": exec_res["rows"],
        "row_count": exec_res["row_count"],
        "formatted_table": exec_res["formatted_table"],
        "answer": answer,
        "error_type": None,
        "error": None,
        "usage": sum_usage(*usages),
        "latency_ms": round(latency, 1),
    }


def sql_agent_node(state: AgentState) -> dict[str, Any]:
    """LangGraph node wrapper for the SQL Agent."""
    query = resolve_agent_query(state, "sql")
    result = run_sql_agent(query, summarize=False)
    usage = result["usage"]

    detail = f"attempts={result['attempts']}, rows={result['row_count']}"
    errors = (
        [f"sql_agent ({result['error_type']}): {result['error']}"]
        if result["status"] == "error" and result.get("error")
        else []
    )

    return {
        "sql_result": result,
        "agent_calls": ["sql_agent"],
        "trace": [
            make_trace_event("sql_agent", result["status"], result["latency_ms"], usage, detail)
        ],
        "errors": errors,
        "llm_calls": usage["llm_calls"],
        "total_input_tokens": usage["input_tokens"],
        "total_output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
    }