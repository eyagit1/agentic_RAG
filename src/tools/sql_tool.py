"""Read-only SQLite schema inspector and Text-to-SQL execution tool."""

from pathlib import Path
import sqlite3
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import settings
from src.guardrails.sql_guard import validate_sql

MAX_ROWS_DEFAULT = 50
MAX_ROWS_CAP = 100
MAX_VM_INSTRUCTIONS = 5_000_000  # Stops runaway Cartesian joins / recursive CTEs

# SQLite C-level authorizer actions permitted for LLM-generated read-only queries
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


class SQLQueryInput(BaseModel):
    """Input schema for executing a validated read-only SQLite query."""

    query: str = Field(
        description=(
            "A single read-only SQLite SELECT or WITH query using valid tables/columns "
            "from the database schema."
        )
    )
    max_rows: int = Field(
        default=MAX_ROWS_DEFAULT,
        ge=1,
        le=MAX_ROWS_CAP,
        description="Maximum number of rows to return (capped at 100).",
    )


def _read_only_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    """Engine-level hook that denies every non-read action (writes, DDL, PRAGMA, ATTACH)."""
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _open_read_only_connection(
    db_path: Path,
    enable_authorizer: bool = False,
) -> sqlite3.Connection:
    """
    Opens SQLite in strict read-only mode using defense in depth:
    1. RFC 3986 percent-encoded file URI with `?mode=ro` (OS/VFS read-only)
    2. `PRAGMA query_only = ON;` (engine-level write block)
    3. Optional C-level `set_authorizer` hook (strict SELECT/READ/FUNCTION allowlist)
    4. Progress handler step cap (protects against runaway queries)
    """
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"SQLite database not found: {resolved}. Run `python db/seed_db.py` first."
        )

    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.execute("PRAGMA query_only = ON;")

    # Interrupt queries exceeding the instruction budget
    steps = [0]

    def _progress_guard() -> int:
        steps[0] += 10_000
        return 1 if steps[0] > MAX_VM_INSTRUCTIONS else 0

    conn.set_progress_handler(_progress_guard, 10_000)

    if enable_authorizer:
        conn.set_authorizer(_read_only_authorizer)

    return conn


def get_schema_info(db_path: Path | None = None, sample_rows: int = 2) -> str:
    """Inspects tables, columns, PK/FK constraints, row counts, and sample values (read-only)."""
    target = db_path or settings.db_path
    conn = _open_read_only_connection(target, enable_authorizer=False)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]

        sections = [
            "DATABASE: fashion_sustainability.db (SQLite, READ-ONLY)",
            "NOTE: Data represents synthetic/illustrative sustainable fashion benchmark records.",
        ]
        for table in tables:
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            cols = conn.execute(
                "SELECT name, type, \"notnull\", pk FROM pragma_table_info(?)", (table,)
            ).fetchall()
            fks = conn.execute(
                'SELECT "from", "table", "to" FROM pragma_foreign_key_list(?)', (table,)
            ).fetchall()

            col_lines = []
            for name, col_type, not_null, is_pk in cols:
                flags = []
                if is_pk:
                    flags.append("PK")
                if not_null:
                    flags.append("NOT NULL")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                col_lines.append(f"  - {name} ({col_type}){flag_str}")

            fk_lines = [
                f"  - FK: {from_col} -> {ref_table}.{ref_col}"
                for from_col, ref_table, ref_col in fks
            ]

            section = f"\nTABLE {table} ({row_count} rows):\n" + "\n".join(col_lines)
            if fk_lines:
                section += "\n" + "\n".join(fk_lines)

            # Include distinct values for categorical columns or small sample rows
            if sample_rows > 0 and row_count > 0:
                col_names = [c[0] for c in cols]
                samples = conn.execute(
                    f'SELECT * FROM "{table}" LIMIT ?', (sample_rows,)
                ).fetchall()
                section += f"\n  Sample rows ({col_names}):"
                for s in samples:
                    section += f"\n    {s}"

            sections.append(section)

        return "\n".join(sections)
    finally:
        conn.close()


def format_rows_as_markdown(
    columns: list[str],
    rows: list[tuple],
    truncated: bool = False,
) -> str:
    """Formats query results into a compact Markdown table for LLM synthesis and UI display."""
    if not columns:
        return "(No columns returned)"
    if not rows:
        return "Query succeeded but returned 0 rows."

    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join("" if v is None else str(v) for v in row) + " |"
        for row in rows
    ]
    table = "\n".join([header, sep, *body])
    if truncated:
        table += f"\n\n*(Result truncated to first {len(rows)} rows.)*"
    return table


def execute_read_only_sql(
    raw_sql: str,
    max_rows: int = MAX_ROWS_DEFAULT,
    db_path: Path | None = None,
    skip_python_guard: bool = False,
) -> dict[str, Any]:
    """
    Validates and executes a read-only SQL query against SQLite.
    Returns structured metadata so the SQL Agent can self-correct syntax/schema errors
    while refusing unsafe requests. (`skip_python_guard=True` is strictly for security tests
    verifying that SQLite itself blocks write operations.)
    """
    limit = max(1, min(int(max_rows), MAX_ROWS_CAP))

    if not skip_python_guard:
        check = validate_sql(raw_sql)
        if not check.is_valid:
            return {
                "ok": False,
                "sql": raw_sql.strip(),
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "formatted_table": "",
                "error_type": "GUARDRAIL_BLOCKED",
                "error": check.reason,
            }
        sql_to_run = check.cleaned_sql
    else:
        sql_to_run = raw_sql.strip()

    target = db_path or settings.db_path
    conn = None
    try:
        conn = _open_read_only_connection(target, enable_authorizer=True)
        cursor = conn.execute(sql_to_run)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [tuple(r) for r in fetched[:limit]]
        return {
            "ok": True,
            "sql": sql_to_run,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "formatted_table": format_rows_as_markdown(columns, rows, truncated),
            "error_type": None,
            "error": None,
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "sql": sql_to_run,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "formatted_table": "",
            "error_type": "SQLITE_ERROR",
            "error": str(exc),
        }
    except Exception as exc:
        return {
            "ok": False,
            "sql": sql_to_run,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "formatted_table": "",
            "error_type": "RUNTIME_ERROR",
            "error": str(exc),
        }
    finally:
        if conn is not None:
            conn.close()


@tool("sql_schema_inspector")
def sql_schema_tool() -> str:
    """Inspect the schema, foreign keys, row counts, and sample rows of the Sustainable Fashion SQLite database."""
    try:
        return get_schema_info()
    except Exception as exc:
        return f"STATUS: ERROR\nDETAIL: {exc}"


@tool("sql_read_only_query", args_schema=SQLQueryInput)
def sql_query_tool(query: str, max_rows: int = MAX_ROWS_DEFAULT) -> str:
    """Execute a single read-only SQLite SELECT/WITH query on the Sustainable Fashion database (tables: brands, materials, garments)."""
    res = execute_read_only_sql(raw_sql=query, max_rows=max_rows)
    if not res["ok"]:
        return (
            f"STATUS: ERROR ({res['error_type']})\n"
            f"SQL: {res['sql']}\n"
            f"DETAIL: {res['error']}"
        )
    return (
        f"STATUS: OK\n"
        f"ROWS_RETURNED: {res['row_count']}"
        f"{' (truncated)' if res['truncated'] else ''}\n"
        f"SQL: {res['sql']}\n\n"
        f"{res['formatted_table']}"
    )