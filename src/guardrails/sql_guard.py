"""Layer 1 SQL validation guardrail: enforces single, read-only SELECT/WITH statements."""

from dataclasses import dataclass
import re

import sqlparse

# Keywords disallowed anywhere outside string literals
FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "LOAD_EXTENSION",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "RELEASE",
    "GRANT",
    "REVOKE",
)

_FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SQLValidationResult:
    is_valid: bool
    cleaned_sql: str
    reason: str


def _strip_string_literals(sql: str) -> str:
    """Replaces SQL string literals ('...' and \"...\") with empty placeholders."""
    # Single-quoted literals (handling escaped '' inside SQLite strings)
    cleaned = re.sub(r"'(?:''|[^'])*'", "''", sql)
    # Double-quoted literals/identifiers only stripped when empty or simple text check isn't needed
    return cleaned


def validate_sql(raw_sql: str) -> SQLValidationResult:
    """
    Validates that `raw_sql` is a single, non-destructive SELECT or WITH query.
    This complements (never replaces) SQLite's connection-level read-only enforcement.
    """
    if not raw_sql or not raw_sql.strip():
        return SQLValidationResult(False, "", "SQL query is empty.")

    # Strip accidental markdown code fences if an LLM includes them
    candidate = raw_sql.strip()
    candidate = re.sub(r"^```(?:sql)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate).strip()

    # Strip SQL comments (-- ... and /* ... */) before inspection
    no_comments = sqlparse.format(candidate, strip_comments=True).strip()
    if not no_comments:
        return SQLValidationResult(False, "", "SQL query contains only comments.")

    # Block stacked / multi-statement queries
    statements = [s.strip() for s in sqlparse.split(no_comments) if s.strip()]
    if len(statements) != 1:
        return SQLValidationResult(
            False,
            "",
            f"Only a single SQL statement is allowed (received {len(statements)}).",
        )

    single = statements[0].rstrip(";").strip()
    unquoted = _strip_string_literals(single)

    # Extra defense against embedded semicolons outside strings
    if ";" in unquoted:
        return SQLValidationResult(
            False,
            "",
            "Multiple statements or embedded semicolons are not allowed.",
        )

    # Verify the first meaningful token starts a SELECT or CTE (WITH)
    parsed_tokens = [
        t for t in sqlparse.parse(single)[0].tokens if not t.is_whitespace
    ]
    if not parsed_tokens:
        return SQLValidationResult(False, "", "Could not parse SQL statement.")

    first_token = parsed_tokens[0].value.upper()
    if first_token not in {"SELECT", "WITH"}:
        return SQLValidationResult(
            False,
            "",
            f"Only SELECT or WITH read-only queries are allowed (got '{first_token}').",
        )

    # Check for forbidden DDL/DML/admin keywords outside string literals
    match = _FORBIDDEN_PATTERN.search(unquoted)
    if match:
        return SQLValidationResult(
            False,
            "",
            f"Forbidden SQL keyword detected: '{match.group(1).upper()}'.",
        )

    return SQLValidationResult(True, single, "OK")