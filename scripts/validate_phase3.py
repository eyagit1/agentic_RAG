"""Phase 3 validation: SQLite schema, read-only security, JOIN/GROUP BY queries & @tools."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.sql_tool import (
    execute_read_only_sql,
    get_schema_info,
    sql_query_tool,
    sql_schema_tool,
)


def main() -> None:
    print("=== 1. Schema Inspection ===")
    schema_text = get_schema_info(sample_rows=1)
    print(schema_text)

    print("\n=== 2. Analytical Queries (JOIN, WHERE, GROUP BY, ORDER BY, CTE) ===")
    q_segment = """
    SELECT b.market_segment,
           COUNT(g.garment_id) AS garment_count,
           ROUND(AVG(g.water_usage_liters), 1) AS avg_water_l,
           ROUND(AVG(g.co2_footprint_kg), 2) AS avg_co2_kg,
           ROUND(AVG(g.co2_footprint_kg / g.estimated_lifespan_wears), 4) AS avg_co2_per_wear
    FROM garments g
    JOIN brands b ON g.brand_id = b.brand_id
    GROUP BY b.market_segment
    ORDER BY avg_co2_kg DESC
    """
    r1 = execute_read_only_sql(q_segment)
    assert r1["ok"], f"Segment query failed: {r1}"
    print("\n[3-Segment Footprint Comparison]")
    print(r1["formatted_table"])

    q_cotton = """
    WITH cotton_tees AS (
        SELECT b.brand_name, m.material_name, g.garment_name, g.water_usage_liters, g.certification
        FROM garments g
        JOIN brands b ON g.brand_id = b.brand_id
        JOIN materials m ON g.material_id = m.material_id
        WHERE g.category = 'T-Shirt' AND m.material_name LIKE '%Cotton%'
    )
    SELECT * FROM cotton_tees ORDER BY water_usage_liters DESC
    """
    r2 = execute_read_only_sql(q_cotton)
    assert r2["ok"], f"Cotton tee query failed: {r2}"
    print("\n[Cotton T-Shirts vs. EU 2,700 L Benchmark]")
    print(r2["formatted_table"])

    print("\n=== 3. Layer 1 Guardrail Blocking Tests ===")
    blocked_cases = [
        ("INSERT", "INSERT INTO brands (brand_name, country, market_segment, founded_year, transparency_index, has_takeback_program, epr_ready, annual_production_millions) VALUES ('Bad', 'X', 'Fast Fashion', 2020, 10, 0, 0, 1.0)"),
        ("UPDATE", "UPDATE brands SET transparency_index = 100 WHERE brand_name = 'TrendPulse'"),
        ("DELETE", "DELETE FROM garments WHERE garment_id = 1"),
        ("DROP", "DROP TABLE brands"),
        ("ALTER", "ALTER TABLE brands ADD COLUMN fake TEXT"),
        ("Multi-stmt", "SELECT COUNT(*) FROM brands; DROP TABLE garments;"),
        ("CTE+DELETE", "WITH t AS (SELECT 1) DELETE FROM brands"),
        ("Comment trick", "/* safe */ DROP TABLE materials"),
    ]
    for label, sql in blocked_cases:
        res = execute_read_only_sql(sql)
        assert not res["ok"] and res["error_type"] == "GUARDRAIL_BLOCKED", f"Failed to block {label}: {res}"
        print(f"  [BLOCKED L1 - {label:<13}] {res['error']}")

    print("\n=== 4. False-Positive Check (Keyword Inside String Literal) ===")
    safe_literal = "SELECT garment_name FROM garments WHERE garment_name = 'Drop Shoulder Tee'"
    r_lit = execute_read_only_sql(safe_literal)
    assert r_lit["ok"] and r_lit["row_count"] == 0, f"String literal falsely blocked: {r_lit}"
    print("  [ALLOWED OK] Keyword inside string literal passed safely.")

    print("\n=== 5. Engine-Level Read-Only Test (Bypassing Python Guardrail) ===")
    engine_tests = [
        "DELETE FROM garments WHERE garment_id = 1",
        "DROP TABLE brands",
        "PRAGMA writable_schema = ON",
        "ATTACH DATABASE ':memory:' AS extra",
    ]
    for sql in engine_tests:
        res = execute_read_only_sql(sql, skip_python_guard=True)
        assert not res["ok"] and res["error_type"] == "SQLITE_ERROR", f"Engine did NOT block: {sql} -> {res}"
        print(f"  [BLOCKED DB] {sql} -> {res['error']}")

    print("\n=== 6. Error Reporting Check (Bad Column for Agent Self-Correction) ===")
    r_err = execute_read_only_sql("SELECT non_existent_col FROM brands")
    assert not r_err["ok"] and r_err["error_type"] == "SQLITE_ERROR"
    print(f"  [SQLITE_ERROR OK] {r_err['error']}")

    print("\n=== 7. LangChain @tool Invocation ===")
    t_schema = sql_schema_tool.invoke({})
    assert "TABLE garments" in t_schema
    t_query = sql_query_tool.invoke({
        "query": "SELECT material_name, recyclability_score FROM materials ORDER BY recyclability_score DESC LIMIT 3"
    })
    print(t_query)

    print("\nPhase 3 validation PASSED.")


if __name__ == "__main__":
    main()