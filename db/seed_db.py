"""
Creates and deterministically populates db/fashion_sustainability.db.

NOTE: Brands and garment records are synthetic/illustrative benchmark data modeled
after realistic Fast Fashion, Mid-Market, and Slow Fashion sustainability profiles
(e.g., conventional cotton T-shirt ~2,700 L water, matching EU textile references).
Fictional brand names are used so no invented claims are attributed to real companies.
"""

from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# (brand_name, country, market_segment, founded_year, transparency_index,
#  has_takeback_program, epr_ready, annual_production_millions)
BRANDS = [
    ("VeloceStyle", "Spain", "Fast Fashion", 2008, 22, 0, 0, 420.0),
    ("TrendPulse", "China", "Fast Fashion", 2012, 18, 0, 0, 580.0),
    ("FlashWear", "United Kingdom", "Fast Fashion", 2014, 24, 0, 0, 310.0),
    ("ModaNow", "Italy", "Fast Fashion", 2005, 31, 1, 0, 265.0),
    ("NordicLine", "Sweden", "Mid-Market", 1998, 54, 1, 1, 95.0),
    ("UrbanThread", "Germany", "Mid-Market", 2002, 58, 1, 1, 72.0),
    ("AtelierRiviera", "France", "Mid-Market", 2006, 61, 1, 1, 48.0),
    ("VerbenaCo", "Portugal", "Mid-Market", 2010, 64, 1, 1, 34.0),
    ("TerraLoom", "France", "Slow Fashion", 2016, 86, 1, 1, 1.8),
    ("EcoFibra", "Portugal", "Slow Fashion", 2017, 89, 1, 1, 1.2),
    ("SolenKnit", "Denmark", "Slow Fashion", 2018, 91, 1, 1, 0.9),
    ("PureWeave", "Netherlands", "Slow Fashion", 2015, 84, 1, 1, 2.4),
]

# (material_name, fiber_category, water_liters_per_kg, co2_kg_per_kg,
#  biodegradable, microplastic_risk, recyclability_score)
MATERIALS = [
    ("Conventional Cotton", "Natural", 10000.0, 5.9, 1, "Low", 6),
    ("Organic Cotton", "Natural", 4200.0, 3.1, 1, "Low", 8),
    ("Recycled Cotton", "Recycled", 800.0, 1.4, 1, "Low", 9),
    ("Virgin Polyester", "Synthetic", 70.0, 9.5, 0, "High", 4),
    ("Recycled Polyester", "Recycled", 45.0, 4.1, 0, "High", 6),
    ("Linen", "Natural", 2800.0, 2.2, 1, "Low", 9),
    ("Hemp", "Natural", 2100.0, 1.9, 1, "Low", 9),
    ("Tencel Lyocell", "Regenerated", 950.0, 2.6, 1, "Low", 8),
    ("Virgin Wool", "Natural", 6500.0, 13.5, 1, "Low", 7),
    ("Recycled Wool", "Recycled", 1200.0, 3.2, 1, "Low", 8),
]

# (brand_name, material_name, garment_name, category, weight_kg, price_eur,
#  recycled_content_pct, estimated_lifespan_wears, water_usage_liters,
#  co2_footprint_kg, certification, release_year)
GARMENTS = [
    # Fast Fashion (16 items)
    ("VeloceStyle", "Conventional Cotton", "Basic Crew Tee", "T-Shirt", 0.20, 9.99, 0.0, 18, 2700.0, 6.2, "None", 2024),
    ("VeloceStyle", "Virgin Polyester", "Satin Midi Dress", "Dress", 0.35, 29.99, 0.0, 12, 650.0, 11.4, "None", 2025),
    ("VeloceStyle", "Conventional Cotton", "Slim Distressed Jeans", "Jeans", 0.65, 34.99, 0.0, 40, 7400.0, 19.5, "None", 2024),
    ("VeloceStyle", "Virgin Polyester", "Padded Bomber Jacket", "Jacket", 0.85, 49.99, 0.0, 25, 1100.0, 22.8, "None", 2023),
    ("TrendPulse", "Virgin Polyester", "Party Crop Dress", "Dress", 0.28, 19.99, 0.0, 8, 590.0, 9.8, "None", 2025),
    ("TrendPulse", "Conventional Cotton", "Graphic Oversized Tee", "T-Shirt", 0.24, 11.99, 0.0, 14, 2950.0, 7.1, "None", 2025),
    ("TrendPulse", "Virgin Polyester", "Fleece Zip Jacket", "Jacket", 0.72, 32.99, 0.0, 20, 980.0, 18.6, "None", 2024),
    ("TrendPulse", "Virgin Polyester", "Ribbed Knit Sweater", "Sweater", 0.55, 24.99, 0.0, 15, 760.0, 14.9, "None", 2025),
    ("FlashWear", "Conventional Cotton", "Everyday Classic Shirt", "Shirt", 0.28, 18.99, 0.0, 20, 3100.0, 8.3, "None", 2024),
    ("FlashWear", "Virgin Polyester", "Mesh Evening Dress", "Dress", 0.30, 27.99, 0.0, 9, 610.0, 10.7, "None", 2026),
    ("FlashWear", "Conventional Cotton", "Cargo Straight Jeans", "Jeans", 0.70, 39.99, 5.0, 35, 7650.0, 20.9, "None", 2025),
    ("FlashWear", "Virgin Polyester", "Lightweight Wind Jacket", "Jacket", 0.45, 35.99, 0.0, 18, 700.0, 13.4, "None", 2024),
    ("ModaNow", "Conventional Cotton", "Pocket Cotton Tee", "T-Shirt", 0.21, 14.99, 10.0, 26, 2580.0, 5.8, "OEKO-TEX", 2024),
    ("ModaNow", "Recycled Polyester", "Pleated Skirt Dress", "Dress", 0.40, 44.99, 55.0, 28, 420.0, 7.2, "GRS", 2025),
    ("ModaNow", "Virgin Wool", "City Blend Sweater", "Sweater", 0.60, 54.99, 0.0, 32, 4200.0, 16.2, "None", 2023),
    ("ModaNow", "Conventional Cotton", "High-Rise Skinny Jeans", "Jeans", 0.62, 42.99, 12.0, 48, 6800.0, 16.8, "OEKO-TEX", 2025),
    # Mid-Market (14 items)
    ("NordicLine", "Organic Cotton", "Core Organic Tee", "T-Shirt", 0.20, 29.00, 15.0, 65, 1350.0, 3.6, "OEKO-TEX", 2024),
    ("NordicLine", "Recycled Polyester", "Shell Rain Jacket", "Jacket", 0.68, 129.00, 80.0, 85, 520.0, 9.4, "GRS", 2025),
    ("NordicLine", "Organic Cotton", "Selvedge Straight Jeans", "Jeans", 0.66, 95.00, 20.0, 110, 3800.0, 11.2, "EU Ecolabel", 2025),
    ("NordicLine", "Recycled Wool", "Scandi Crew Sweater", "Sweater", 0.58, 115.00, 65.0, 95, 1100.0, 6.8, "OEKO-TEX", 2026),
    ("UrbanThread", "Organic Cotton", "Oxford Button Shirt", "Shirt", 0.30, 69.00, 0.0, 80, 1680.0, 4.9, "GOTS", 2024),
    ("UrbanThread", "Tencel Lyocell", "Wrap Utility Dress", "Dress", 0.38, 98.00, 30.0, 75, 790.0, 4.5, "EU Ecolabel", 2025),
    ("UrbanThread", "Recycled Cotton", "Relaxed Taper Jeans", "Jeans", 0.64, 89.00, 45.0, 95, 2100.0, 8.7, "GRS", 2025),
    ("UrbanThread", "Recycled Polyester", "Urban Puffer Jacket", "Jacket", 0.88, 149.00, 90.0, 90, 610.0, 10.6, "GRS", 2024),
    ("AtelierRiviera", "Linen", "Summer Breeze Shirt", "Shirt", 0.25, 85.00, 0.0, 90, 940.0, 3.1, "OEKO-TEX", 2025),
    ("AtelierRiviera", "Tencel Lyocell", "Flow Midi Dress", "Dress", 0.34, 119.00, 20.0, 82, 710.0, 4.1, "EU Ecolabel", 2024),
    ("AtelierRiviera", "Organic Cotton", "Breton Striped Tee", "T-Shirt", 0.22, 42.00, 10.0, 78, 1420.0, 3.9, "GOTS", 2025),
    ("AtelierRiviera", "Virgin Wool", "Merino Cardigan Sweater", "Sweater", 0.52, 135.00, 0.0, 105, 3450.0, 12.1, "OEKO-TEX", 2023),
    ("VerbenaCo", "Hemp", "Workwear Overshirt", "Shirt", 0.42, 79.00, 25.0, 100, 1050.0, 3.8, "Fair Trade", 2025),
    ("VerbenaCo", "Recycled Cotton", "Everyday Loop Tee", "T-Shirt", 0.20, 34.00, 60.0, 72, 620.0, 2.3, "GRS", 2026),
    # Slow Fashion (10 items)
    ("TerraLoom", "Organic Cotton", "Heirloom Heavy Tee", "T-Shirt", 0.23, 48.00, 20.0, 140, 1180.0, 2.8, "GOTS", 2025),
    ("TerraLoom", "Linen", "Atelier Belted Dress", "Dress", 0.36, 145.00, 0.0, 150, 980.0, 2.9, "EU Ecolabel", 2025),
    ("TerraLoom", "Hemp", "Raw Heritage Jeans", "Jeans", 0.65, 138.00, 30.0, 180, 1540.0, 5.4, "GOTS", 2024),
    ("TerraLoom", "Recycled Wool", "Milled Trench Jacket", "Jacket", 0.95, 225.00, 80.0, 200, 1260.0, 7.6, "GRS", 2026),
    ("EcoFibra", "Recycled Cotton", "Zero-Waste Studio Tee", "T-Shirt", 0.19, 44.00, 85.0, 130, 390.0, 1.7, "GOTS", 2025),
    ("EcoFibra", "Tencel Lyocell", "Botanical Slip Dress", "Dress", 0.28, 132.00, 40.0, 125, 510.0, 2.6, "EU Ecolabel", 2026),
    ("EcoFibra", "Hemp", "Tailored Field Shirt", "Shirt", 0.32, 92.00, 35.0, 160, 760.0, 2.4, "Fair Trade", 2025),
    ("SolenKnit", "Recycled Wool", "Nordic Fisherman Sweater", "Sweater", 0.64, 168.00, 85.0, 190, 920.0, 4.3, "EU Ecolabel", 2025),
    ("PureWeave", "Recycled Cotton", "Circular Denim Jeans", "Jeans", 0.62, 128.00, 75.0, 165, 1120.0, 4.8, "GRS", 2026),
    ("PureWeave", "Linen", "Structured Studio Jacket", "Jacket", 0.60, 175.00, 25.0, 155, 1480.0, 5.1, "GOTS", 2025),
]


def seed_database(db_path: Path | None = None) -> Path:
    target = db_path or settings.db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")

        conn.executemany(
            """
            INSERT INTO brands (
                brand_name, country, market_segment, founded_year,
                transparency_index, has_takeback_program, epr_ready,
                annual_production_millions
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            BRANDS,
        )
        conn.executemany(
            """
            INSERT INTO materials (
                material_name, fiber_category, water_liters_per_kg,
                co2_kg_per_kg, biodegradable, microplastic_risk,
                recyclability_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            MATERIALS,
        )

        brand_map = {
            name: bid for bid, name in conn.execute("SELECT brand_id, brand_name FROM brands")
        }
        material_map = {
            name: mid for mid, name in conn.execute("SELECT material_id, material_name FROM materials")
        }

        garment_rows = [
            (brand_map[b], material_map[m], *rest) for b, m, *rest in GARMENTS
        ]
        conn.executemany(
            """
            INSERT INTO garments (
                brand_id, material_id, garment_name, category, weight_kg,
                price_eur, recycled_content_pct, estimated_lifespan_wears,
                water_usage_liters, co2_footprint_kg, certification, release_year
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            garment_rows,
        )
        conn.commit()

        # Verify row counts
        b_cnt = conn.execute("SELECT COUNT(*) FROM brands").fetchone()[0]
        m_cnt = conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0]
        g_cnt = conn.execute("SELECT COUNT(*) FROM garments").fetchone()[0]
        print(f"Database seeded successfully: {target}")
        print(f"  brands    : {b_cnt} rows")
        print(f"  materials : {m_cnt} rows")
        print(f"  garments  : {g_cnt} rows")
    finally:
        conn.close()

    return target


if __name__ == "__main__":
    seed_database()