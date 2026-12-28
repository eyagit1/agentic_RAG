-- Relational schema for Atelier Eco Sustainable Fashion benchmark database
-- Three interconnected tables with primary keys, foreign keys, and CHECK constraints

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS garments;
DROP TABLE IF EXISTS materials;
DROP TABLE IF EXISTS brands;

CREATE TABLE brands (
    brand_id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_name TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL,
    market_segment TEXT NOT NULL
        CHECK (market_segment IN ('Fast Fashion', 'Mid-Market', 'Slow Fashion')),
    founded_year INTEGER NOT NULL
        CHECK (founded_year BETWEEN 1850 AND 2026),
    transparency_index INTEGER NOT NULL
        CHECK (transparency_index BETWEEN 0 AND 100),
    has_takeback_program INTEGER NOT NULL
        CHECK (has_takeback_program IN (0, 1)),
    epr_ready INTEGER NOT NULL
        CHECK (epr_ready IN (0, 1)),
    annual_production_millions REAL NOT NULL
        CHECK (annual_production_millions > 0)
);

CREATE TABLE materials (
    material_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_name TEXT NOT NULL UNIQUE,
    fiber_category TEXT NOT NULL
        CHECK (fiber_category IN ('Natural', 'Synthetic', 'Regenerated', 'Recycled')),
    water_liters_per_kg REAL NOT NULL
        CHECK (water_liters_per_kg >= 0),
    co2_kg_per_kg REAL NOT NULL
        CHECK (co2_kg_per_kg >= 0),
    biodegradable INTEGER NOT NULL
        CHECK (biodegradable IN (0, 1)),
    microplastic_risk TEXT NOT NULL
        CHECK (microplastic_risk IN ('Low', 'Medium', 'High')),
    recyclability_score INTEGER NOT NULL
        CHECK (recyclability_score BETWEEN 1 AND 10)
);

CREATE TABLE garments (
    garment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_id INTEGER NOT NULL,
    material_id INTEGER NOT NULL,
    garment_name TEXT NOT NULL,
    category TEXT NOT NULL
        CHECK (category IN ('T-Shirt', 'Jeans', 'Dress', 'Jacket', 'Sweater', 'Shirt')),
    weight_kg REAL NOT NULL
        CHECK (weight_kg > 0),
    price_eur REAL NOT NULL
        CHECK (price_eur > 0),
    recycled_content_pct REAL NOT NULL
        CHECK (recycled_content_pct BETWEEN 0 AND 100),
    estimated_lifespan_wears INTEGER NOT NULL
        CHECK (estimated_lifespan_wears > 0),
    water_usage_liters REAL NOT NULL
        CHECK (water_usage_liters >= 0),
    co2_footprint_kg REAL NOT NULL
        CHECK (co2_footprint_kg >= 0),
    certification TEXT NOT NULL
        CHECK (certification IN ('GOTS', 'OEKO-TEX', 'EU Ecolabel', 'Fair Trade', 'GRS', 'None')),
    release_year INTEGER NOT NULL
        CHECK (release_year BETWEEN 2020 AND 2026),
    FOREIGN KEY (brand_id) REFERENCES brands(brand_id) ON DELETE RESTRICT,
    FOREIGN KEY (material_id) REFERENCES materials(material_id) ON DELETE RESTRICT
);

CREATE INDEX idx_garments_brand ON garments(brand_id);
CREATE INDEX idx_garments_material ON garments(material_id);
CREATE INDEX idx_garments_category ON garments(category);