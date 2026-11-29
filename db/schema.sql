-- RareDiseaseInsight structured store (25 seed diseases prototype)
-- Vectors remain in Qdrant; this schema holds registry + trials + audit logs.

CREATE TABLE IF NOT EXISTS seed_diseases (
    id SERIAL PRIMARY KEY,
    canonical_name TEXT NOT NULL UNIQUE,
    orpha_code TEXT,
    category TEXT,
    synonyms JSONB NOT NULL DEFAULT '[]'::jsonb,
    expected_data_richness TEXT,
    has_fda_orphan BOOLEAN NOT NULL DEFAULT FALSE,
    has_active_trials BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS clinical_trials (
    id SERIAL PRIMARY KEY,
    nct_id TEXT NOT NULL,
    disease_name TEXT NOT NULL REFERENCES seed_diseases (canonical_name) ON DELETE CASCADE,
    title TEXT,
    status TEXT,
    phase TEXT,
    eligibility_summary TEXT,
    url TEXT,
    start_date TEXT,
    completion_date TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (nct_id, disease_name)
);

CREATE INDEX IF NOT EXISTS idx_clinical_trials_disease ON clinical_trials (disease_name);

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    disease_name TEXT NOT NULL,
    title TEXT,
    content_hash TEXT,
    doc_type TEXT,
    trust_tier INT,
    url TEXT,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source, source_id, disease_name)
);

CREATE INDEX IF NOT EXISTS idx_documents_disease ON documents (disease_name);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents (content_hash);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id SERIAL PRIMARY KEY,
    disease_name TEXT NOT NULL,
    source TEXT,
    status TEXT NOT NULL,
    chunks_upserted INT NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_disease ON ingestion_runs (disease_name);

CREATE TABLE IF NOT EXISTS html_fetches (
    id SERIAL PRIMARY KEY,
    url TEXT NOT NULL,
    local_path TEXT NOT NULL,
    content_hash TEXT,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (url, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_html_fetches_url ON html_fetches (url);

-- Knowledge graph (Postgres adjacency — GraphRAG v1)
CREATE TABLE IF NOT EXISTS entity_nodes (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('disease', 'gene', 'phenotype', 'drug', 'trial')),
    label TEXT NOT NULL,
    orpha_code TEXT,
    mondo_id TEXT,
    umls_cui TEXT,
    external_id TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS entity_edges (
    id SERIAL PRIMARY KEY,
    src_id TEXT NOT NULL REFERENCES entity_nodes (id) ON DELETE CASCADE,
    dst_id TEXT NOT NULL REFERENCES entity_nodes (id) ON DELETE CASCADE,
    rel_type TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'build_script',
    confidence REAL NOT NULL DEFAULT 1.0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (src_id, dst_id, rel_type)
);

CREATE INDEX IF NOT EXISTS idx_entity_nodes_kind_orpha ON entity_nodes (kind, orpha_code);
CREATE INDEX IF NOT EXISTS idx_entity_nodes_kind_label ON entity_nodes (kind, label);
CREATE INDEX IF NOT EXISTS idx_entity_edges_rel_type ON entity_edges (rel_type);
CREATE INDEX IF NOT EXISTS idx_entity_edges_src_dst ON entity_edges (src_id, dst_id);

-- Orphanet-scale catalog (CSV + seeds; ORPHA optional per row)
CREATE TABLE IF NOT EXISTS rare_disease_registry (
    id SERIAL PRIMARY KEY,
    orpha_code TEXT UNIQUE,
    canonical_name TEXT NOT NULL UNIQUE,
    synonyms JSONB NOT NULL DEFAULT '[]'::jsonb,
    category TEXT,
    is_featured BOOLEAN NOT NULL DEFAULT FALSE,
    source TEXT NOT NULL DEFAULT 'csv',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rare_disease_registry_name_lower
    ON rare_disease_registry (LOWER(canonical_name));
CREATE INDEX IF NOT EXISTS idx_rare_disease_registry_featured
    ON rare_disease_registry (is_featured) WHERE is_featured = TRUE;

-- Trials may reference any catalog disease (not only legacy seed_diseases rows)
ALTER TABLE clinical_trials DROP CONSTRAINT IF EXISTS clinical_trials_disease_name_fkey;
