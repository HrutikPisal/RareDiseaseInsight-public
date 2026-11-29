"""Seed disease ingest orchestration (Qdrant embed + Postgres audit)."""

from __future__ import annotations

import logging
from typing import Any

from services.corpus_store import load_prevector_chunks
from pipelines.ingestion_pipeline import IngestionPipeline
from services.seed_loader import canonicalize_seed_name, is_seed_disease

logger = logging.getLogger(__name__)


def ingest_seed_disease(disease_name: str, *, batch_size: int = 32) -> dict[str, Any]:
    """
    Re-embed prevector chunks for a seed disease into Qdrant and log the run in Postgres.
    """
    canonical = canonicalize_seed_name(disease_name)
    if not is_seed_disease(canonical):
        raise ValueError(f"'{disease_name}' is not a prototype seed disease")

    run_id: int | None = None
    pg = None
    try:
        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        if pg.ping():
            pg.ensure_schema()
            run_id = pg.start_ingestion_run(canonical, source="prevector")
    except Exception as exc:
        logger.warning("[ingest_service] Postgres unavailable for audit log: %s", exc)

    try:
        pipeline = IngestionPipeline()
        records = load_prevector_chunks(canonical)
        count = pipeline.run_from_prevector(canonical, batch_size=batch_size)
        pipeline.register_prevector_documents(canonical, records)
        result = {
            "disease": canonical,
            "chunks_upserted": count,
            "status": "ok",
            "run_id": run_id,
        }
        if pg and run_id is not None:
            pg.finish_ingestion_run(run_id, status="ok", chunks_upserted=count)
        logger.info("[ingest_service] %s -> %d chunks upserted", canonical, count)
        return result
    except Exception as exc:
        if pg and run_id is not None:
            pg.finish_ingestion_run(run_id, status="error", error_message=str(exc))
        raise
