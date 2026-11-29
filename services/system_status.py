"""
system_status.py — backend-only system health check.

Moved out of the API/UI layer on purpose: this is an operator tool for checking
infrastructure health (Redis, Postgres, Chroma, Qdrant, embed progress, queue
depth), not a user-facing feature. Call get_system_status() directly from a
Python shell or script, or run this file to print a formatted report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from db.redis_client import RedisStore
from services.seed_loader import load_seed_diseases
from tools.disease_store import get_document_count

logger = logging.getLogger(__name__)

EMBED_REPORT_PATH = Path("data") / "validation" / "embed_report.json"


@dataclass
class SystemStatus:
    status: str
    redis_connected: bool
    postgres_connected: bool
    postgres_trial_count: int
    postgres_document_count: int
    postgres_seed_count: int
    chroma_connected: bool
    chroma_doc_count: int
    qdrant_connected: bool
    qdrant_point_count: int
    seed_disease_count: int
    corpus_embed_progress: float | None
    scraping_queue_depth: int
    agents_healthy: bool

    def as_dict(self) -> dict:
        return asdict(self)


def qdrant_stats() -> tuple[bool, int]:
    try:
        from db.qdrant_client import QdrantStore

        store = QdrantStore()
        return True, store.count()
    except Exception as exc:
        logger.debug("Qdrant stats unavailable: %s", exc)
        return False, 0


def _postgres_stats() -> tuple[bool, int, int, int]:
    try:
        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        if not pg.ping():
            return False, 0, 0, 0
        return True, pg.count_trials(), pg.count_documents(), pg.count_seed_diseases()
    except Exception as exc:
        logger.debug("Postgres stats unavailable: %s", exc)
        return False, 0, 0, 0


def _embed_progress() -> float | None:
    if not EMBED_REPORT_PATH.exists():
        return None
    try:
        report = json.loads(EMBED_REPORT_PATH.read_text(encoding="utf-8"))
        prevector = report.get("total_prevector_chunks") or 0
        if prevector <= 0:
            return None
        after = report.get("qdrant_points_after") or 0
        return round(min(after / prevector, 1.0), 3)
    except Exception:
        return None


def get_system_status() -> SystemStatus:
    """Check every backing service and return a single health snapshot."""
    redis = RedisStore()
    redis_ok = redis.ping()
    chroma_count = get_document_count()
    chroma_ok = chroma_count > 0
    qdrant_ok, qdrant_count = qdrant_stats()
    pg_ok, pg_trials, pg_docs, pg_seeds = _postgres_stats()
    queue_depth = redis.queue_depth()
    embed_progress = _embed_progress()

    healthy = chroma_ok and (qdrant_ok or chroma_ok)
    return SystemStatus(
        status="ok" if healthy else "degraded",
        redis_connected=redis_ok,
        postgres_connected=pg_ok,
        postgres_trial_count=pg_trials,
        postgres_document_count=pg_docs,
        postgres_seed_count=pg_seeds,
        chroma_connected=chroma_ok,
        chroma_doc_count=chroma_count,
        qdrant_connected=qdrant_ok,
        qdrant_point_count=qdrant_count,
        seed_disease_count=len(load_seed_diseases()),
        corpus_embed_progress=embed_progress,
        scraping_queue_depth=queue_depth,
        agents_healthy=healthy,
    )


if __name__ == "__main__":
    status = get_system_status()
    print(json.dumps(status.as_dict(), indent=2))
