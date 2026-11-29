"""
pubmed_metadata_store.py
------------------------
Save live PubMed fetch results as JSON metadata files.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from models.document_envelope import DocumentEnvelope

logger = logging.getLogger(__name__)

PUBMED_DATA_DIR = Path("data") / "pubmed"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", name.lower())
    slug = re.sub(r"[-\s]+", "_", slug).strip("_")
    return slug or "unknown"


def save_pubmed_metadata(
    disease_name: str,
    query: str,
    envelopes: list[DocumentEnvelope],
) -> Path:
    """Write PubMed fetch results to data/pubmed/{disease}_{timestamp}.json."""
    PUBMED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = PUBMED_DATA_DIR / f"{_slugify(disease_name)}_{ts}.json"

    payload = {
        "disease_name": disease_name,
        "query": query,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "article_count": len(envelopes),
        "articles": [e.model_dump(mode="json") for e in envelopes],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[pubmed_metadata_store] Saved %d articles -> %s", len(envelopes), path)
    return path


def envelope_to_chunk(envelope: DocumentEnvelope) -> dict:
    """Convert envelope to orchestrator chunk dict."""
    chunk_id = envelope.chunk_id()
    disease_label = ""
    if envelope.disease_entities:
        de = envelope.disease_entities[0]
        disease_label = de.orpha_code or de.name_raw
    return {
        "chunk_id": chunk_id,
        "text": envelope.text,
        "disease_name": disease_label,
        "source": envelope.source,
        "source_id": envelope.source_id,
        "title": envelope.title,
        "url": envelope.url,
        "trust_tier": envelope.trust_tier,
        "doc_type": envelope.doc_type,
        "published_date": envelope.published_date.isoformat() if envelope.published_date else None,
        "score": 0.0,
    }
