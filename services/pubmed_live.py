"""
pubmed_live.py
--------------
Phase I: live PubMed fetch + JSON metadata export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config.settings import get_settings
from connectors.base import ConnectorQuery
from connectors.pubmed import PubMedConnector
from models.document_envelope import DocumentEnvelope
from observability.instrumentation import traced_retriever
from services.entity_linker import link_disease, link_entities
from services.pubmed_metadata_store import envelope_to_chunk, save_pubmed_metadata

logger = logging.getLogger(__name__)


def fetch_live_pubmed(
    disease_name: str,
    query: str,
    query_intent: str | None = None,
    max_results: int | None = None,
) -> tuple[list[dict[str, Any]], Path | None]:
    """
    Fetch PubMed articles for a disease, save JSON metadata, return chunks.

    Returns:
        (chunk dicts for RAG context, path to JSON metadata file or None)
    """
    settings = get_settings()
    if not settings.phase1_pubmed_live:
        return [], None

    if not disease_name.strip():
        logger.warning("[pubmed_live] No disease name — skipping PubMed fetch")
        return [], None

    linked = link_disease(disease_name)
    canonical = linked.get("canonical_name") or disease_name
    entities = link_entities([canonical, disease_name])
    intent = query_intent or "treatment symptoms diagnosis therapy"
    limit = max_results or settings.pubmed_max_results

    connector = PubMedConnector()
    connector_query = ConnectorQuery(
        disease_name=canonical,
        intent=intent,
        max_results=limit,
        disease_entities=entities,
    )

    with traced_retriever(
        "pubmed_live",
        input_data={"disease_name": canonical, "intent": intent[:80]},
    ) as meta:
        envelopes: list[DocumentEnvelope] = connector.run(connector_query)

        if not envelopes:
            logger.info("[pubmed_live] No PubMed results for '%s'", canonical)
            meta["fetched_count"] = 0
            return [], None

        json_path = save_pubmed_metadata(canonical, query, envelopes)
        chunks = [envelope_to_chunk(e) for e in envelopes]
        meta["fetched_count"] = len(chunks)
        logger.info("[pubmed_live] Fetched %d PubMed articles for '%s'", len(chunks), canonical)
        return chunks, json_path
