"""Lazy knowledge-graph nodes for catalog diseases."""

from __future__ import annotations

import logging

from services.ontology_lookup import normalize_orpha_code

logger = logging.getLogger(__name__)


def ensure_disease_graph_node(
    *,
    disease_name: str,
    orpha_code: str = "",
) -> None:
    """Upsert a minimal disease hub when ORPHA is known (best-effort)."""
    code = normalize_orpha_code(orpha_code)
    if not code or not disease_name.strip():
        return
    node_id = f"disease:{code}"
    try:
        from db.postgres_client import PostgresStore

        store = PostgresStore()
        if not store.ping():
            return
        store.upsert_entity_node(
            {
                "id": node_id,
                "kind": "disease",
                "label": disease_name.strip(),
                "orpha_code": code,
                "mondo_id": "",
                "umls_cui": "",
                "external_id": code.replace("ORPHA:", ""),
                "metadata": {"source": "lazy_registry"},
            }
        )
    except Exception as exc:
        logger.debug("[graph_registry] lazy upsert skipped: %s", exc)
