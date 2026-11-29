"""Corrective retrieval actions when CRAG grading finds insufficient evidence."""

from __future__ import annotations

import logging
from typing import Any

from connectors.base import ConnectorQuery
from connectors.clinicaltrials import ClinicalTrialsConnector
from observability.instrumentation import traced_span
from services.entity_linker import link_disease, link_entities
from services.graph_retrieval import answer_relationship_query, expand_from_disease
from services.pubmed_live import fetch_live_pubmed
from services.seed_loader import get_seed_by_name

logger = logging.getLogger(__name__)


def _envelope_to_chunk(envelope) -> dict[str, Any]:
    return {
        "chunk_id": envelope.chunk_id(),
        "text": envelope.text,
        "disease_name": envelope.disease_entities[0].name_raw if envelope.disease_entities else "",
        "source": envelope.source,
        "source_id": envelope.source_id,
        "title": envelope.title,
        "url": envelope.url,
        "trust_tier": envelope.trust_tier,
        "doc_type": envelope.doc_type,
        "score": 0.0,
        "retrieval_path": "corrective",
    }


def corrective_retrieve(state: dict[str, Any]) -> dict[str, Any]:
    """
    When CRAG confidence is low, fetch live PubMed, ClinicalTrials, and graph-expanded docs.
    """
    query = state.get("query", "")
    disease_name = state.get("disease_name", "") or query
    query_intent = state.get("query_intent", "")
    existing = list(state.get("retrieved_chunks") or [])
    chunk_map = dict(state.get("chunk_map") or {})
    seen = {c.get("chunk_id") for c in existing}

    linked = link_disease(disease_name)
    canonical = linked.get("canonical_name") or disease_name
    entities = link_entities([canonical, disease_name])
    seed = get_seed_by_name(canonical) or {}
    orpha = linked.get("orpha_code") or seed.get("orpha_code", "")

    new_chunks: list[dict[str, Any]] = []

    with traced_span("corrective_retrieve", input_data={"disease": canonical}) as meta:
        pubmed_chunks, _ = fetch_live_pubmed(
            disease_name=canonical,
            query=query,
            query_intent=query_intent,
        )
        for chunk in pubmed_chunks:
            cid = chunk.get("chunk_id", "")
            if cid and cid not in seen:
                seen.add(cid)
                chunk["retrieval_path"] = "corrective_pubmed"
                new_chunks.append(chunk)

        try:
            ct = ClinicalTrialsConnector()
            cq = ConnectorQuery(
                disease_name=canonical,
                intent=query_intent or "clinical trial treatment",
                max_results=5,
                disease_entities=entities,
            )
            for env in ct.run(cq):
                chunk = _envelope_to_chunk(env)
                if chunk["chunk_id"] not in seen:
                    seen.add(chunk["chunk_id"])
                    chunk["retrieval_path"] = "corrective_clinicaltrials"
                    new_chunks.append(chunk)
        except Exception as exc:
            logger.warning("[corrective_retrieve] ClinicalTrials failed: %s", exc)

        if orpha:
            try:
                graph_chunks, graph_meta = answer_relationship_query(query, orpha, hops=2)
                for chunk in graph_chunks:
                    cid = chunk.get("chunk_id", "")
                    if cid and cid not in seen:
                        seen.add(cid)
                        chunk["retrieval_path"] = "corrective_graph"
                        new_chunks.append(chunk)
                meta["graph_nodes"] = len(graph_meta.get("nodes", []))
            except Exception as exc:
                logger.warning("[corrective_retrieve] Graph expand failed: %s", exc)
                expanded = expand_from_disease(orpha, hops=1)
                meta["graph_nodes"] = len(expanded.get("nodes", []))

        meta["new_chunk_count"] = len(new_chunks)

    merged = existing + new_chunks
    for chunk in new_chunks:
        chunk_map[chunk["chunk_id"]] = chunk["text"]

    loops = int(state.get("crag_corrective_loops") or 0) + 1

    return {
        **state,
        "retrieved_chunks": merged,
        "chunk_map": chunk_map,
        "crag_corrective_loops": loops,
        "corrective_chunks_added": len(new_chunks),
    }
