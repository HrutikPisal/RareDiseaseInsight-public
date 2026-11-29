"""GraphRAG retrieval — Postgres adjacency + Qdrant doc fetch (second retrieval path)."""

from __future__ import annotations

import logging
import re
from typing import Any

from config.settings import get_settings
from db.postgres_client import PostgresStore
from observability.instrumentation import traced_retriever
from services.ontology_lookup import normalize_orpha_code
from services.qdrant_retrieval import retrieve_literature
from services.seed_loader import get_seed_by_name

logger = logging.getLogger(__name__)

_postgres: PostgresStore | None = None


def _get_store() -> PostgresStore:
    global _postgres
    if _postgres is None:
        _postgres = PostgresStore()
    return _postgres


def expand_from_disease(orpha_code: str, *, hops: int = 2) -> dict[str, Any]:
    """BFS over Postgres edges from a disease ORPHA hub."""
    code = normalize_orpha_code(orpha_code)
    if not code:
        return {"nodes": [], "edges": [], "orpha_codes": [], "gene_symbols": [], "nct_ids": []}

    store = _get_store()
    nodes = store.find_nodes_by_orpha(code)
    if not nodes:
        start_id = f"disease:{code}"
    else:
        start_id = nodes[0]["id"]

    expanded = store.bfs_expand([start_id], hops=hops)
    orpha_codes: set[str] = set()
    gene_symbols: set[str] = set()
    nct_ids: set[str] = set()

    for node in expanded.get("nodes", []):
        if node.get("orpha_code"):
            orpha_codes.add(normalize_orpha_code(node["orpha_code"]))
        kind = node.get("kind", "")
        label = node.get("label", "")
        if kind == "gene" and label:
            gene_symbols.add(label.upper())
        ext = node.get("external_id") or ""
        if kind == "trial" and ext:
            nct_ids.add(ext.upper())

    return {
        **expanded,
        "orpha_codes": sorted(orpha_codes),
        "gene_symbols": sorted(gene_symbols),
        "nct_ids": sorted(nct_ids),
    }


def fetch_docs_for_entities(
    query: str,
    *,
    orpha_codes: list[str] | None = None,
    nct_ids: list[str] | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fetch Qdrant chunks filtered by ORPHA codes or trial NCT IDs."""
    from db.qdrant_client import QdrantStore
    from tools.embedding_tool import embed_query

    settings = get_settings()
    store = QdrantStore()
    if store.count() == 0:
        return []

    vector = embed_query(query)
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()

    for code in orpha_codes or []:
        seed = get_seed_by_name(code) or {}
        disease_name = seed.get("canonical_name", "")
        if not disease_name:
            for s in _seed_orpha_map().items():
                if s[1] == normalize_orpha_code(code):
                    disease_name = s[0]
                    break
        hits = store.search(
            query_vector=vector,
            limit=limit,
            disease_filter=disease_name or None,
            orpha_code=normalize_orpha_code(code),
        )
        for hit in hits:
            cid = hit.get("chunk_id", "")
            if cid and cid not in seen:
                seen.add(cid)
                chunk = _hit_to_graph_chunk(hit)
                chunks.append(chunk)

    for nct in nct_ids or []:
        hits = store.search_by_source_ids(
            query_vector=vector,
            source_ids=[nct],
            limit=min(3, limit),
        )
        for hit in hits:
            cid = hit.get("chunk_id", "")
            if cid and cid not in seen:
                seen.add(cid)
                chunks.append(_hit_to_graph_chunk(hit))

    if not chunks and orpha_codes:
        for code in orpha_codes[:3]:
            seed_entry = _seed_for_orpha(code)
            if seed_entry:
                chunks.extend(
                    retrieve_literature(query, seed_entry, limit=limit)
                )

    for c in chunks:
        c["retrieval_path"] = "graph"
    return chunks[:limit]


def _seed_orpha_map() -> dict[str, str]:
    from services.seed_loader import load_seed_diseases

    return {
        s["canonical_name"]: normalize_orpha_code(s.get("orpha_code", ""))
        for s in load_seed_diseases()
    }


def _seed_for_orpha(orpha_code: str) -> str:
    code = normalize_orpha_code(orpha_code)
    for name, oc in _seed_orpha_map().items():
        if oc == code:
            return name
    return ""


def _hit_to_graph_chunk(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": hit.get("text", ""),
        "chunk_id": hit.get("chunk_id", ""),
        "disease_name": hit.get("disease_name", ""),
        "source": hit.get("source", "qdrant"),
        "title": hit.get("title", ""),
        "score": hit.get("score"),
        "trust_tier": hit.get("trust_tier", 2),
        "doc_type": hit.get("doc_type", ""),
        "orpha_codes": hit.get("orpha_codes", []),
        "retrieval_path": "graph",
    }


_GENE_PATTERN = re.compile(
    r"\b(?:share[s]?|sharing|associated with)\s+(?:the\s+)?([A-Z0-9]{2,10})\s+gene\b",
    re.I,
)


def answer_relationship_query(
    query: str,
    disease_orpha: str,
    *,
    hops: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Detect relationship intent, traverse graph, return doc chunks + graph metadata.
    """
    if not get_settings().graph_retrieval_enabled:
        return [], {}

    with traced_retriever(
        "graph_retrieval",
        input_data={"orpha": disease_orpha, "query_len": len(query)},
    ) as meta:
        expanded = expand_from_disease(disease_orpha, hops=hops)
        meta["node_count"] = len(expanded.get("nodes", []))
        meta["edge_count"] = len(expanded.get("edges", []))

        gene_match = _GENE_PATTERN.search(query)
        if gene_match:
            gene = gene_match.group(1).upper()
            store = _get_store()
            gene_nodes = store.find_nodes_by_kind_label("gene", gene)
            related_orphas: set[str] = set()
            for gn in gene_nodes:
                neighbors = store.get_neighbors(gn["id"], rel_type="has_gene", direction="in")
                for nb in neighbors:
                    if nb.get("orpha_code"):
                        related_orphas.add(normalize_orpha_code(nb["orpha_code"]))
            if related_orphas:
                expanded["orpha_codes"] = sorted(related_orphas)
                meta["gene_query"] = gene

        chunks = fetch_docs_for_entities(
            query,
            orpha_codes=expanded.get("orpha_codes"),
            nct_ids=expanded.get("nct_ids"),
        )
        meta["chunk_count"] = len(chunks)
        return chunks, expanded
