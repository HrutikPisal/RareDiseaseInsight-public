#!/usr/bin/env python3
"""
Populate Postgres knowledge graph from seed diseases, gene associations, and clinical trials.

Usage:
  python -m scripts.build_disease_graph
  python -m scripts.build_disease_graph --ensure-schema
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from connectors.base import ConnectorQuery
from connectors.orphadata_bulk import OrphadataBulkConnector
from db.postgres_client import PostgresStore
from services.ontology_lookup import genes_for_orpha, lookup_orpha, normalize_orpha_code
from services.seed_loader import load_seed_diseases

logger = logging.getLogger(__name__)


def _disease_node_id(orpha_code: str) -> str:
    return f"disease:{normalize_orpha_code(orpha_code)}"


def _gene_node_id(symbol: str) -> str:
    return f"gene:{symbol.upper()}"


def _trial_node_id(nct_id: str) -> str:
    return f"trial:{nct_id.upper()}"


def build_graph(*, ensure_schema: bool = False) -> dict[str, int]:
    store = PostgresStore()
    if ensure_schema:
        store.ensure_schema()

    seeds = load_seed_diseases()
    orphanet = OrphadataBulkConnector()
    stats = {"disease_nodes": 0, "gene_nodes": 0, "trial_nodes": 0, "edges": 0}

    for i, seed in enumerate(seeds, start=1):
        name = seed["canonical_name"]
        orpha = normalize_orpha_code(seed.get("orpha_code", ""))
        crosswalk = lookup_orpha(orpha) if orpha else {}

        disease_id = _disease_node_id(orpha) if orpha else f"disease:{name.lower().replace(' ', '_')[:60]}"
        batch_nodes: list[dict] = [
            {
                "id": disease_id,
                "kind": "disease",
                "label": name,
                "orpha_code": orpha,
                "mondo_id": crosswalk.get("mondo_id", ""),
                "umls_cui": crosswalk.get("umls_cui", ""),
                "external_id": orpha.replace("ORPHA:", "") if orpha else "",
                "metadata": {"category": seed.get("category", "")},
            }
        ]
        batch_edges: list[dict] = []
        stats["disease_nodes"] += 1
        store.upsert_seed_disease(seed)

        seen_genes: set[str] = set()
        for gene in genes_for_orpha(orpha):
            gene_id = _gene_node_id(gene)
            if gene_id not in seen_genes:
                seen_genes.add(gene_id)
                batch_nodes.append(
                    {
                        "id": gene_id,
                        "kind": "gene",
                        "label": gene.upper(),
                        "external_id": gene.upper(),
                        "metadata": {},
                    }
                )
                stats["gene_nodes"] += 1
            batch_edges.append(
                {
                    "src_id": disease_id,
                    "dst_id": gene_id,
                    "rel_type": "has_gene",
                    "source": "seed_gene_associations",
                    "confidence": 1.0,
                    "metadata": {},
                }
            )
            stats["edges"] += 1

        try:
            envelopes = orphanet.run(ConnectorQuery(disease_name=name, max_results=1))
            for env in envelopes:
                for pheno in _extract_phenotypes(env.text):
                    pheno_id = f"phenotype:{pheno.lower().replace(' ', '_')[:50]}"
                    batch_nodes.append(
                        {
                            "id": pheno_id,
                            "kind": "phenotype",
                            "label": pheno,
                            "external_id": pheno,
                            "metadata": {"source": "orphanet_bulk"},
                        }
                    )
                    batch_edges.append(
                        {
                            "src_id": disease_id,
                            "dst_id": pheno_id,
                            "rel_type": "has_phenotype",
                            "source": "orphanet_bulk",
                            "confidence": 0.8,
                            "metadata": {},
                        }
                    )
                    stats["edges"] += 1
        except Exception as exc:
            logger.warning("[build_disease_graph] Orphanet bulk skip for %s: %s", name, exc)

        trials = store.get_trials_for_disease(name, limit=100)
        for trial in trials:
            nct = trial.get("nct_id", "")
            if not nct:
                continue
            trial_id = _trial_node_id(nct)
            batch_nodes.append(
                {
                    "id": trial_id,
                    "kind": "trial",
                    "label": trial.get("title") or nct,
                    "external_id": nct,
                    "metadata": {
                        "status": trial.get("status", ""),
                        "phase": trial.get("phase", ""),
                    },
                }
            )
            stats["trial_nodes"] += 1
            batch_edges.append(
                {
                    "src_id": trial_id,
                    "dst_id": disease_id,
                    "rel_type": "trial_for",
                    "source": "clinical_trials",
                    "confidence": 1.0,
                    "metadata": {"url": trial.get("url", "")},
                }
            )
            stats["edges"] += 1

        store.upsert_graph_batch(batch_nodes, batch_edges)
        logger.info(
            "[build_disease_graph] (%d/%d) %s — %d nodes, %d edges",
            i,
            len(seeds),
            name,
            len(batch_nodes),
            len(batch_edges),
        )

    logger.info(
        "[build_disease_graph] Done: %d diseases, %d genes, %d trials, %d edges",
        stats["disease_nodes"],
        stats["gene_nodes"],
        stats["trial_nodes"],
        stats["edges"],
    )
    return stats


def _extract_phenotypes(text: str) -> list[str]:
    """Heuristic phenotype extraction from Orphanet definition text."""
    keywords = [
        "neuropathy",
        "cardiomyopathy",
        "hepatomegaly",
        "splenomegaly",
        "ataxia",
        "seizures",
        "muscle weakness",
        "renal failure",
        "corneal opacity",
        "angiokeratoma",
    ]
    lower = text.lower()
    return [kw.title() for kw in keywords if kw in lower][:5]


def build_registry_orphanet_nodes(*, limit: int | None = None) -> dict[str, int]:
    """Minimal disease nodes from rare_disease_registry (ORPHA rows only)."""
    import json

    cache = _ROOT / "data" / "orphanet" / "registry_cache.json"
    store = PostgresStore()
    stats = {"disease_nodes": 0}
    rows: list[dict] = []
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8")).get("diseases") or []
    elif store.ping() and store.count_registry_diseases() > 0:
        rows = store.search_registry_diseases("", limit=limit or 10000, featured_only=False)
    nodes: list[dict] = []
    for row in rows:
        orpha = normalize_orpha_code(row.get("orpha_code") or "")
        if not orpha:
            continue
        nodes.append(
            {
                "id": _disease_node_id(orpha),
                "kind": "disease",
                "label": row["canonical_name"],
                "orpha_code": orpha,
                "mondo_id": lookup_orpha(orpha).get("mondo_id", ""),
                "umls_cui": lookup_orpha(orpha).get("umls_cui", ""),
                "external_id": orpha.replace("ORPHA:", ""),
                "metadata": {"source": "registry_batch"},
            }
        )
        if limit and len(nodes) >= limit:
            break
    if nodes:
        store.upsert_graph_batch(nodes, [])
        stats["disease_nodes"] = len(nodes)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build disease knowledge graph in Postgres")
    parser.add_argument(
        "--ensure-schema",
        action="store_true",
        help="Run db/schema.sql before building graph",
    )
    parser.add_argument(
        "--all-orphanet",
        action="store_true",
        help="Upsert minimal disease nodes from registry ORPHA rows",
    )
    parser.add_argument("--registry-limit", type=int, default=None)
    args = parser.parse_args()
    if args.all_orphanet:
        stats = build_registry_orphanet_nodes(limit=args.registry_limit)
    else:
        stats = build_graph(ensure_schema=args.ensure_schema)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
