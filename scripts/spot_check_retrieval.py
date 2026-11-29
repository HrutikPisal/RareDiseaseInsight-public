"""
spot_check_retrieval.py
-----------------------
Run retrieval spot-checks for seed diseases and write validation report.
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPORT_PATH = Path("data") / "validation" / "retrieval_spot_check.json"

SPOT_CHECK_QUERIES: dict[str, list[str]] = {
    "Fabry disease": [
        "What enzyme deficiency causes Fabry disease?",
        "Fabry disease treatment options",
        "Fabry disease symptoms and diagnosis",
        "enzyme replacement therapy Fabry",
        "Fabry disease genetic inheritance",
        "Fabry disease clinical trials",
        "Fabry disease neuropathic pain management",
        "Fabry disease renal complications",
        "Fabry disease cardiovascular involvement",
        "Anderson-Fabry disease prognosis",
    ],
    "Wilson disease": [
        "Wilson disease copper metabolism",
        "Wilson disease treatment chelation",
        "Wilson disease liver transplantation criteria",
        "Wilson disease neurological symptoms",
        "Wilson disease diagnosis testing",
        "Wilson disease genetic mutations ATP7B",
        "Wilson disease zinc therapy",
        "Wilson disease Kayser-Fleischer rings",
        "Wilson disease clinical trials",
        "Wilson disease hepatic presentation",
    ],
    "amyotrophic lateral sclerosis": [
        "ALS motor neuron degeneration mechanism",
        "ALS treatment riluzole edaravone",
        "ALS genetic causes SOD1 C9orf72",
        "ALS diagnosis El Escorial criteria",
        "ALS respiratory support ventilation",
        "ALS clinical trials recruiting",
        "ALS prognosis life expectancy",
        "ALS bulbar vs limb onset",
        "ALS multidisciplinary care",
        "amyotrophic lateral sclerosis biomarkers",
    ],
}


def run_spot_checks(diseases: list[str] | None = None) -> dict:
    from services.qdrant_retrieval import retrieve_literature

    target_diseases = diseases or list(SPOT_CHECK_QUERIES.keys())
    report: dict = {"diseases": {}, "summary": {}}

    total_queries = 0
    queries_with_hits = 0
    total_hits = 0

    for disease in target_diseases:
        queries = SPOT_CHECK_QUERIES.get(disease, [])
        disease_results: list[dict] = []
        for query in queries:
            hits = retrieve_literature(query, disease, limit=8)
            total_queries += 1
            if hits:
                queries_with_hits += 1
                total_hits += len(hits)
            disease_results.append(
                {
                    "query": query,
                    "hit_count": len(hits),
                    "top_score": hits[0].get("score") if hits else None,
                    "top_sources": list({h.get("source", "") for h in hits[:3]}),
                    "top_titles": [h.get("title", "")[:120] for h in hits[:3]],
                }
            )
        disease_hits = sum(r["hit_count"] for r in disease_results)
        report["diseases"][disease] = {
            "query_count": len(queries),
            "queries_with_hits": sum(1 for r in disease_results if r["hit_count"] > 0),
            "total_hits": disease_hits,
            "results": disease_results,
        }
        logger.info(
            "[spot_check] %s: %d/%d queries returned hits (%d total hits)",
            disease,
            report["diseases"][disease]["queries_with_hits"],
            len(queries),
            disease_hits,
        )

    report["summary"] = {
        "diseases_checked": len(target_diseases),
        "total_queries": total_queries,
        "queries_with_hits": queries_with_hits,
        "hit_rate": round(queries_with_hits / total_queries, 3) if total_queries else 0,
        "avg_hits_per_query": round(total_hits / total_queries, 2) if total_queries else 0,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval spot-check for seed diseases")
    parser.add_argument(
        "--disease",
        action="append",
        default=None,
        help="Disease to check (repeatable; default Fabry, Wilson, ALS)",
    )
    args = parser.parse_args()

    report = run_spot_checks(args.disease)
    logger.info(
        "Spot check done. Hit rate: %s. Report: %s",
        report["summary"].get("hit_rate"),
        REPORT_PATH,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
