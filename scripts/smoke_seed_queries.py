"""
smoke_seed_queries.py
---------------------
Prototype smoke tests for seed disease query path (no LLM if --no-llm).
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

REPORT_PATH = Path("data") / "validation" / "prototype_smoke.json"

SMOKE_QUERIES: dict[str, list[str]] = {
    "Fabry disease": [
        "What enzyme deficiency causes Fabry disease?",
        "Fabry disease treatment options",
        "Fabry disease symptoms",
    ],
    "Wilson disease": [
        "Wilson disease copper chelation treatment",
        "Wilson disease diagnosis",
        "Wilson disease neurological symptoms",
    ],
    "amyotrophic lateral sclerosis": [
        "ALS treatment riluzole",
        "ALS genetic causes",
        "amyotrophic lateral sclerosis clinical trials",
    ],
}


def run_smoke(*, use_llm: bool) -> dict:
    from services.orchestrator import run_pipeline

    report: dict = {"diseases": {}, "summary": {}}
    total = 0
    passed = 0

    for disease, queries in SMOKE_QUERIES.items():
        disease_results = []
        for query in queries:
            total += 1
            entry = {"query": query, "pass": False}
            try:
                if use_llm:
                    result = run_pipeline(query, disease_filter=disease)
                    entry.update(
                        {
                            "disease_name": result.get("disease_name"),
                            "status": result.get("status"),
                            "doc_count": result.get("doc_count", 0),
                            "has_answer": bool(result.get("answer")),
                            "qdrant_hits": len(result.get("qdrant_sources") or []),
                            "pubmed_hits": len(result.get("pubmed_sources") or []),
                        }
                    )
                    entry["pass"] = (
                        result.get("disease_name") == disease
                        and (result.get("doc_count") or 0) > 0
                        and bool(result.get("answer"))
                    )
                else:
                    from services.orchestrator import _parse_query, _retrieve, _route_query

                    state = {"query": query, "disease_filter": disease}
                    state = _route_query(state)
                    state = _parse_query(state)
                    state = _retrieve(state)
                    chroma = len(state.get("chroma_sources") or [])
                    qdrant = len(state.get("qdrant_sources") or [])
                    pubmed = len(state.get("pubmed_sources") or [])
                    entry.update(
                        {
                            "disease_name": state.get("disease_name"),
                            "chroma_hits": chroma,
                            "qdrant_hits": qdrant,
                            "pubmed_hits": pubmed,
                        }
                    )
                    entry["pass"] = (
                        state.get("disease_name") == disease
                        and (chroma + qdrant + pubmed) > 0
                    )
            except Exception as exc:
                entry["error"] = str(exc)

            if entry["pass"]:
                passed += 1
            disease_results.append(entry)
            logger.info(
                "[%s] %s -> %s",
                "PASS" if entry["pass"] else "FAIL",
                query[:50],
                entry.get("disease_name", "?"),
            )

        report["diseases"][disease] = disease_results

    report["summary"] = {
        "total_queries": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0,
        "use_llm": use_llm,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prototype smoke tests for seed diseases")
    parser.add_argument("--no-llm", action="store_true", help="Retrieval-only (faster)")
    args = parser.parse_args()

    report = run_smoke(use_llm=not args.no_llm)
    logger.info(
        "Smoke done: %d/%d passed. Report: %s",
        report["summary"]["passed"],
        report["summary"]["total_queries"],
        REPORT_PATH,
    )
    return 0 if report["summary"]["passed"] == report["summary"]["total_queries"] else 1


if __name__ == "__main__":
    sys.exit(main())
