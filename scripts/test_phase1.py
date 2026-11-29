"""
test_phase1.py
--------------
Phase I integration test: Chroma + live PubMed + JSON metadata export.

Usage:
  python -m scripts.test_phase1
  python -m scripts.test_phase1 --disease "Wilson Disease" --no-llm
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def test_pubmed_fetch(disease: str) -> tuple[int, Path | None]:
    from services.pubmed_live import fetch_live_pubmed

    chunks, json_path = fetch_live_pubmed(
        disease_name=disease,
        query=f"What are treatments for {disease}?",
        query_intent="treatment therapy drug",
        max_results=5,
    )
    logger.info("PubMed: %d articles, metadata=%s", len(chunks), json_path)
    return len(chunks), json_path


def test_chroma(disease: str) -> int:
    from tools.disease_store import search_diseases

    matches = search_diseases(disease, k=1)
    logger.info("Chroma: %d matches for '%s'", len(matches), disease)
    if matches:
        logger.info("  -> %s", matches[0].get("disease_name"))
    return len(matches)


def test_pipeline(disease: str, question: str, skip_llm: bool) -> bool:
    if skip_llm:
        from services.orchestrator import _parse_query, _retrieve, _route_query

        state = {"query": question, "disease_filter": disease}
        state = _route_query(state)
        state = _parse_query(state)
        state = _retrieve(state)
        chroma = len(state.get("chroma_sources", []))
        pubmed = len(state.get("pubmed_sources", []))
        json_path = state.get("pubmed_metadata_path")
        ok = chroma > 0 and pubmed > 0 and bool(json_path)
        logger.info(
            "Retrieve-only: chroma=%d pubmed=%d json=%s pass=%s",
            chroma,
            pubmed,
            json_path,
            ok,
        )
        return ok

    from services.orchestrator import run_pipeline

    result = run_pipeline(query=question, disease_filter=disease)
    chroma = len(result.get("chroma_sources", []))
    pubmed = len(result.get("pubmed_sources", []))
    json_path = result.get("pubmed_metadata_path")
    has_answer = bool(result.get("answer"))
    ok = chroma > 0 and pubmed > 0 and bool(json_path) and has_answer
    logger.info(
        "Full pipeline: chroma=%d pubmed=%d json=%s llm=%s status=%s pass=%s",
        chroma,
        pubmed,
        json_path,
        result.get("llm_provider"),
        result.get("status"),
        ok,
    )
    if has_answer:
        logger.info("Answer preview: %s...", result["answer"][:200])
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase I integration test")
    parser.add_argument("--disease", default="Wilson Disease")
    parser.add_argument(
        "--question",
        default="What are the latest treatments for Wilson Disease?",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM synthesis (test retrieval + PubMed JSON only)",
    )
    args = parser.parse_args()

    logger.info("=== Phase I Test: %s ===", args.disease)

    chroma_count = test_chroma(args.disease)
    pubmed_count, json_path = test_pubmed_fetch(args.disease)
    pipeline_ok = test_pipeline(args.disease, args.question, args.no_llm)

    passed = chroma_count > 0 and pubmed_count > 0 and json_path is not None and pipeline_ok
    logger.info(
        "=== Result: %s (chroma=%d pubmed=%d) ===",
        "PASS" if passed else "FAIL",
        chroma_count,
        pubmed_count,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
