#!/usr/bin/env python3
"""Smoke test ScraperAgent, ResearchAgent, and EvidenceVerificationAgent on seed diseases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agents.evidence_verification_agent import EvidenceVerificationAgent
from agents.research_agent import ResearchAgent
from agents.scraper_agent import ScraperAgent


def main() -> int:
    disease = "Fabry disease"
    query = "What is the latest enzyme replacement therapy research for Fabry disease?"

    base_state = {
        "query": query,
        "disease_name": disease,
        "query_route": "needs_literature_retrieval",
        "query_intent": "treatment therapy",
        "retrieved_chunks": [],
        "chunk_map": {},
    }

    scraper = ScraperAgent().run(dict(base_state))
    research = ResearchAgent().run({**base_state, **scraper})
    chunks = research.get("research_docs") or research.get("retrieved_chunks") or []

    qa = EvidenceVerificationAgent().run(
        {
            **research,
            "synthesis_output": f"Fabry disease ERT is documented [CHUNK:{chunks[0]['chunk_id']}]"
            if chunks
            else "No data.",
            "retrieved_chunks": chunks,
        }
    )

    report = {
        "disease": disease,
        "scraper": {
            "called": scraper.get("scraper_called"),
            "chunks": len(scraper.get("scraped_chunks") or []),
            "skipped": scraper.get("scraper_skipped"),
        },
        "research": {
            "skipped": research.get("research_skipped"),
            "qdrant": len(research.get("qdrant_sources") or []),
            "pubmed_live": len(research.get("pubmed_sources") or []),
            "connectors": len(research.get("connector_sources") or []),
            "total_docs": len(chunks),
        },
        "qa": {
            "hallucination_rate": qa.get("hallucination_rate"),
            "flags": qa.get("verification_flags") or [],
            "verified_len": len(qa.get("verified_output") or ""),
        },
    }
    print(json.dumps(report, indent=2))

    ok = (
        not scraper.get("scraper_skipped")
        and len(scraper.get("scraped_chunks") or []) > 0
        and not research.get("research_skipped")
        and len(chunks) > 0
        and qa.get("verified_output")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
