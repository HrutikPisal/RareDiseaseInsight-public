"""
ingest_seed_corpus.py
---------------------
Phased backfill for curated seed diseases into Qdrant.

Phases:
  1 — Orphanet (seed + CSV)
  2 — ClinicalTrials.gov
  3 — PubMed (relevance, capped per disease)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPORT_PATH = Path("data") / "validation" / "ingest_report.json"


def _ingest_orphanet(pipeline, seed: dict) -> int:
    from connectors.base import ConnectorQuery
    from connectors.orphadata_bulk import OrphadataBulkConnector

    name = seed["canonical_name"]
    connector = OrphadataBulkConnector()
    envelopes = connector.run(ConnectorQuery(disease_name=name, max_results=1))
    return pipeline.run(envelopes=envelopes, disease_name=name, source="orphanet")


def _ingest_trials(pipeline, seed: dict, max_trials: int) -> int:
    from connectors.base import ConnectorQuery
    from connectors.clinicaltrials import ClinicalTrialsConnector

    name = seed["canonical_name"]
    connector = ClinicalTrialsConnector()
    envelopes = connector.run(
        ConnectorQuery(disease_name=name, max_results=max_trials, intent="")
    )
    return pipeline.run(envelopes=envelopes, disease_name=name, source="clinicaltrials")


def _ingest_pubmed(pipeline, seed: dict, max_papers: int) -> int:
    from connectors.base import ConnectorQuery
    from connectors.pubmed import PubMedConnector

    name = seed["canonical_name"]
    connector = PubMedConnector()
    envelopes = connector.run(
        ConnectorQuery(
            disease_name=name,
            intent="treatment OR symptoms OR genetics OR diagnosis OR therapy",
            max_results=max_papers,
        )
    )
    return pipeline.run(envelopes=envelopes, disease_name=name, source="pubmed")


def run_phase(phase: int, disease_filter: str | None, max_trials: int, max_papers: int) -> dict:
    from pipelines.ingestion_pipeline import IngestionPipeline
    from services.seed_loader import get_seed_by_name, load_seed_diseases

    seeds = load_seed_diseases()
    if disease_filter:
        entry = get_seed_by_name(disease_filter)
        seeds = [entry] if entry else []

    pipeline = IngestionPipeline()
    report: dict = {"phase": phase, "diseases": {}, "total_chunks": 0}

    for seed in seeds:
        name = seed["canonical_name"]
        try:
            if phase == 1:
                count = _ingest_orphanet(pipeline, seed)
            elif phase == 2:
                count = _ingest_trials(pipeline, seed, max_trials)
            elif phase == 3:
                count = _ingest_pubmed(pipeline, seed, max_papers)
            else:
                raise ValueError(f"Unsupported phase {phase} in this slice (use 1-3)")
            report["diseases"][name] = {"chunks_upserted": count, "status": "ok"}
            report["total_chunks"] += count
            logger.info("[phase %d] %s -> %d chunks", phase, name, count)
        except Exception as exc:
            logger.error("[phase %d] %s failed: %s", phase, name, exc)
            report["diseases"][name] = {"chunks_upserted": 0, "status": "error", "error": str(exc)}

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed corpus ingestion into Qdrant")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--disease", default=None, help="Single disease name (optional)")
    parser.add_argument("--max-trials", type=int, default=100)
    parser.add_argument("--max-papers", type=int, default=250)
    args = parser.parse_args()

    report = run_phase(args.phase, args.disease, args.max_trials, args.max_papers)
    logger.info("Done. Total chunks upserted: %d. Report: %s", report["total_chunks"], REPORT_PATH)
    return 0 if report["total_chunks"] >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
