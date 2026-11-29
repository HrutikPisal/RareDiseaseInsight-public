"""Backfill Postgres structured tables from on-disk seed list and corpus envelopes."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _envelope_to_document_dict(envelope_dict: dict) -> dict:
    ingested = envelope_dict.get("ingested_at")
    if ingested is not None and hasattr(ingested, "isoformat"):
        ingested = ingested.isoformat()
    return {
        "source": envelope_dict.get("source", ""),
        "source_id": envelope_dict.get("source_id", ""),
        "title": envelope_dict.get("title", ""),
        "content_hash": envelope_dict.get("content_hash", ""),
        "doc_type": envelope_dict.get("doc_type", ""),
        "trust_tier": envelope_dict.get("trust_tier"),
        "url": envelope_dict.get("url", ""),
        "ingested_at": ingested,
    }


def _envelope_to_trial_dict(envelope_dict: dict) -> dict:
    trial_meta = envelope_dict.get("trial_metadata") or {}
    nct_id = trial_meta.get("nct_id") or envelope_dict.get("source_id", "")
    url = envelope_dict.get("url") or envelope_dict.get("source_url", "")
    if nct_id and not url:
        url = f"https://clinicaltrials.gov/study/{nct_id}"
    return {
        "nct_id": nct_id,
        "title": envelope_dict.get("title", ""),
        "status": trial_meta.get("status", ""),
        "phase": trial_meta.get("phase", ""),
        "eligibility_summary": trial_meta.get("eligibility_summary", ""),
        "url": url,
        "start_date": trial_meta.get("start_date"),
        "completion_date": trial_meta.get("completion_date"),
    }


def backfill(*, ensure_schema: bool = True) -> dict:
    from db.postgres_client import PostgresStore
    from services.corpus_store import load_all_envelopes, load_envelopes
    from services.seed_loader import load_seed_diseases

    pg = PostgresStore()
    if not pg.ping():
        raise RuntimeError("Postgres unavailable — set POSTGRES_URL in .env")

    if ensure_schema:
        pg.ensure_schema()

    report: dict = {"diseases": {}, "totals": {}}
    total_trials = 0
    total_docs = 0

    seeds = load_seed_diseases()
    for seed in seeds:
        name = seed["canonical_name"]
        pg.upsert_seed_disease(seed)
        disease_report: dict = {"trials": 0, "documents": 0}

        for envelope in load_envelopes(name, "clinicaltrials"):
            data = envelope.model_dump(mode="json")
            pg.upsert_clinical_trial(name, _envelope_to_trial_dict(data))
            disease_report["trials"] += 1
            total_trials += 1

        for source, envelope in load_all_envelopes(name):
            data = envelope.model_dump(mode="json")
            pg.upsert_document(name, _envelope_to_document_dict(data))
            disease_report["documents"] += 1
            total_docs += 1

        report["diseases"][name] = disease_report
        logger.info(
            "[backfill] %s — %d trials, %d documents",
            name,
            disease_report["trials"],
            disease_report["documents"],
        )

    report["totals"] = {
        "seed_diseases": pg.count_seed_diseases(),
        "clinical_trials": pg.count_trials(),
        "documents": pg.count_documents(),
    }

    from services.corpus_store import write_report

    write_report("postgres_backfill_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill Postgres from local corpus")
    parser.add_argument("--no-schema", action="store_true", help="Skip DDL apply")
    args = parser.parse_args()

    try:
        report = backfill(ensure_schema=not args.no_schema)
        logger.info(
            "Backfill complete: %d seeds, %d trials, %d documents",
            report["totals"]["seed_diseases"],
            report["totals"]["clinical_trials"],
            report["totals"]["documents"],
        )
        return 0
    except Exception as exc:
        logger.error("Backfill failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
