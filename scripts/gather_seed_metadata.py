"""
gather_seed_metadata.py
-----------------------
Fetch + normalize metadata from connectors and save DocumentEnvelopes to disk.

Phases:
  1 — Orphanet (seed + CSV)
  2 — ClinicalTrials.gov
  3 — PubMed (relevance-ranked, capped)
"""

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

PHASE_SOURCES = {1: "orphanet", 2: "clinicaltrials", 3: "pubmed"}


def _gather_orphanet(seed: dict):
    from connectors.base import ConnectorQuery
    from connectors.orphadata_bulk import OrphadataBulkConnector

    name = seed["canonical_name"]
    connector = OrphadataBulkConnector()
    return connector.run(ConnectorQuery(disease_name=name, max_results=1))


def _gather_trials(seed: dict, max_trials: int):
    from connectors.base import ConnectorQuery
    from connectors.clinicaltrials import ClinicalTrialsConnector

    name = seed["canonical_name"]
    connector = ClinicalTrialsConnector()
    return connector.run(
        ConnectorQuery(disease_name=name, max_results=max_trials, intent="")
    )


def _gather_pubmed(seed: dict, max_papers: int):
    from connectors.base import ConnectorQuery
    from connectors.pubmed import PubMedConnector

    name = seed["canonical_name"]
    connector = PubMedConnector()
    return connector.run(
        ConnectorQuery(
            disease_name=name,
            intent="treatment OR symptoms OR genetics OR diagnosis OR therapy",
            max_results=max_papers,
        )
    )


def gather_phase(
    phase: int,
    disease_filter: str | None,
    max_trials: int,
    max_papers: int,
) -> dict:
    from services.corpus_store import save_envelopes, write_report
    from services.seed_loader import get_seed_by_name, load_seed_diseases

    seeds = load_seed_diseases()
    if disease_filter:
        entry = get_seed_by_name(disease_filter)
        seeds = [entry] if entry else []

    source = PHASE_SOURCES[phase]
    report: dict = {
        "phase": phase,
        "source": source,
        "diseases": {},
        "total_envelopes": 0,
    }

    for seed in seeds:
        name = seed["canonical_name"]
        try:
            if phase == 1:
                envelopes = _gather_orphanet(seed)
            elif phase == 2:
                envelopes = _gather_trials(seed, max_trials)
            elif phase == 3:
                envelopes = _gather_pubmed(seed, max_papers)
            else:
                raise ValueError(f"Unsupported phase {phase}")

            path = save_envelopes(name, source, envelopes, phase=phase)
            report["diseases"][name] = {
                "envelope_count": len(envelopes),
                "path": str(path.as_posix()),
                "status": "ok",
            }
            report["total_envelopes"] += len(envelopes)
            logger.info("[gather phase %d] %s -> %d envelopes", phase, name, len(envelopes))
        except Exception as exc:
            logger.error("[gather phase %d] %s failed: %s", phase, name, exc)
            report["diseases"][name] = {
                "envelope_count": 0,
                "status": "error",
                "error": str(exc),
            }

    write_report("gather_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Gather seed corpus metadata to disk")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--disease", default=None, help="Single disease (optional)")
    parser.add_argument("--max-trials", type=int, default=100)
    parser.add_argument("--max-papers", type=int, default=250)
    args = parser.parse_args()

    report = gather_phase(args.phase, args.disease, args.max_trials, args.max_papers)
    logger.info(
        "Gather done. Total envelopes: %d. Report: data/validation/gather_report.json",
        report["total_envelopes"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
