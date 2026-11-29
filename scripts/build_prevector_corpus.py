"""
build_prevector_corpus.py
-------------------------
Read gathered envelopes from disk, chunk + dedup, write pre-vector records (no embed).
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

DEFAULT_SOURCES = ["orphanet", "clinicaltrials", "pubmed"]


def build_for_disease(disease_name: str, sources: list[str]) -> dict:
    from pipelines.prevector_pipeline import build_prevector_for_disease
    from services.corpus_store import load_envelopes, save_prevector_chunks, write_report

    envelope_sets = []
    source_counts: dict[str, int] = {}
    for source in sources:
        envelopes = load_envelopes(disease_name, source)
        if envelopes:
            envelope_sets.append((source, envelopes))
            source_counts[source] = len(envelopes)

    chunks = build_prevector_for_disease(disease_name, envelope_sets)
    path = save_prevector_chunks(disease_name, chunks) if chunks else None

    return {
        "disease_name": disease_name,
        "sources_loaded": source_counts,
        "chunk_count": len(chunks),
        "path": str(path.as_posix()) if path else "",
        "status": "ok" if chunks else "empty",
    }


def _has_prevector(disease_name: str) -> bool:
    from services.corpus_store import prevector_chunks_path

    path = prevector_chunks_path(disease_name)
    if not path.exists():
        return False
    return any(line.strip() for line in path.read_text(encoding="utf-8").splitlines())


def build_all(
    disease_filter: str | None,
    sources: list[str],
    *,
    only_missing: bool = False,
) -> dict:
    from services.corpus_store import write_report
    from services.seed_loader import get_seed_by_name, load_seed_diseases

    seeds = load_seed_diseases()
    if disease_filter:
        entry = get_seed_by_name(disease_filter)
        seeds = [entry] if entry else []

    report: dict = {"diseases": {}, "total_chunks": 0, "skipped": []}

    for seed in seeds:
        name = seed["canonical_name"]
        if only_missing and _has_prevector(name):
            report["skipped"].append(name)
            logger.info("[prevector] Skipping %s (already built)", name)
            continue
        try:
            result = build_for_disease(name, sources)
            report["diseases"][name] = result
            report["total_chunks"] += result["chunk_count"]
            logger.info(
                "[prevector] %s -> %d chunks (sources: %s)",
                name,
                result["chunk_count"],
                result["sources_loaded"],
            )
        except Exception as exc:
            logger.error("[prevector] %s failed: %s", name, exc)
            report["diseases"][name] = {"status": "error", "error": str(exc)}

    write_report("prevector_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build pre-vector chunk corpus from gathered metadata")
    parser.add_argument("--disease", default=None, help="Single disease (optional; default all seed)")
    parser.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help="Comma-separated sources to include",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Build prevector only for seed diseases without an existing chunks.jsonl",
    )
    args = parser.parse_args()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    report = build_all(args.disease, sources, only_missing=args.only_missing)
    skipped = len(report.get("skipped", []))
    logger.info(
        "Prevector build done. Built chunks: %d. Skipped: %d. Report: data/validation/prevector_report.json",
        report["total_chunks"],
        skipped,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
