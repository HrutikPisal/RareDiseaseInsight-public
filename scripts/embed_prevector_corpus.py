"""
embed_prevector_corpus.py
-------------------------
Batch-embed prevector chunks from disk and upsert into Qdrant Cloud.

Usage:
  python -m scripts.embed_prevector_corpus --disease "Wilson disease"
  python -m scripts.embed_prevector_corpus
  python -m scripts.embed_prevector_corpus --only-missing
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

REPORT_PATH = Path("data") / "validation" / "embed_report.json"


def embed_all(
    disease_filter: str | None,
    *,
    force_reembed: bool = False,
    batch_size: int = 64,
    only_missing: bool = False,
) -> dict:
    from db.qdrant_client import QdrantStore
    from pipelines.ingestion_pipeline import IngestionPipeline
    from services.corpus_store import load_prevector_chunks, prevector_chunks_path
    from services.seed_loader import get_seed_by_name, load_seed_diseases

    seeds = load_seed_diseases()
    if disease_filter:
        entry = get_seed_by_name(disease_filter)
        seeds = [entry] if entry else []

    pipeline = IngestionPipeline()
    store = QdrantStore()
    qdrant_before = store.count()

    report: dict = {
        "diseases": {},
        "total_upserted": 0,
        "total_prevector_chunks": 0,
        "skipped": [],
        "qdrant_points_before": qdrant_before,
        "qdrant_points_after": qdrant_before,
    }

    for seed in seeds:
        name = seed["canonical_name"]
        path = prevector_chunks_path(name)
        if not path.exists():
            report["diseases"][name] = {"status": "missing_prevector", "chunks_upserted": 0}
            logger.warning("[embed] %s — no prevector/chunks.jsonl", name)
            continue

        records = load_prevector_chunks(name)
        report["total_prevector_chunks"] += len(records)

        if only_missing and not force_reembed:
            chunk_ids = [r.get("chunk_id", "") for r in records if r.get("chunk_id")]
            existing = store.get_existing_chunk_ids(chunk_ids)
            if chunk_ids and len(existing) == len(chunk_ids):
                report["skipped"].append(name)
                logger.info("[embed] Skipping %s (already embedded)", name)
                continue

        try:
            count = pipeline.run_from_prevector(
                name,
                force_reembed=force_reembed,
                batch_size=batch_size,
            )
            report["diseases"][name] = {
                "status": "ok",
                "prevector_chunks": len(records),
                "chunks_upserted": count,
            }
            report["total_upserted"] += count
            logger.info("[embed] %s -> %d upserted (%d prevector)", name, count, len(records))
        except Exception as exc:
            logger.error("[embed] %s failed: %s", name, exc)
            report["diseases"][name] = {
                "status": "error",
                "prevector_chunks": len(records),
                "chunks_upserted": 0,
                "error": str(exc),
            }

    report["qdrant_points_after"] = store.count()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed prevector corpus into Qdrant")
    parser.add_argument("--disease", default=None, help="Single seed disease (optional)")
    parser.add_argument("--force-reembed", action="store_true", help="Re-embed even if hash exists")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding upsert batch size")
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip diseases whose chunk_ids are already in Qdrant",
    )
    args = parser.parse_args()

    report = embed_all(
        args.disease,
        force_reembed=args.force_reembed,
        batch_size=args.batch_size,
        only_missing=args.only_missing,
    )
    logger.info(
        "Embed done. Upserted: %d. Qdrant points: %d -> %d. Report: %s",
        report["total_upserted"],
        report["qdrant_points_before"],
        report["qdrant_points_after"],
        REPORT_PATH,
    )
    errors = [n for n, d in report["diseases"].items() if d.get("status") == "error"]
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
