"""
Pilot hybrid Qdrant collection setup (dense vectors; lexical RRF at query time).

Usage:
  set QDRANT_HYBRID_ENABLED=true
  python scripts/pilot_hybrid_qdrant.py --disease "Fabry disease" --query "treatment"
"""

from __future__ import annotations

import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Qdrant retrieval pilot")
    parser.add_argument("--disease", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    from config.settings import get_settings

    settings = get_settings()
    if not settings.qdrant_hybrid_enabled:
        logger.warning("Set QDRANT_HYBRID_ENABLED=true to use hybrid retrieval.")

    from services.qdrant_hybrid import retrieve_literature_hybrid

    hits = retrieve_literature_hybrid(
        args.query,
        args.disease,
        limit=args.limit,
    )
    print(f"Retrieved {len(hits)} chunks")
    for hit in hits[:5]:
        print("-", hit.get("chunk_id"), hit.get("score"), (hit.get("title") or "")[:60])


if __name__ == "__main__":
    main()
