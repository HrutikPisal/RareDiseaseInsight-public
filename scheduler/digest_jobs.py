"""
digest_jobs.py
--------------
Scheduled digest service — re-runs query pipeline and diffs results.
Not an agent; reuses Retrieval + Synthesis on a cron schedule.
"""

from __future__ import annotations

import hashlib
import logging
import re

from db.redis_client import RedisStore
from services.orchestrator import run_pipeline

logger = logging.getLogger(__name__)


def _digest_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _keyword_diff(previous: str, current: str, *, max_items: int = 8) -> list[str]:
    """Simple keyword diff for digest highlights."""
    stop = frozenset(
        "the a an and or for with from that this are was were is has have been".split()
    )

    def tokens(text: str) -> set[str]:
        return {
            w
            for w in re.findall(r"[a-z]{5,}", text.lower())
            if w not in stop
        }

    prev = tokens(previous)
    curr = tokens(current)
    new_words = sorted(curr - prev)[:max_items]
    if not new_words:
        return []
    return [f"New topics since last digest: {', '.join(new_words)}"]


def run_weekly_digest(disease_name: str) -> dict:
    """Generate a research digest for a disease and store in Redis."""
    query = f"Recent research and treatment advances for {disease_name}"
    result = run_pipeline(query=query, disease_filter=disease_name)

    digest_text = result.get("answer", "")
    store = RedisStore()
    previous = store.get_digest(disease_name) or {}
    previous_text = previous.get("digest") or ""
    new_since_last = _keyword_diff(previous_text, digest_text) if previous_text else []

    store.store_digest(
        disease_name,
        {
            "digest": digest_text,
            "doc_count": result.get("doc_count", 0),
            "query_route": result.get("query_route", ""),
            "digest_hash": _digest_hash(digest_text),
            "previous_hash": previous.get("digest_hash"),
            "new_since_last": new_since_last,
        },
    )

    logger.info(
        "[digest_jobs] Saved digest for %s (%d sources, route=%s, highlights=%d)",
        disease_name,
        result.get("doc_count", 0),
        result.get("query_route", ""),
        len(new_since_last),
    )
    return result


def run_all_watchlist_digests() -> int:
    """Run digests for all watchlisted diseases."""
    diseases = RedisStore().get_all_watchlisted_diseases()
    count = 0
    for disease in diseases:
        try:
            run_weekly_digest(disease)
            count += 1
        except Exception as exc:
            logger.error("[digest_jobs] Failed for %s: %s", disease, exc)
    return count
