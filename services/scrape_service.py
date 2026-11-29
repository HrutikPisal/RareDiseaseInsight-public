"""
scrape_service.py
-----------------
Deterministic web/API fetch utilities (service, not agent).

Structured API pulls use connectors/. Open-web search with judgment
belongs in RetrievalAgent, not here.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from db.redis_client import RedisStore
from tools.scraper_tool import can_fetch, scrape_page

logger = logging.getLogger(__name__)

HTML_ARCHIVE_ROOT = Path("data") / "html_archive"


def _content_hash(html: str) -> str:
    return hashlib.sha256(html.encode("utf-8")).hexdigest()


def fetch_static_page(url: str, *, use_cache: bool = True) -> str | None:
    """
    Fetch static HTML with Redis cache, local archive, and optional Postgres metadata.
    """
    redis = RedisStore()

    if use_cache:
        cached = redis.get_cached_html(url)
        if cached:
            logger.debug("[scrape_service] Redis cache hit: %s", url)
            return cached

    if not can_fetch(url):
        logger.warning("[scrape_service] robots.txt disallows: %s", url)
        return None

    try:
        html = scrape_page(url)
    except Exception as exc:
        logger.error("[scrape_service] Failed to fetch %s: %s", url, exc)
        return None

    if not html:
        return None

    content_hash = _content_hash(html)
    redis.cache_html(url, html)

    HTML_ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    archive_path = HTML_ARCHIVE_ROOT / f"{content_hash}.html"
    if not archive_path.exists():
        archive_path.write_text(html, encoding="utf-8")

    try:
        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        if pg.ping():
            pg.ensure_schema()
            pg.record_html_fetch(url, str(archive_path.as_posix()), content_hash)
    except Exception as exc:
        logger.debug("[scrape_service] Postgres html_fetches skip: %s", exc)

    return html
