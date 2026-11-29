"""
ScraperAgent — fetch and parse web pages for 25 seed diseases.

Uses scrape_service for live HTML + local corpus fallback when scrape is empty.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

from config.settings import get_settings
from observability.instrumentation import traced_span
from services.scrape_service import fetch_static_page
from services.seed_sources import (
    corpus_fallback_chunks,
    require_resolved_disease,
    scrape_urls_for_disease,
)
from observability.instrumentation import record_guardrail_event
from tools.scrape_guard import is_allowed_scrape_url
from tools.scraper_tool import parse_html

logger = logging.getLogger(__name__)


def _url_to_chunk_id(url: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"scrape_{digest}"


class ScraperAgent:
    """Seed-scoped web scraper agent — Orphanet / trial / corpus URLs."""

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        settings = get_settings()
        disease_name = state.get("disease_name", "") or state.get("query", "")
        canonical = require_resolved_disease(state)
        orpha_code = state.get("orpha_code") or ""

        if not settings.scraper_agent_enabled:
            logger.info("[ScraperAgent] Disabled via SCRAPER_AGENT_ENABLED")
            return {**state, "scraped_chunks": [], "scraper_skipped": True}

        if not canonical:
            logger.info("[ScraperAgent] Skipping — disease not resolved: %s", disease_name)
            return {**state, "scraped_chunks": [], "scraper_skipped": True}

        with traced_span(
            "scraper_agent",
            input_data={"disease_name": canonical},
        ) as meta:
            chunks: list[dict[str, Any]] = []
            urls = scrape_urls_for_disease(
                canonical,
                max_urls=settings.scraper_max_urls,
                orpha_code=orpha_code,
            )

            for url in urls:
                if not is_allowed_scrape_url(url, settings):
                    record_guardrail_event("scrape_host_blocked", url[:120])
                    logger.warning("[ScraperAgent] Blocked non-allowlisted URL: %s", url)
                    continue
                html = fetch_static_page(url, use_cache=True)
                if not html:
                    continue
                text = parse_html(html)
                text = re.sub(r"\n{3,}", "\n\n", text).strip()
                if len(text) < 120:
                    continue
                chunk_id = _url_to_chunk_id(url)
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text[:8000],
                        "disease_name": canonical,
                        "source": "web",
                        "source_id": url,
                        "title": canonical,
                        "url": url,
                        "trust_tier": 2,
                        "doc_type": "web",
                        "score": 0.0,
                        "retrieval_path": "scraper_live",
                    }
                )

            used_fallback = False
            if not chunks:
                chunks = corpus_fallback_chunks(canonical, max_chunks=settings.scraper_max_urls)
                used_fallback = bool(chunks)
                for c in chunks:
                    c["retrieval_path"] = "scraper_corpus_fallback"

            meta.update(
                {
                    "urls_attempted": len(urls),
                    "chunk_count": len(chunks),
                    "used_corpus_fallback": used_fallback,
                }
            )
            logger.info(
                "[ScraperAgent] %d chunks for '%s' (fallback=%s)",
                len(chunks),
                canonical,
                used_fallback,
            )

        scraped_html = [{"url": c.get("url", ""), "chars": len(c.get("text", ""))} for c in chunks]
        return {
            **state,
            "scraped_chunks": chunks,
            "scraped_html": scraped_html,
            "scraper_skipped": False,
            "scraper_called": True,
        }
