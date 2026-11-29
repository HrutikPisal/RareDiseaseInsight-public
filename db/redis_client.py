"""
Redis client for HTML cache, watchlists, and digest storage.
"""

import json
import logging
import time
from typing import Any

import redis

from config.settings import get_settings

logger = logging.getLogger(__name__)

HTML_CACHE_PREFIX = "html_cache:"
WATCHLIST_PREFIX = "watchlist:"
DIGEST_PREFIX = "digest:"


class RedisStore:
    def __init__(self, client: redis.Redis | None = None):
        settings = get_settings()
        self.client = client or redis.from_url(settings.redis_url, decode_responses=True)
        self.default_html_ttl = settings.html_cache_ttl

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError as exc:
            logger.warning(f"Redis ping failed: {exc}")
            return False

    def queue_depth(self) -> int:
        try:
            return self.client.llen("celery")
        except redis.RedisError:
            return 0

    def cache_html(self, url: str, html: str, ttl_seconds: int | None = None) -> None:
        key = f"{HTML_CACHE_PREFIX}{url}"
        try:
            self.client.setex(key, ttl_seconds or self.default_html_ttl, html)
        except redis.RedisError as exc:
            logger.warning("Redis HTML cache write skipped: %s", exc)

    def get_cached_html(self, url: str) -> str | None:
        try:
            return self.client.get(f"{HTML_CACHE_PREFIX}{url}")
        except redis.RedisError as exc:
            logger.warning("Redis HTML cache read failed: %s", exc)
            return None

    def add_to_watchlist(self, disease_name: str, email: str) -> None:
        self.client.sadd(f"{WATCHLIST_PREFIX}{disease_name.lower()}", email)

    def get_watchlist_emails(self, disease_name: str) -> list[str]:
        return list(self.client.smembers(f"{WATCHLIST_PREFIX}{disease_name.lower()}"))

    def get_diseases_for_email(self, email: str) -> list[str]:
        diseases = []
        for key in self.client.scan_iter(f"{WATCHLIST_PREFIX}*"):
            if self.client.sismember(key, email):
                diseases.append(key.removeprefix(WATCHLIST_PREFIX))
        return diseases

    def get_all_watchlisted_diseases(self) -> list[str]:
        diseases = []
        for key in self.client.scan_iter(f"{WATCHLIST_PREFIX}*"):
            diseases.append(key.removeprefix(WATCHLIST_PREFIX))
        return diseases

    def list_watchlist_summary(self) -> list[dict[str, Any]]:
        """Return diseases on watchlist with subscriber counts."""
        summary: list[dict[str, Any]] = []
        for key in self.client.scan_iter(f"{WATCHLIST_PREFIX}*"):
            name = key.removeprefix(WATCHLIST_PREFIX)
            count = self.client.scard(key)
            summary.append({"name": name.title() if name.islower() else name, "subscriber_count": count})
        summary.sort(key=lambda x: x["name"].lower())
        return summary

    def store_digest(self, disease_name: str, digest: dict[str, Any]) -> None:
        payload = {"generated_at": int(time.time()), **digest}
        self.client.set(f"{DIGEST_PREFIX}{disease_name.lower()}", json.dumps(payload))

    def get_digest(self, disease_name: str) -> dict[str, Any] | None:
        raw = self.client.get(f"{DIGEST_PREFIX}{disease_name.lower()}")
        return json.loads(raw) if raw else None

    def cleanup_stale_cache(self) -> int:
        removed = 0
        for key in self.client.scan_iter(f"{HTML_CACHE_PREFIX}*"):
            if self.client.ttl(key) == -1:
                self.client.delete(key)
                removed += 1
        return removed
