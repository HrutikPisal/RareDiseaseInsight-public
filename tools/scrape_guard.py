"""Host allowlist for live scraping."""

from __future__ import annotations

from urllib.parse import urlparse

from config.settings import Settings, get_settings


def is_allowed_scrape_url(url: str, settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    allowed = settings.allowed_scrape_hosts
    return any(host == h or host.endswith(f".{h}") for h in allowed)
