"""
scraper_tool.py
---------------
Low-level scraping utilities used by ScraperAgent.

Handles:
  - Static HTML pages (requests + BeautifulSoup)
  - JavaScript-rendered pages (Playwright async)
  - Rate limiting: 1-2 req/s, rotating user-agents
  - robots.txt compliance check before scraping
"""

import logging
import random
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/119 Safari/537.36",
]

_robots_cache: dict[str, RobotFileParser] = {}


def _get_robots(base_url: str) -> RobotFileParser:
    """Fetch and cache robots.txt for a domain."""
    parsed = urlparse(base_url)
    domain = f"{parsed.scheme}://{parsed.netloc}"
    if domain not in _robots_cache:
        rp = RobotFileParser()
        rp.set_url(f"{domain}/robots.txt")
        try:
            rp.read()
        except Exception:
            pass  # if robots.txt unreachable, proceed cautiously
        _robots_cache[domain] = rp
    return _robots_cache[domain]


def can_fetch(url: str) -> bool:
    """Return True if robots.txt allows fetching this URL."""
    rp = _get_robots(url)
    return rp.can_fetch("*", url)


def scrape_page(url: str, sleep_seconds: float = 0.7) -> str:
    """
    Fetch static HTML page with requests.

    Args:
        url: target URL
        sleep_seconds: politeness delay after request

    Returns:
        Raw HTML string, or empty string on failure.
    """
    if not can_fetch(url):
        logger.warning(f"[scraper_tool] robots.txt disallows: {url}")
        return ""

    headers = {"User-Agent": random.choice(USER_AGENTS)}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        time.sleep(sleep_seconds)
        return resp.text
    except Exception as e:
        logger.error(f"[scraper_tool] Failed to scrape {url}: {e}")
        return ""


def parse_html(html: str, tag: str = "body") -> str:
    """Extract visible text from HTML using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")
    element = soup.find(tag) or soup
    return element.get_text(separator="\n", strip=True)


async def scrape_js_page(url: str) -> str:
    """
    Render a JavaScript-heavy page using Playwright (async).

    Args:
        url: target URL

    Returns:
        Full rendered HTML string.

    Usage:
        html = await scrape_js_page("https://rarediseases.org/...")
    """
    # TODO: from playwright.async_api import async_playwright
    # async with async_playwright() as p:
    #     browser = await p.chromium.launch(headless=True)
    #     page = await browser.new_page()
    #     await page.goto(url, wait_until="networkidle")
    #     html = await page.content()
    #     await browser.close()
    #     return html
    raise NotImplementedError("Install playwright: pip install playwright && playwright install chromium")
