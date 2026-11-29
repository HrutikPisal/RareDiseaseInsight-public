"""NORD (rarediseases.org) disease page connector — seed-scoped."""

from __future__ import annotations

import logging
import re
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity
from services.seed_loader import canonicalize_seed_name

logger = logging.getLogger(__name__)

NORD_BASE = "https://rarediseases.org"


class NordConnector(BaseConnector):
    source = "nord"
    trust_tier = 1
    doc_type = "registry_entry"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        disease = canonicalize_seed_name(query.disease_name)
        if not disease:
            return []
        limit = min(query.max_results, 2)
        pages: list[dict] = []
        slug = _slugify(disease)
        candidates = [
            f"{NORD_BASE}/rare-diseases/{slug}/",
            f"{NORD_BASE}/rare-diseases/{slug}",
        ]
        for url in candidates[:limit]:
            try:
                resp = requests.get(
                    url,
                    timeout=20,
                    headers={"User-Agent": "RareDiseaseInsight/1.0 (research; mailto:research@example.com)"},
                )
                if resp.status_code != 200:
                    continue
                if not _page_matches_disease(resp.text, disease):
                    logger.info("[NordConnector] Skip unrelated page %s", url)
                    continue
                pages.append({"url": url, "html": resp.text, "disease": disease})
                if len(pages) >= limit:
                    break
            except Exception as exc:
                logger.warning("[NordConnector] fetch %s failed: %s", url, exc)
        if not pages:
            search_url = f"{NORD_BASE}/?s={quote(disease)}"
            try:
                resp = requests.get(search_url, timeout=20)
                if resp.status_code == 200:
                    link = _first_result_link(resp.text, disease)
                    if link:
                        detail = requests.get(link, timeout=20)
                        if detail.status_code == 200 and _page_matches_disease(detail.text, disease):
                            pages.append({"url": link, "html": detail.text, "disease": disease})
            except Exception as exc:
                logger.warning("[NordConnector] search failed: %s", exc)
        return pages[:limit]

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        for record in raw_records:
            html = record.get("html") or ""
            disease = record.get("disease") or query.disease_name
            url = record.get("url") or NORD_BASE
            soup = BeautifulSoup(html, "lxml")
            title = (soup.find("h1") or soup.find("title"))
            title_text = title.get_text(strip=True) if title else disease
            body = soup.find("article") or soup.find("main") or soup.body
            text = body.get_text(separator="\n", strip=True) if body else soup.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)[:12000]
            if len(text) < 200:
                continue
            envelopes.append(
                DocumentEnvelope(
                    source="nord",
                    source_id=_slugify(disease),
                    url=url,
                    title=title_text,
                    abstract_or_summary=text[:2000],
                    text=text,
                    doc_type="registry_entry",
                    trust_tier=1,
                    disease_entities=[DiseaseEntity(name_raw=disease)],
                )
            )
        return envelopes


def _slugify(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"['']", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def _page_matches_disease(html: str, disease: str) -> bool:
    lower = html.lower()
    key = disease.lower()
    if key in lower:
        return True
    first_token = key.split()[0]
    return len(first_token) > 4 and first_token in lower


def _first_result_link(html: str, disease: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/rare-diseases/" not in href:
            continue
        label = a.get_text(strip=True).lower()
        if disease.lower() in label or label in disease.lower():
            if href.startswith("/"):
                return NORD_BASE + href
            return href
    return None
