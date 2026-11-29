"""Disease source URLs and on-disk corpus helpers for agent layer."""

from __future__ import annotations

from typing import Any

from services.corpus_store import load_envelopes
from services.disease_registry import is_featured_disease, orpha_for_disease
from services.entity_linker import link_disease
from services.seed_loader import canonicalize_seed_name, get_seed_by_name, is_seed_disease

CLINICALTRIALS_SEARCH = "https://clinicaltrials.gov/search?cond={query}"


def require_seed_disease(name: str) -> str | None:
    """Return canonical seed name or None if not in the 25-seed list."""
    if not name or not is_seed_disease(name):
        return None
    return canonicalize_seed_name(name)


def require_resolved_disease(state: dict[str, Any]) -> str | None:
    """Canonical disease name when pipeline resolved a catalog or featured disease."""
    name = (state.get("disease_name") or "").strip()
    if not name or state.get("match_method") in ("not_found", "clarification"):
        return None
    tier = state.get("catalog_tier") or "unknown"
    if tier in ("featured", "catalog"):
        return canonicalize_seed_name(name) if is_seed_disease(name) else name
    if state.get("match_method") not in ("not_found",):
        return name
    return None


def scrape_urls_for_disease(disease_name: str, *, max_urls: int = 3, orpha_code: str = "") -> list[str]:
    """Collect scrape targets: Orphanet + URLs from on-disk corpus envelopes."""
    canonical = require_seed_disease(disease_name) or disease_name.strip()
    if not canonical:
        return []

    urls: list[str] = []
    seen: set[str] = set()

    orpha = orpha_code or orpha_for_disease(canonical)
    seed = get_seed_by_name(canonical) or {}
    if not orpha:
        orpha = seed.get("orpha_code", "") or link_disease(canonical).get("orpha_code", "")
    if orpha:
        orpha_num = orpha.replace("ORPHA:", "")
        orphanet_url = (
            f"https://www.orpha.net/consor/cgi-bin/Disease_Search.php?lng=EN&data_id={orpha_num}"
        )
        urls.append(orphanet_url)
        seen.add(orphanet_url)

    if is_featured_disease(canonical):
        for source in ("orphanet", "clinicaltrials", "pubmed", "nord", "fda"):
            for envelope in load_envelopes(canonical, source):
                url = (envelope.url or "").strip()
                if url and url not in seen:
                    seen.add(url)
                    urls.append(url)
                if len(urls) >= max_urls:
                    return urls[:max_urls]

    if len(urls) < max_urls:
        ct_url = CLINICALTRIALS_SEARCH.format(query=canonical.replace(" ", "+"))
        if ct_url not in seen:
            urls.append(ct_url)

    return urls[:max_urls]


def corpus_fallback_chunks(disease_name: str, *, max_chunks: int = 3) -> list[dict]:
    """Build chunk dicts from local corpus when live scrape is empty (featured only)."""
    canonical = require_seed_disease(disease_name)
    if not canonical:
        return []

    chunks: list[dict] = []
    for source in ("orphanet", "clinicaltrials", "pubmed"):
        for envelope in load_envelopes(canonical, source):
            chunk_id = envelope.chunk_id()
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": envelope.text,
                    "disease_name": canonical,
                    "source": source,
                    "source_id": envelope.source_id,
                    "title": envelope.title,
                    "url": envelope.url,
                    "trust_tier": envelope.trust_tier,
                    "doc_type": envelope.doc_type,
                    "score": 0.0,
                    "retrieval_path": "corpus_fallback",
                }
            )
            if len(chunks) >= max_chunks:
                return chunks
    return chunks
