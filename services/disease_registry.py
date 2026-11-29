"""Orphanet-scale disease catalog (Postgres + JSON cache fallback)."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from services.ontology_lookup import normalize_orpha_code
from services.query_normalize import normalize_user_query
from services.seed_loader import get_seed_by_name, is_seed_disease, load_seed_diseases

logger = logging.getLogger(__name__)

CACHE_PATH = Path("data") / "orphanet" / "registry_cache.json"
CatalogTier = str  # featured | catalog | unknown


def _parse_synonyms(raw: str) -> list[str]:
    if not raw or not str(raw).strip():
        return []
    parts = re.split(r"[|;]", str(raw))
    return [p.strip() for p in parts if p.strip()]


@lru_cache(maxsize=1)
def _load_cache_rows() -> list[dict[str, Any]]:
    if not CACHE_PATH.exists():
        return []
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return list(data.get("diseases") or [])
    except Exception as exc:
        logger.warning("[disease_registry] cache load failed: %s", exc)
        return []


def _store() -> Any | None:
    try:
        from db.postgres_client import PostgresStore

        store = PostgresStore()
        if not store.ping():
            return None
        return store
    except Exception:
        return None


def registry_count() -> int:
    store = _store()
    if store:
        n = store.count_registry_diseases()
        if n > 0:
            return n
    return len(_load_cache_rows())


def is_featured_disease(name: str) -> bool:
    return is_seed_disease(name)


def is_catalog_disease(name: str) -> bool:
    if is_seed_disease(name):
        return True
    hit = match_registry_disease(name)
    return hit is not None


def match_registry_disease(text: str) -> dict[str, Any] | None:
    """Longest label/synonym substring match in normalized query text."""
    q = normalize_user_query(text).lower()
    if not q:
        return None

    store = _store()
    if store and store.count_registry_diseases() > 0:
        # Exact name first
        for token in _candidate_names_from_query(q):
            row = store.get_registry_by_name(token)
            if row:
                return row

    best_len = 0
    best: dict[str, Any] | None = None
    rows = _load_cache_rows()
    if store and store.count_registry_diseases() > 0:
        # Substring scan on cache file if present; else seeds only for perf
        rows = rows or [
            {
                "canonical_name": s["canonical_name"],
                "orpha_code": s.get("orpha_code", ""),
                "synonyms": list(s.get("synonyms") or []),
                "is_featured": True,
            }
            for s in load_seed_diseases()
        ]

    for row in rows:
        names = [row["canonical_name"], *(row.get("synonyms") or [])]
        for alias in names:
            alias = str(alias).strip()
            if not alias:
                continue
            al = alias.lower()
            if al in q and len(alias) > best_len:
                best_len = len(alias)
                best = row
    return best


def _candidate_names_from_query(q: str) -> list[str]:
    return [q]


def resolve_registry_hit(name_or_query: str) -> dict[str, Any] | None:
    key = normalize_user_query(name_or_query)
    if not key:
        return None
    store = _store()
    if store:
        row = store.get_registry_by_name(key)
        if row:
            return row
    seed = get_seed_by_name(key)
    if seed:
        return {
            "orpha_code": seed.get("orpha_code", ""),
            "canonical_name": seed["canonical_name"],
            "synonyms": list(seed.get("synonyms") or []),
            "category": seed.get("category", ""),
            "is_featured": True,
        }
    return match_registry_disease(key)


def catalog_tier_for(name: str, *, orpha_code: str = "") -> CatalogTier:
    if is_seed_disease(name) or get_seed_by_name(name):
        return "featured"
    if orpha_code or resolve_registry_hit(name):
        return "catalog"
    return "unknown"


def search_diseases(
    query: str,
    *,
    limit: int = 20,
    offset: int = 0,
    featured_only: bool = False,
) -> list[dict[str, Any]]:
    q = normalize_user_query(query)
    store = _store()
    if store and store.count_registry_diseases() > 0:
        if not q and featured_only:
            return store.search_registry_diseases("", limit=limit, offset=offset, featured_only=True)
        if q:
            return store.search_registry_diseases(q, limit=limit, offset=offset, featured_only=featured_only)

    rows = _load_cache_rows()
    if featured_only:
        rows = [r for r in rows if r.get("is_featured")]
    if q:
        ql = q.lower()
        rows = [
            r
            for r in rows
            if ql in r.get("canonical_name", "").lower()
            or any(ql in str(s).lower() for s in r.get("synonyms") or [])
        ]
    rows.sort(key=lambda r: (not r.get("is_featured"), len(r.get("canonical_name", ""))))
    return rows[offset : offset + limit]


def orpha_for_disease(name: str) -> str:
    row = resolve_registry_hit(name)
    if row and row.get("orpha_code"):
        return normalize_orpha_code(row["orpha_code"])
    seed = get_seed_by_name(name)
    if seed and seed.get("orpha_code"):
        return normalize_orpha_code(seed["orpha_code"])
    return ""
