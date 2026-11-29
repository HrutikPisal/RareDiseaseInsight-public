"""Load curated seed disease list for corpus backfill."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from services.query_normalize import normalize_user_query

SEED_PATH = Path("data") / "seed_diseases.json"


@lru_cache(maxsize=1)
def load_seed_diseases() -> list[dict[str, Any]]:
    if not SEED_PATH.exists():
        return []
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    return list(data.get("diseases", []))


def get_seed_by_name(name: str) -> dict[str, Any] | None:
    key = name.strip().lower()
    for entry in load_seed_diseases():
        if entry.get("canonical_name", "").lower() == key:
            return entry
        for syn in entry.get("synonyms", []):
            if str(syn).lower() == key:
                return entry
    return None


def is_seed_disease(name: str) -> bool:
    return get_seed_by_name(name) is not None


def canonicalize_seed_name(name: str) -> str:
    """Map a resolved name or synonym to the seed canonical_name (case/spelling)."""
    if not name or not name.strip():
        return name
    seed = get_seed_by_name(name)
    if seed:
        return str(seed.get("canonical_name", name))

    nl = name.strip().lower()
    best: str | None = None
    best_len = 0
    for entry in load_seed_diseases():
        canonical = str(entry.get("canonical_name", "")).strip()
        if not canonical:
            continue
        cl = canonical.lower()
        if cl in nl or nl in cl:
            if len(cl) > best_len:
                best_len = len(cl)
                best = canonical
    return best if best else name


def match_seed_in_query(query: str) -> str | None:
    """
    Return canonical seed disease name if query text mentions a seed disease or synonym.
    Prefers the longest matching alias to avoid partial matches (e.g. pemphigus vulgaris vs pemphigus).
    """
    q = normalize_user_query(query).lower()
    if not q:
        return None

    best_len = 0
    best_canonical: str | None = None

    for entry in load_seed_diseases():
        canonical = str(entry.get("canonical_name", "")).strip()
        if not canonical:
            continue
        aliases = [canonical, *(str(s) for s in entry.get("synonyms", []))]
        for alias in aliases:
            alias = alias.strip()
            if not alias:
                continue
            if alias.lower() in q and len(alias) > best_len:
                best_len = len(alias)
                best_canonical = canonical

    return best_canonical


_DISPLAY_BLOCKLIST = frozenset({"wnd"})


def normalize_synonym_list(raw: str | list[str] | None) -> list[str]:
    """Case-insensitive dedupe while preserving first-seen casing."""
    if not raw:
        return []
    items: list[str] = []
    if isinstance(raw, str):
        normalized = raw.replace("|", ",").replace(";", ",")
        for part in normalized.split(","):
            t = part.strip()
            if t:
                items.append(t)
    else:
        for part in raw:
            t = str(part).strip()
            if t:
                items.append(t)
    seen: set[str] = set()
    out: list[str] = []
    for label in items:
        key = label.lower()
        if key not in seen:
            seen.add(key)
            out.append(label)
    return out


def merge_seed_display_synonyms(
    canonical_name: str,
    chroma_raw: str,
    *,
    user_query: str = "",
) -> str:
    """Prefer seed JSON aliases; append unique Chroma aliases; filter display typos."""
    merged: list[str] = []
    seed = get_seed_by_name(canonical_name)
    canonical_label = ""
    if seed:
        canonical_label = str(seed.get("canonical_name", canonical_name))
        merged.extend(str(s) for s in seed.get("synonyms", []))
    elif canonical_name:
        canonical_label = canonical_name

    existing = {m.lower() for m in merged}
    for alias in normalize_synonym_list(chroma_raw):
        if alias.lower() not in existing:
            existing.add(alias.lower())
            merged.append(alias)

    q_compact = user_query.lower().replace(" ", "")
    filtered: list[str] = []
    for label in merged:
        low = label.lower()
        if low in _DISPLAY_BLOCKLIST and low not in q_compact:
            continue
        filtered.append(label)
    deduped = normalize_synonym_list(filtered)
    canon_key = canonical_label.lower()
    display = [label for label in deduped if label.lower() != canon_key]
    return ", ".join(display[:14])


def get_seed_by_orpha(orpha_code: str) -> dict[str, Any] | None:
    code = orpha_code.strip().upper()
    if not code.startswith("ORPHA:"):
        code = f"ORPHA:{code.replace('ORPHA:', '')}"
    for entry in load_seed_diseases():
        if entry.get("orpha_code", "").upper() == code:
            return entry
    return None
