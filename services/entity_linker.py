"""
entity_linker.py
----------------
ORPHA-first disease resolution from seed list + CSV synonyms, with MONDO/UMLS enrichment.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd

from models.entity_models import DiseaseEntity
from services.ontology_lookup import lookup_orpha, normalize_orpha_code
from services.seed_loader import get_seed_by_name

logger = logging.getLogger(__name__)

CLEAN_CSV = Path("data") / "rare_disease_dataset_clean.csv"
RAW_CSV = Path("data") / "rare_disease_dataset.csv"


@lru_cache(maxsize=1)
def _load_csv_index() -> dict[str, dict[str, str]]:
    path = CLEAN_CSV if CLEAN_CSV.exists() else RAW_CSV
    if not path.exists():
        logger.warning("[entity_linker] No disease CSV found at %s", path)
        return {}

    df = pd.read_csv(path)
    index: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        name = str(row.get("Disease Name", "") or "").strip()
        if not name:
            continue
        entry = {"canonical_name": name, "entity_id": ""}
        index[name.lower()] = entry
        synonyms_raw = "" if pd.isna(row.get("Synonyms")) else str(row["Synonyms"])
        for syn in synonyms_raw.split("|"):
            syn = syn.strip().lower()
            if syn and syn not in index:
                index[syn] = entry
    logger.info("[entity_linker] Loaded %d CSV name/synonym mappings", len(index))
    return index


def _enrich_from_orpha(orpha_code: str, canonical_name: str) -> dict[str, str]:
    code = normalize_orpha_code(orpha_code)
    crosswalk = lookup_orpha(code) if code else {}
    entity_id = code or f"internal:{canonical_name.lower().replace(' ', '_')[:80]}"
    return {
        "canonical_name": crosswalk.get("label") or canonical_name,
        "entity_id": entity_id,
        "orpha_code": code,
        "mondo_id": crosswalk.get("mondo_id", ""),
        "umls_cui": crosswalk.get("umls_cui", ""),
    }


def lookup_csv_disease(name: str) -> dict[str, str] | None:
    """Return canonical CSV entry for a name/synonym, or None if unknown."""
    if not name.strip():
        return None
    csv_entry = _load_csv_index().get(name.strip().lower())
    if not csv_entry:
        return None
    canonical = csv_entry["canonical_name"]
    seed = get_seed_by_name(canonical)
    if seed and seed.get("orpha_code"):
        return _enrich_from_orpha(seed["orpha_code"], seed.get("canonical_name", canonical))
    return {"canonical_name": canonical, "entity_id": f"internal:{canonical.lower().replace(' ', '_')[:80]}"}


def link_disease(name: str) -> dict[str, str]:
    """Return canonical name, ORPHA entity ID, and ontology crosswalk fields."""
    if not name.strip():
        return {
            "canonical_name": "",
            "entity_id": "",
            "orpha_code": "",
            "mondo_id": "",
            "umls_cui": "",
        }

    seed = get_seed_by_name(name)
    if seed and seed.get("orpha_code"):
        return _enrich_from_orpha(seed["orpha_code"], seed.get("canonical_name", name.strip()))

    csv_linked = lookup_csv_disease(name)
    if csv_linked:
        return csv_linked

    provisional = f"internal:{name.strip().lower().replace(' ', '_')[:80]}"
    return {
        "canonical_name": name.strip(),
        "entity_id": provisional,
        "orpha_code": "",
        "mondo_id": "",
        "umls_cui": "",
    }


def link_disease_entity(name: str) -> DiseaseEntity:
    """Return a DiseaseEntity with ORPHA/MONDO/UMLS populated when known."""
    linked = link_disease(name)
    return DiseaseEntity(
        name_raw=name.strip(),
        orpha_code=linked.get("orpha_code", ""),
        mondo_id=linked.get("mondo_id", ""),
        umls_cui=linked.get("umls_cui", ""),
    )


def link_entities(names: list[str]) -> list[str]:
    """Return deduplicated entity IDs (ORPHA codes preferred) for disease name strings."""
    seen: set[str] = set()
    result: list[str] = []
    for name in names:
        entity_id = link_disease(name).get("entity_id", "")
        if entity_id and entity_id not in seen:
            seen.add(entity_id)
            result.append(entity_id)
    return result
