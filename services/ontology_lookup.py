"""ORPHA → MONDO/UMLS lookup from static seed mappings with optional OLS API fallback."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

MAPPINGS_PATH = Path("data") / "ontology" / "orpha_mappings.json"
GENE_ASSOC_PATH = Path("data") / "ontology" / "seed_gene_associations.json"


@lru_cache(maxsize=1)
def _load_orpha_mappings() -> dict[str, dict[str, str]]:
    if not MAPPINGS_PATH.exists():
        return {}
    data = json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))
    return dict(data.get("mappings") or {})


@lru_cache(maxsize=1)
def _load_gene_associations() -> dict[str, list[str]]:
    if not GENE_ASSOC_PATH.exists():
        return {}
    data = json.loads(GENE_ASSOC_PATH.read_text(encoding="utf-8"))
    return dict(data.get("associations") or {})


def normalize_orpha_code(code: str) -> str:
    raw = (code or "").strip().upper()
    if not raw:
        return ""
    if raw.startswith("ORPHA:"):
        return raw
    digits = raw.replace("ORPHA", "").strip(": ")
    if digits.isdigit():
        return f"ORPHA:{digits}"
    return raw


def lookup_orpha(orpha_code: str) -> dict[str, str]:
    """Return mondo_id, umls_cui, label for an ORPHA code."""
    code = normalize_orpha_code(orpha_code)
    if not code:
        return {}

    static = _load_orpha_mappings().get(code, {})
    if static:
        return {
            "orpha_code": code,
            "mondo_id": static.get("mondo_id", ""),
            "umls_cui": static.get("umls_cui", ""),
            "label": static.get("label", ""),
        }

    ols = _lookup_ols(code)
    if ols:
        return ols
    return {"orpha_code": code}


def _lookup_ols(orpha_code: str) -> dict[str, str] | None:
    """Best-effort OLS cross-reference (network optional)."""
    try:
        import requests

        orpha_num = orpha_code.replace("ORPHA:", "")
        resp = requests.get(
            f"https://www.ebi.ac.uk/ols4/api/search",
            params={"q": orpha_num, "ontology": "ordo", "rows": 1},
            timeout=8,
        )
        if resp.status_code != 200:
            return None
        docs = resp.json().get("response", {}).get("docs") or []
        if not docs:
            return None
        doc = docs[0]
        label = doc.get("label", "")
        obo_id = doc.get("obo_id", orpha_code)
        return {
            "orpha_code": normalize_orpha_code(obo_id) or orpha_code,
            "mondo_id": "",
            "umls_cui": "",
            "label": label,
        }
    except Exception as exc:
        logger.debug("[ontology_lookup] OLS lookup failed for %s: %s", orpha_code, exc)
        return None


def genes_for_orpha(orpha_code: str) -> list[str]:
    code = normalize_orpha_code(orpha_code)
    return list(_load_gene_associations().get(code, []))
