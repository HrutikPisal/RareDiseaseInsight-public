"""Resolve disease mentions to ORPHA codes using seed list + CSV synonyms."""

from __future__ import annotations

from models.entity_models import DiseaseEntity
from services.entity_linker import link_disease_entity
from services.ontology_lookup import lookup_orpha
from services.seed_loader import get_seed_by_name


def normalize_disease(name: str, mesh_id: str = "") -> DiseaseEntity:
    """Map a disease string to a DiseaseEntity using seed list, then CSV."""
    from tools.disease_store import get_disease_from_csv

    raw = name.strip()
    if not raw:
        return DiseaseEntity()

    seed = get_seed_by_name(raw)
    if seed:
        orpha = seed.get("orpha_code", "")
        crosswalk = lookup_orpha(orpha) if orpha else {}
        return DiseaseEntity(
            name_raw=raw,
            orpha_code=orpha,
            mondo_id=crosswalk.get("mondo_id", ""),
            umls_cui=crosswalk.get("umls_cui", ""),
            mesh_id=mesh_id,
        )

    csv_row = get_disease_from_csv(raw)
    if csv_row:
        seed2 = get_seed_by_name(csv_row["disease_name"])
        orpha = seed2.get("orpha_code", "") if seed2 else ""
        crosswalk = lookup_orpha(orpha) if orpha else {}
        return DiseaseEntity(
            name_raw=csv_row["disease_name"],
            orpha_code=orpha,
            mondo_id=crosswalk.get("mondo_id", ""),
            umls_cui=crosswalk.get("umls_cui", ""),
            mesh_id=mesh_id,
        )

    return DiseaseEntity(name_raw=raw, mesh_id=mesh_id)


def normalize_diseases(names: list[str], mesh_ids: list[str] | None = None) -> list[DiseaseEntity]:
    mesh_ids = mesh_ids or []
    seen: set[str] = set()
    out: list[DiseaseEntity] = []
    for i, name in enumerate(names):
        mesh = mesh_ids[i] if i < len(mesh_ids) else ""
        entity = normalize_disease(name, mesh_id=mesh)
        key = entity.orpha_code or entity.name_raw.lower()
        if key and key not in seen:
            seen.add(key)
            out.append(entity)
    return out
