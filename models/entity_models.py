"""Structured entity types for document envelope metadata."""

from __future__ import annotations

from pydantic import BaseModel


class DiseaseEntity(BaseModel):
    name_raw: str = ""
    orpha_code: str = ""
    mondo_id: str = ""
    umls_cui: str = ""
    mesh_id: str = ""


class DrugEntity(BaseModel):
    name: str = ""
    rxnorm_id: str = ""
    fda_orphan_status: bool = False


class StudyMetadata(BaseModel):
    study_type: str = ""
    sample_size: int | None = None
    publication_date: str | None = None
    journal: str = ""


class TrialMetadata(BaseModel):
    nct_id: str = ""
    phase: str = ""
    status: str = ""
    eligibility_summary: str = ""
    start_date: str | None = None
    completion_date: str | None = None
