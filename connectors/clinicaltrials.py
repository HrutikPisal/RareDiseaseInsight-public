"""ClinicalTrials.gov connector — REST API v2."""

from __future__ import annotations

import logging
from datetime import date

import requests

from connectors.async_http import async_get_json
from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import TrialMetadata
from services.clinical_classifier import classify_clinical_categories
from services.entity_normalizer import normalize_disease

logger = logging.getLogger(__name__)

API_BASE = "https://clinicaltrials.gov/api/v2/studies"


def _parse_ct_date(value: object) -> date | None:
    """Parse CT.gov v2 date string or {date: 'YYYY-MM-DD'} struct."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("date") or value.get("dateTime") or ""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()[:10]
    try:
        parts = raw.split("-")
        if len(parts) >= 3:
            y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
            return date(y, max(1, min(m, 12)), max(1, min(d, 28)))
        if len(parts) == 1 and len(parts[0]) == 4:
            return date(int(parts[0]), 1, 1)
    except (TypeError, ValueError):
        return None
    return None


def _extract_trial_dates(status_mod: dict) -> tuple[date | None, date | None, date | None]:
    """Return (published, start, completion) with best available trial dates."""
    start = (
        _parse_ct_date(status_mod.get("startDateStruct"))
        or _parse_ct_date(status_mod.get("studyFirstPostDateStruct"))
        or _parse_ct_date(status_mod.get("studyFirstSubmitDate"))
    )
    completion = (
        _parse_ct_date(status_mod.get("primaryCompletionDateStruct"))
        or _parse_ct_date(status_mod.get("completionDateStruct"))
        or _parse_ct_date(status_mod.get("lastUpdatePostDateStruct"))
    )
    published = completion or start
    return published, start, completion


def _format_phase(phases: object) -> str:
    if isinstance(phases, list):
        cleaned = [str(p).replace("PHASE", "Phase ").replace("_", " ").strip() for p in phases if p]
        return ", ".join(cleaned)
    return str(phases or "").replace("PHASE", "Phase ").strip()


class ClinicalTrialsConnector(BaseConnector):
    source = "clinicaltrials"
    trust_tier = 1
    doc_type = "trial"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        params = {
            "query.cond": query.disease_name,
            "pageSize": min(query.max_results, 100),
            "format": "json",
        }
        logger.info("[ClinicalTrialsConnector] Searching trials for: %s", query.disease_name)
        studies: list[dict] = []
        try:
            while len(studies) < query.max_results:
                resp = requests.get(API_BASE, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                batch = data.get("studies", [])
                if not batch:
                    break
                studies.extend(batch)
                token = data.get("nextPageToken")
                if not token or len(studies) >= query.max_results:
                    break
                params["pageToken"] = token
            return studies[: query.max_results]
        except Exception as exc:
            logger.error("[ClinicalTrialsConnector] Fetch failed: %s", exc)
            return studies

    async def async_fetch(self, query: ConnectorQuery) -> list[dict]:
        params = {
            "query.cond": query.disease_name,
            "pageSize": min(query.max_results, 100),
            "format": "json",
        }
        studies: list[dict] = []
        try:
            while len(studies) < query.max_results:
                data = await async_get_json(API_BASE, params=params, timeout=30.0)
                batch = data.get("studies", [])
                if not batch:
                    break
                studies.extend(batch)
                token = data.get("nextPageToken")
                if not token or len(studies) >= query.max_results:
                    break
                params["pageToken"] = token
            return studies[: query.max_results]
        except Exception as exc:
            logger.error("[ClinicalTrialsConnector] Async fetch failed: %s", exc)
            return studies

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        entity = normalize_disease(query.disease_name)
        envelopes: list[DocumentEnvelope] = []
        for study in raw_records:
            try:
                proto = study.get("protocolSection", {})
                ident = proto.get("identificationModule", {})
                status_mod = proto.get("statusModule", {})
                desc_mod = proto.get("descriptionModule", {})
                design_mod = proto.get("designModule", {})
                elig_mod = proto.get("eligibilityModule", {})
                arms_mod = proto.get("armsInterventionsModule", {})

                nct_id = ident.get("nctId", "")
                title = ident.get("officialTitle") or ident.get("briefTitle", "")
                status = status_mod.get("overallStatus", "")
                summary = desc_mod.get("briefSummary", "")
                eligibility = elig_mod.get("eligibilityCriteria", "")
                phase = _format_phase(design_mod.get("phases") or [])
                interventions = arms_mod.get("interventions") or []
                drug_names = [
                    i.get("name", "")
                    for i in interventions
                    if isinstance(i, dict) and i.get("name")
                ]

                published_date, start_date, completion_date = _extract_trial_dates(status_mod)

                text = (
                    f"Trial: {title}\nNCT ID: {nct_id}\nPhase: {phase}\nStatus: {status}\n"
                    f"Start date: {start_date.isoformat() if start_date else 'unknown'}\n"
                    f"Completion date: {completion_date.isoformat() if completion_date else 'unknown'}\n"
                    f"Summary: {summary}\nEligibility: {eligibility[:3000]}\n"
                    f"Interventions: {', '.join(drug_names)}"
                )

                categories = classify_clinical_categories(
                    text,
                    title=title,
                    source="clinicaltrials",
                    doc_type="trial",
                )

                envelopes.append(
                    DocumentEnvelope(
                        source="clinicaltrials",
                        source_id=nct_id,
                        url=f"https://clinicaltrials.gov/study/{nct_id}",
                        title=title,
                        abstract_or_summary=summary,
                        published_date=published_date,
                        disease_entities=[entity],
                        clinical_category=categories,
                        trial_metadata=TrialMetadata(
                            nct_id=nct_id,
                            phase=phase,
                            status=status,
                            eligibility_summary=eligibility[:2000],
                            start_date=start_date.isoformat() if start_date else None,
                            completion_date=completion_date.isoformat() if completion_date else None,
                        ),
                        doc_type="trial",
                        trust_tier=1,
                        text=text,
                    )
                )
            except Exception as exc:
                logger.warning("[ClinicalTrialsConnector] Skipping malformed study: %s", exc)
        return envelopes
