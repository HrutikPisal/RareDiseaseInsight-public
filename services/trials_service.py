"""Load clinical trial records for seed diseases from Postgres with corpus fallback."""

from __future__ import annotations

from typing import Any

from services.corpus_store import load_envelopes
from services.disease_resolver import resolve_disease
from connectors.base import ConnectorQuery
from connectors.clinicaltrials import ClinicalTrialsConnector
from services.disease_registry import is_catalog_disease, orpha_for_disease
from services.seed_loader import canonicalize_seed_name, get_seed_by_name, is_seed_disease


def _envelope_to_trial(envelope_dict: dict[str, Any]) -> dict[str, Any]:
    trial_meta = envelope_dict.get("trial_metadata") or {}
    nct_id = trial_meta.get("nct_id") or envelope_dict.get("source_id", "")
    url = envelope_dict.get("url") or envelope_dict.get("source_url", "")
    if nct_id and not url:
        url = f"https://clinicaltrials.gov/study/{nct_id}"

    return {
        "nct_id": nct_id,
        "title": envelope_dict.get("title", ""),
        "status": trial_meta.get("status", ""),
        "phase": trial_meta.get("phase", ""),
        "eligibility": trial_meta.get("eligibility_summary", ""),
        "locations": [],
        "url": url,
        "start_date": trial_meta.get("start_date"),
        "completion_date": trial_meta.get("completion_date"),
    }


def _trials_from_corpus(disease_name: str, *, limit: int) -> list[dict[str, Any]]:
    envelopes = load_envelopes(disease_name, "clinicaltrials")
    return [_envelope_to_trial(e.model_dump(mode="json")) for e in envelopes[:limit]]


def get_trials_for_disease(disease_query: str, *, limit: int = 50) -> dict[str, Any]:
    """
    Return trials for a seed disease — Postgres first, on-disk corpus fallback.
    """
    resolution = resolve_disease(disease_query)
    disease_name = canonicalize_seed_name(resolution.disease_name)

    if resolution.match_method == "not_found" or not disease_name:
        return {
            "disease": disease_query,
            "resolved_name": "",
            "is_seed_disease": False,
            "trials": [],
            "message": "Disease not recognized.",
            "source": "none",
        }

    trials: list[dict[str, Any]] = []
    source = "corpus"
    try:
        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        if pg.ping():
            trials = pg.get_trials_for_disease(disease_name, limit=limit)
            if trials:
                source = "postgres"
    except Exception:
        pass

    if not trials:
        trials = _trials_from_corpus(disease_name, limit=limit)
        source = "corpus"

    if not trials and is_catalog_disease(disease_name):
        try:
            conn = ClinicalTrialsConnector()
            raw = conn.fetch(
                ConnectorQuery(disease_name=disease_name, max_results=limit)
            )
            envelopes = conn.normalize(raw, ConnectorQuery(disease_name=disease_name))
            trials = [_envelope_to_trial(e.model_dump(mode="json")) for e in envelopes[:limit]]
            if trials:
                source = "clinicaltrials_live"
        except Exception:
            pass

    seed = get_seed_by_name(disease_name)
    orpha = (seed.get("orpha_code") if seed else None) or orpha_for_disease(disease_name) or None
    return {
        "disease": disease_query,
        "resolved_name": disease_name,
        "orpha_code": orpha,
        "is_seed_disease": is_seed_disease(disease_name),
        "is_catalog_disease": is_catalog_disease(disease_name),
        "trials": trials,
        "count": len(trials),
        "source": source,
        "message": f"{len(trials)} trials from {source}.",
    }
