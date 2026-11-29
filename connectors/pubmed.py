"""PubMed connector — NCBI Entrez with MeSH, relevance sort, batched efetch."""

from __future__ import annotations

import logging
import re
import time
from datetime import date
from typing import Any, Optional

from Bio import Entrez

from config.settings import get_settings
from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity, StudyMetadata
from services.clinical_classifier import classify_clinical_categories
from services.entity_normalizer import normalize_disease

logger = logging.getLogger(__name__)

BATCH_SIZE = 100


def configure_entrez(email: str, api_key: Optional[str] = None) -> None:
    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key


def _first_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, list):
        value = value[0] if value else {}
    return value if isinstance(value, dict) else {}


def _extract_abstract(article: dict[str, Any]) -> str:
    abstract = _first_dict(article.get("Abstract"))
    parts = abstract.get("AbstractText", [])
    if not parts:
        return "No Abstract"
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list):
        return str(parts)

    texts: list[str] = []
    for part in parts:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            label = part.get("Label") or part.get("NlmCategory")
            body = part.get("#text") or part.get("_")
            if label and body:
                texts.append(f"{label}: {body}")
            else:
                texts.append(str(body or part))
        else:
            texts.append(str(part))
    return "\n".join(texts) if texts else "No Abstract"


def _extract_mesh(medline: dict[str, Any]) -> list[tuple[str, str]]:
    mesh_list = medline.get("MeshHeadingList", [])
    if not mesh_list:
        return []
    if isinstance(mesh_list, dict):
        mesh_list = [mesh_list]
    out: list[tuple[str, str]] = []
    for heading in mesh_list:
        if not isinstance(heading, dict):
            continue
        descriptor = _first_dict(heading.get("DescriptorName"))
        name = str(descriptor.get("#text") or descriptor.get("_") or "")
        ui = str(descriptor.get("UI", "") or "")
        if name:
            out.append((name, ui))
    return out


def _infer_study_type(publication_types: list[str]) -> str:
    joined = " ".join(publication_types).lower()
    if "clinical trial" in joined:
        return "clinical_trial"
    if "case reports" in joined or "case report" in joined:
        return "case_report"
    if "review" in joined:
        return "review"
    if "meta-analysis" in joined:
        return "meta_analysis"
    return "other"


def _extract_pub_types(article: dict[str, Any]) -> list[str]:
    pub_types = article.get("PublicationTypeList", [])
    if isinstance(pub_types, dict):
        pub_types = [pub_types]
    names: list[str] = []
    for pt in pub_types:
        if isinstance(pt, str):
            names.append(pt)
        elif isinstance(pt, dict):
            names.append(str(pt.get("#text") or pt.get("_") or ""))
    return [n for n in names if n]


def _extract_journal(article: dict[str, Any]) -> str:
    journal = _first_dict(article.get("Journal"))
    return str(journal.get("Title", "") or journal.get("ISOAbbreviation", ""))


def _extract_pub_date(article: dict[str, Any]) -> date | None:
    journal = _first_dict(article.get("Journal"))
    issue = _first_dict(journal.get("JournalIssue"))
    pub_date = _first_dict(issue.get("PubDate"))
    if not pub_date:
        pub_date = _first_dict(article.get("ArticleDate"))
    if not pub_date and isinstance(article.get("ArticleDate"), list):
        pub_date = _first_dict(article["ArticleDate"][0] if article["ArticleDate"] else {})

    year = pub_date.get("Year")
    if not year:
        return None
    try:
        month = int(pub_date.get("Month", 1) or 1)
        day = int(pub_date.get("Day", 1) or 1)
        return date(int(year), max(1, min(month, 12)), max(1, min(day, 28)))
    except (TypeError, ValueError):
        return date(int(year), 1, 1)


def _extract_sample_size(abstract: str) -> int | None:
    """Best-effort sample size from abstract (e.g. n=120, N = 45 patients)."""
    for pattern in (
        r"\bn\s*=\s*(\d{1,5})\b",
        r"\b(\d{1,5})\s+patients\b",
        r"\b(\d{1,5})\s+participants\b",
        r"\b(\d{1,5})\s+subjects\b",
    ):
        match = re.search(pattern, abstract, re.I)
        if match:
            n = int(match.group(1))
            if 1 <= n <= 100_000:
                return n
    return None


def _build_disease_entities(
    base_entity: DiseaseEntity,
    mesh: list[tuple[str, str]],
) -> list[DiseaseEntity]:
    """Merge MeSH terms into disease entities, preserving mesh_id on each match."""
    by_key: dict[str, DiseaseEntity] = {}

    def _key(ent: DiseaseEntity) -> str:
        return ent.orpha_code or ent.name_raw.lower()

    def _add(ent: DiseaseEntity) -> None:
        key = _key(ent)
        if not key:
            return
        if key in by_key:
            existing = by_key[key]
            if ent.mesh_id and not existing.mesh_id:
                by_key[key] = existing.model_copy(update={"mesh_id": ent.mesh_id})
            return
        by_key[key] = ent

    _add(base_entity)
    for name, ui in mesh:
        mesh_id = ui if ui.startswith("D") else f"D{ui}" if ui.isdigit() else ui
        ent = normalize_disease(name, mesh_id=mesh_id)
        if ent.orpha_code or ent.name_raw:
            if not ent.mesh_id and mesh_id:
                ent = ent.model_copy(update={"mesh_id": mesh_id})
            _add(ent)

    # Attach mesh_id to base entity when MeSH name matches query disease
    base_key = _key(base_entity)
    if base_key in by_key:
        for name, ui in mesh:
            if name.lower() == base_entity.name_raw.lower():
                mesh_id = ui if ui.startswith("D") else f"D{ui}" if ui.isdigit() else ui
                if mesh_id:
                    by_key[base_key] = by_key[base_key].model_copy(update={"mesh_id": mesh_id})
                break

    return list(by_key.values())


def _fetch_articles_batched(pmids: list[str]) -> list[dict]:
    articles: list[dict] = []
    for i in range(0, len(pmids), BATCH_SIZE):
        batch = pmids[i : i + BATCH_SIZE]
        handle = Entrez.efetch(db="pubmed", id=batch, rettype="xml", retmode="xml")
        records = Entrez.read(handle)
        handle.close()
        batch_articles = records.get("PubmedArticle", [])
        if isinstance(batch_articles, dict):
            articles.append(batch_articles)
        else:
            articles.extend(batch_articles)
        time.sleep(0.12)
    return articles


class PubMedConnector(BaseConnector):
    source = "pubmed"
    trust_tier = 2
    doc_type = "journal_article"

    def __init__(self) -> None:
        settings = get_settings()
        configure_entrez(settings.your_email, settings.ncbi_api_key or None)

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        term = (
            f'("{query.disease_name}"[Title/Abstract] OR '
            f'"{query.disease_name}"[MeSH Terms])'
        )
        if query.intent.strip():
            term += f" AND ({query.intent})"

        max_results = query.max_results or get_settings().pubmed_max_per_disease
        logger.info("[PubMedConnector] Searching (relevance, max=%d): %s...", max_results, term[:80])
        try:
            handle = Entrez.esearch(
                db="pubmed",
                term=term,
                retmax=max_results,
                sort="relevance",
            )
            record = Entrez.read(handle)
            handle.close()
            pmids = record.get("IdList", [])
            if not pmids:
                return []
            return _fetch_articles_batched(pmids)
        except Exception as exc:
            logger.error("[PubMedConnector] Fetch failed: %s", exc)
            return []

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        base_entity = normalize_disease(query.disease_name)
        envelopes: list[DocumentEnvelope] = []
        for record in raw_records:
            try:
                medline = _first_dict(record.get("MedlineCitation"))
                article = _first_dict(medline.get("Article"))
                pmid = str(medline.get("PMID", ""))
                if not pmid or not article:
                    continue

                title = str(article.get("ArticleTitle", "No Title"))
                abstract = _extract_abstract(article)
                mesh = _extract_mesh(medline)
                pub_types = _extract_pub_types(article)
                pub_date = _extract_pub_date(article)
                journal = _extract_journal(article)

                mesh_names = [m[0] for m in mesh]
                entities = _build_disease_entities(base_entity, mesh)

                text = f"Title: {title}\nAbstract: {abstract}"
                if mesh_names:
                    text += "\nMeSH: " + ", ".join(mesh_names[:20])

                study_type = _infer_study_type(pub_types)
                categories = classify_clinical_categories(
                    text,
                    title=title,
                    source="pubmed",
                    doc_type="journal_article",
                    study_type=study_type,
                )

                envelopes.append(
                    DocumentEnvelope(
                        source="pubmed",
                        source_id=pmid,
                        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        title=title,
                        abstract_or_summary=abstract,
                        published_date=pub_date,
                        disease_entities=entities or [base_entity],
                        clinical_category=categories,
                        study_metadata=StudyMetadata(
                            study_type=study_type,
                            sample_size=_extract_sample_size(abstract),
                            publication_date=pub_date.isoformat() if pub_date else None,
                            journal=journal,
                        ),
                        doc_type="journal_article",
                        trust_tier=2,
                        text=text,
                    )
                )
            except Exception as exc:
                logger.warning("[PubMedConnector] Skipping malformed record: %s", exc)
        return envelopes
