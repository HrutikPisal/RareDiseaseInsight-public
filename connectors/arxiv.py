"""arXiv Atom API connector for disease-related preprints."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET

import requests

from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity, StudyMetadata

logger = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class ArxivConnector(BaseConnector):
    source = "arxiv"
    trust_tier = 2
    doc_type = "paper"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        term = query.disease_name.strip()
        if not term:
            return []
        limit = min(query.max_results, 5)
        params = {
            "search_query": f'all:"{term}"',
            "start": 0,
            "max_results": limit,
        }
        try:
            resp = requests.get(ARXIV_API, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            entries = []
            for entry in root.findall("atom:entry", ATOM_NS):
                entries.append(
                    {
                        "id": _text(entry, "atom:id", ATOM_NS),
                        "title": _text(entry, "atom:title", ATOM_NS),
                        "summary": _text(entry, "atom:summary", ATOM_NS),
                        "published": _text(entry, "atom:published", ATOM_NS),
                    }
                )
            return entries[:limit]
        except Exception as exc:
            logger.warning("[ArxivConnector] fetch failed: %s", exc)
            return []

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        disease = query.disease_name
        for record in raw_records:
            arxiv_id = _arxiv_id(record.get("id", ""))
            title = (record.get("title") or "").strip()
            summary = (record.get("summary") or "").strip()
            if not title and not summary:
                continue
            text = f"Title: {title}\nAbstract: {summary}"
            envelopes.append(
                DocumentEnvelope(
                    source="arxiv",
                    source_id=arxiv_id or title[:40],
                    url=record.get("id") or f"https://arxiv.org/abs/{arxiv_id}",
                    title=title,
                    abstract_or_summary=summary[:2000],
                    text=text[:8000],
                    doc_type="paper",
                    trust_tier=2,
                    disease_entities=[DiseaseEntity(name_raw=disease)],
                    study_metadata=StudyMetadata(
                        study_type="preprint",
                        publication_date=(record.get("published") or "")[:10] or None,
                    ),
                )
            )
        return envelopes


def _text(node: ET.Element, path: str, ns: dict) -> str:
    el = node.find(path, ns)
    if el is None or el.text is None:
        return ""
    return re.sub(r"\s+", " ", el.text).strip()


def _arxiv_id(url: str) -> str:
    if "/abs/" in url:
        return url.rsplit("/abs/", 1)[-1].split("v")[0]
    return url.rsplit("/", 1)[-1] if url else ""
