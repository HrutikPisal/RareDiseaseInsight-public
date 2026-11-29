"""
pubmed_tool.py
--------------
Backward-compatible wrapper around connectors/pubmed.py.
"""

from langchain_core.documents import Document

from connectors.base import ConnectorQuery
from connectors.pubmed import PubMedConnector, configure_entrez

__all__ = ["configure_entrez", "search_pubmed", "fetch_abstracts"]


def search_pubmed(disease_name: str, intent: str, max_results: int = 10) -> list[str]:
    connector = PubMedConnector()
    query = ConnectorQuery(disease_name=disease_name, intent=intent, max_results=max_results)
    raw = connector.fetch(query)
    pmids = []
    for record in raw:
        try:
            pmids.append(str(record["MedlineCitation"]["PMID"]))
        except (KeyError, TypeError):
            continue
    return pmids


def fetch_abstracts(pmids: list[str]) -> list[Document]:
    if not pmids:
        return []
    connector = PubMedConnector()
    from Bio import Entrez

    try:
        handle = Entrez.efetch(db="pubmed", id=pmids, rettype="xml", retmode="xml")
        records = Entrez.read(handle)
        handle.close()
        raw = list(records.get("PubmedArticle", []))
    except Exception:
        return []

    query = ConnectorQuery(disease_name="", intent="")
    envelopes = connector.normalize(raw, query)
    return [
        Document(
            page_content=e.text,
            metadata={
                "pmid": e.source_id,
                "title": e.title,
                "source": f"PubMed PMID:{e.source_id}",
                "url": e.url,
                "source_id": e.source_id,
                "content_hash": e.content_hash,
                "trust_tier": e.trust_tier,
            },
        )
        for e in envelopes
    ]
