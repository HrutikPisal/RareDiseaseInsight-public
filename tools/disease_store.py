"""
disease_store.py
----------------
ChromaDB disease index — all query-time lookups go through the vector store.

CSV at data/rare_disease_dataset_clean.csv is used when building the index
and as a last-resort runtime fallback when Chroma has no match.
"""

from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

CHROMA_DB_DIR = Path("chroma_db")
RAW_CSV_PATH = Path("data") / "rare_disease_dataset.csv"
DATA_CSV_PATH = Path("data") / "rare_disease_dataset_clean.csv"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
SOURCE_TAG = "chroma_db"


@lru_cache(maxsize=1)
def load_chroma_store() -> Chroma | None:
    if not CHROMA_DB_DIR.exists():
        logger.error(f"[disease_store] ChromaDB not found at {CHROMA_DB_DIR}")
        return None

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=str(CHROMA_DB_DIR), embedding_function=embeddings)


def get_document_count() -> int:
    store = load_chroma_store()
    if not store:
        return 0
    try:
        return store._collection.count()
    except Exception:
        return len(store.get()["ids"])


def _doc_to_match(doc: Document, score: float) -> dict[str, Any]:
    description = doc.metadata.get("description") or doc.page_content
    return {
        "disease_name": doc.metadata.get("disease_name", ""),
        "synonyms": doc.metadata.get("synonyms", ""),
        "description": description,
        "score": float(score),
        "source": SOURCE_TAG,
    }


def get_disease_by_name(name: str) -> dict[str, Any] | None:
    """Exact disease lookup from Chroma metadata (case-insensitive)."""
    store = load_chroma_store()
    if not store or not name.strip():
        return None

    key = name.strip().lower()
    try:
        result = store.get(where={"disease_name_lower": key}, include=["metadatas", "documents"])
        if result and result.get("ids"):
            doc = Document(
                page_content=result["documents"][0],
                metadata=result["metadatas"][0],
            )
            return _doc_to_match(doc, score=0.0)
    except Exception:
        pass

    # Fallback for indexes built before disease_name_lower metadata was added
    results = store.similarity_search_with_score(name, k=10)
    for doc, score in results:
        if doc.metadata.get("disease_name", "").lower() == key:
            return _doc_to_match(doc, score=0.0)
    return None


def identify_disease(query: str) -> tuple[str, str, float]:
    """
    Identify the best-matching disease using Chroma vector search.

    Returns:
        (disease_name, synonyms, distance_score)
    """
    store = load_chroma_store()
    if not store:
        return "", "", float("inf")

    results = store.similarity_search_with_score(query, k=1)
    if not results:
        return "", "", float("inf")

    doc, score = results[0]
    return (
        doc.metadata.get("disease_name", ""),
        doc.metadata.get("synonyms", ""),
        float(score),
    )


def search_diseases(
    query: str,
    k: int = 3,
    exact_name: str | None = None,
    confident_match: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve disease records from Chroma only."""
    matches: list[dict[str, Any]] = []

    if exact_name:
        exact = get_disease_by_name(exact_name)
        if exact:
            matches.append(exact)

    if confident_match and matches:
        return matches

    store = load_chroma_store()
    if not store:
        return matches

    results = store.similarity_search_with_score(query, k=k + len(matches))
    seen = {m["disease_name"].lower() for m in matches}

    for doc, score in results:
        name = doc.metadata.get("disease_name", "")
        if not name or name.lower() in seen:
            continue
        matches.append(_doc_to_match(doc, score))
        seen.add(name.lower())
        if len(matches) >= k:
            break

    return matches


@lru_cache(maxsize=1)
def _csv_records_by_lower_name() -> dict[str, dict[str, Any]]:
    """Runtime CSV lookup — last fallback when Chroma has no match."""
    path = DATA_CSV_PATH if DATA_CSV_PATH.exists() else RAW_CSV_PATH
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    records: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        name = str(row.get("Disease Name", "") or "").strip()
        if not name:
            continue
        synonyms = "" if pd.isna(row.get("Synonyms")) else str(row["Synonyms"]).strip()
        description = "" if pd.isna(row.get("Description")) else str(row["Description"]).strip()
        record = {
            "disease_name": name,
            "synonyms": synonyms,
            "description": description,
            "score": 0.0,
            "source": "csv",
        }
        records[name.lower()] = record
        for syn in synonyms.split("|"):
            syn = syn.strip().lower()
            if syn and syn not in records:
                records[syn] = record
    return records


def get_disease_from_csv(name: str) -> dict[str, Any] | None:
    """Exact disease lookup from CSV (case-insensitive), including synonyms."""
    if not name.strip():
        return None
    return _csv_records_by_lower_name().get(name.strip().lower())


def _csv_name_set(csv_path: Path | None = None, require_description: bool = True) -> set[str]:
    """Used only for build-time / audit coverage checks — not for queries."""
    path = csv_path or DATA_CSV_PATH
    if not path.exists() and path == DATA_CSV_PATH and RAW_CSV_PATH.exists():
        path = RAW_CSV_PATH
    if not path.exists():
        return set()

    df = pd.read_csv(path)
    names: set[str] = set()
    for _, row in df.iterrows():
        name = str(row.get("Disease Name", "") or "").strip()
        if not name:
            continue
        description = "" if pd.isna(row.get("Description")) else str(row["Description"]).strip()
        if require_description and not description:
            continue
        names.add(name.lower())
    return names


def audit_index_coverage() -> dict[str, Any]:
    """Compare Chroma index against the source CSV (audit only, not query path)."""
    csv_names_lower = _csv_name_set()

    store = load_chroma_store()
    if not store:
        return {
            "chroma_count": 0,
            "csv_unique_case_insensitive": len(csv_names_lower),
            "missing_from_chroma": len(csv_names_lower),
            "extra_in_chroma": 0,
            "with_description": 0,
            "missing_description": 0,
            "is_full_coverage": False,
            "status": "missing_index",
        }

    chroma_count = get_document_count()
    data = store.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    chroma_names_lower: set[str] = set()
    with_description = 0
    missing_description = 0

    for meta in metadatas:
        name = (meta.get("disease_name") or "").lower()
        if name:
            chroma_names_lower.add(name)

        has_desc = meta.get("has_description")
        if has_desc is True:
            with_description += 1
        elif has_desc is False:
            missing_description += 1
        elif (meta.get("description") or "").strip():
            with_description += 1
        else:
            missing_description += 1

    missing = csv_names_lower - chroma_names_lower
    extra = chroma_names_lower - csv_names_lower

    return {
        "chroma_count": chroma_count,
        "csv_unique_case_insensitive": len(csv_names_lower),
        "missing_from_chroma": len(missing),
        "extra_in_chroma": len(extra),
        "with_description": with_description,
        "missing_description": missing_description,
        "is_full_coverage": len(missing) == 0 and chroma_count >= len(csv_names_lower),
        "status": "ok" if len(missing) == 0 else "stale_partial_index",
        "sample_missing": sorted(missing)[:5],
    }


def build_from_csv(csv_path: Path | None = None, chroma_dir: Path | None = None) -> dict[str, Any]:
    """Build or rebuild the Chroma index from CSV (offline ingestion only)."""
    csv_path = csv_path or DATA_CSV_PATH
    chroma_dir = chroma_dir or CHROMA_DB_DIR

    if not csv_path.exists():
        if csv_path == DATA_CSV_PATH and RAW_CSV_PATH.exists():
            logger.warning(
                "[disease_store] Clean CSV not found; falling back to raw CSV at %s",
                RAW_CSV_PATH,
            )
            csv_path = RAW_CSV_PATH
        else:
            logger.error(f"[disease_store] CSV not found at {csv_path}")
            return {"indexed": 0, "with_description": 0, "skipped_no_description": 0}

    df = pd.read_csv(csv_path)
    required = {"Disease Name", "Synonyms", "Description"}
    if not required.issubset(df.columns):
        logger.error(f"[disease_store] CSV missing columns: {required - set(df.columns)}")
        return {"indexed": 0, "with_description": 0, "skipped_no_description": 0}

    deduped: dict[str, dict[str, Any]] = {}
    skipped_empty = 0
    for _, row in df.iterrows():
        disease_name = str(row.get("Disease Name", "") or "").strip()
        if not disease_name:
            skipped_empty += 1
            continue

        synonyms_raw = "" if pd.isna(row.get("Synonyms")) else str(row["Synonyms"])
        description = "" if pd.isna(row.get("Description")) else str(row["Description"]).strip()
        synonyms_list = [s.strip() for s in synonyms_raw.split("|") if s.strip()]
        key = disease_name.lower()

        if key not in deduped:
            deduped[key] = {
                "disease_name": disease_name,
                "synonyms": synonyms_list,
                "description": description,
            }
            continue

        existing = deduped[key]
        existing["synonyms"] = list(dict.fromkeys(existing["synonyms"] + synonyms_list))
        if len(description) > len(existing["description"]):
            existing["description"] = description
            existing["disease_name"] = disease_name

    documents: list[Document] = []
    skipped_no_description = 0

    for entry in deduped.values():
        disease_name = entry["disease_name"]
        synonyms_list = entry["synonyms"]
        description = entry["description"].strip()
        if not description:
            skipped_no_description += 1
            continue

        embed_text = disease_name
        if synonyms_list:
            embed_text += " | " + " | ".join(synonyms_list)
        embed_text += "\n" + description[:3000]

        documents.append(
            Document(
                page_content=embed_text,
                metadata={
                    "disease_name": disease_name,
                    "disease_name_lower": disease_name.lower(),
                    "synonyms": " | ".join(synonyms_list),
                    "description": description[:8000],
                    "has_description": True,
                    "source": csv_path.name,
                },
            )
        )

    if not documents:
        return {
            "indexed": 0,
            "with_description": 0,
            "skipped_no_description": skipped_no_description,
        }

    logger.info(
        "[disease_store] Indexing %d diseases into Chroma "
        "(from %d CSV rows, %d skipped — no description, %d duplicates merged)",
        len(documents),
        len(df),
        skipped_no_description,
        len(df) - len(deduped) - skipped_empty,
    )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)

    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(chroma_dir),
    )
    load_chroma_store.cache_clear()

    logger.info(
        "[disease_store] Built Chroma index with %d diseases (model=%s)",
        len(documents),
        EMBEDDING_MODEL,
    )
    return {
        "indexed": len(documents),
        "with_description": len(documents),
        "skipped_no_description": skipped_no_description,
        "embedding_model": EMBEDDING_MODEL,
        "source_csv": str(csv_path),
    }
