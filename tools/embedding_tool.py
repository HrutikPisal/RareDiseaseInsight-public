"""
embedding_tool.py
-----------------
Document embeddings for Qdrant literature corpus (default: PubMedBERT).
"""

from __future__ import annotations

import logging

from config.settings import get_settings

logger = logging.getLogger(__name__)

_embedding_model = None
_vector_size: int | None = None


def get_vector_size() -> int:
    global _vector_size
    if _vector_size is not None:
        return _vector_size
    settings = get_settings()
    if settings.embedding_provider == "openai":
        _vector_size = 1536
        return _vector_size
    model = _get_hf_embeddings()
    _vector_size = len(model.embed_query("dimension probe"))
    logger.info("[embedding_tool] Vector size=%d model=%s", _vector_size, settings.embedding_model)
    return _vector_size


def _get_hf_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    settings = get_settings()
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def _get_openai_embeddings():
    from langchain_openai import OpenAIEmbeddings

    settings = get_settings()
    return OpenAIEmbeddings(model=settings.openai_embedding_model)


def get_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    settings = get_settings()
    if settings.embedding_provider == "openai":
        _embedding_model = _get_openai_embeddings()
    else:
        _embedding_model = _get_hf_embeddings()
    return _embedding_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = get_embedding_model()
    logger.info("[embedding_tool] Embedding %d texts", len(texts))
    return model.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    return get_embedding_model().embed_query(query)
