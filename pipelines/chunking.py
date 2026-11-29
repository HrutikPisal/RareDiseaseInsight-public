"""Token-based text chunking for ingestion."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import get_settings

STRUCTURED_SOURCES = frozenset({"clinicaltrials", "orphanet", "nord", "fda"})


def split_envelope_documents(
    documents: list[Document],
    source: str,
) -> list[Document]:
    """Chunk free text; keep structured registry/trial records as single chunks."""
    if source in STRUCTURED_SOURCES:
        return documents

    settings = get_settings()
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")

        def token_len(text: str) -> int:
            return len(enc.encode(text))
    except Exception:
        token_len = len  # fallback: char count

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        length_function=token_len,
    )
    return splitter.split_documents(documents)
