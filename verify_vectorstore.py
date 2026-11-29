"""Verify ChromaDB disease index and report CSV + description coverage."""

import logging

from tools.disease_store import (
    audit_index_coverage,
    get_document_count,
    identify_disease,
    search_diseases,
)

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    count = get_document_count()
    if count == 0:
        logging.error("ChromaDB empty or missing. Run: python build_vectorstore.py")
    else:
        logging.info("Vector store contains %d disease documents.", count)

        audit = audit_index_coverage()
        logging.info(
            "Source CSV unique diseases: %(csv_unique_case_insensitive)s | Chroma indexed: %(chroma_count)s",
            audit,
        )
        logging.info(
            "Missing from Chroma: %(missing_from_chroma)s | Extra in Chroma: %(extra_in_chroma)s",
            audit,
        )
        logging.info(
            "Descriptions in index: %(with_description)s indexed (only diseases with descriptions are included)",
            audit,
        )

        if audit["status"] == "stale_partial_index":
            logging.warning(
                "Index is NOT full coverage — likely built from an older/partial CSV export. "
                "Rebuild with: python -m pipelines.clean_disease_dataset && python build_vectorstore.py"
            )
            if audit.get("sample_missing"):
                logging.warning("Sample diseases missing from Chroma: %s", audit["sample_missing"])
        elif audit["status"] == "ok":
            logging.info("Index coverage: full (all CSV diseases indexed in Chroma).")

        disease_name, synonyms, score = identify_disease("Wilson disease treatment")
        logging.info(
            "Sample identify 'Wilson disease treatment' -> disease=%r score=%.4f",
            disease_name,
            score,
        )

        matches = search_diseases("Wilson disease treatment", k=1)
        if matches:
            match = matches[0]
            desc_preview = (match.get("description") or "")[:200]
            logging.info(
                "Sample retrieval description preview (%d chars): %s...",
                len(match.get("description") or ""),
                desc_preview,
            )
            logging.info("Sample retrieval synonyms: %s", match.get("synonyms", ""))
