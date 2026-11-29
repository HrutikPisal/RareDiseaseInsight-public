"""
build_vectorstore.py
--------------------
Build the Chroma disease index from the cleaned CSV.

Run the cleaning step first:
  python -m pipelines.clean_disease_dataset
"""

import logging
from pathlib import Path

from tools.disease_store import (
    DATA_CSV_PATH,
    EMBEDDING_MODEL,
    RAW_CSV_PATH,
    build_from_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    csv_path = DATA_CSV_PATH
    if not csv_path.exists():
        if RAW_CSV_PATH.exists():
            logger.warning(
                "Clean CSV not found at %s — using raw CSV. "
                "Run: python -m pipelines.clean_disease_dataset",
                csv_path,
            )
            csv_path = RAW_CSV_PATH
        else:
            logger.error("No dataset CSV found. Expected %s or %s", DATA_CSV_PATH, RAW_CSV_PATH)
            return

    logger.info("Building vector store from %s (embedding model: %s)", csv_path, EMBEDDING_MODEL)
    result = build_from_csv(csv_path=csv_path)

    if result["indexed"] == 0:
        logger.warning("No documents were indexed. Exiting.")
        return

    logger.info(
        "Vector store created: %d diseases indexed (%d skipped — no description)",
        result["indexed"],
        result.get("skipped_no_description", 0),
    )


if __name__ == "__main__":
    main()
