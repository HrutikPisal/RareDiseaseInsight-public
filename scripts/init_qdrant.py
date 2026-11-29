"""Initialize Qdrant collection with payload indexes."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow `python scripts/init_qdrant.py` from project root on Windows
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> int:
    from db.qdrant_client import QdrantStore
    from tools.embedding_tool import get_vector_size

    store = QdrantStore()
    dim = get_vector_size()
    store.ensure_collection(dim)
    count = store.count()
    logger.info("Collection '%s' ready — dim=%d, points=%d", store.collection, dim, count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
