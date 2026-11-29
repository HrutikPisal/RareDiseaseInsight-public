"""
Retrieval Agent — backward-compatible alias for ResearchAgent.

Literature retrieval for seed diseases is implemented in ResearchAgent.
"""

from __future__ import annotations

import logging
from typing import Any

from agents.research_agent import ResearchAgent

logger = logging.getLogger(__name__)


class RetrievalAgent:
    """Delegates to ResearchAgent for seed-scoped retrieval."""

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        logger.info("[RetrievalAgent] Delegating to ResearchAgent")
        result = ResearchAgent().run(state)
        chunks = result.get("research_docs") or []
        chunk_map = {c["chunk_id"]: c["text"] for c in chunks if c.get("chunk_id")}
        return {
            **result,
            "retrieved_chunks": chunks,
            "chunk_map": {**result.get("chunk_map", {}), **chunk_map},
            "retrieval_iterations": result.get("research_iterations", 0),
        }
