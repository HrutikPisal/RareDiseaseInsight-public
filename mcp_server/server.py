"""
FastMCP server — disease resolution, trials, graph neighbors.

Run: python -m mcp_server.server
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def create_app():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit(
            "Install MCP SDK: pip install 'mcp[cli]' (see requirements.txt)"
        ) from exc

    from services.disease_resolver import resolve_disease
    from services.graph_retrieval import expand_from_disease
    from services.trials_service import get_trials_for_disease
    from services.seed_loader import get_seed_by_name

    mcp = FastMCP("RareDiseaseInsight")

    @mcp.tool()
    def resolve_disease_tool(query: str) -> dict:
        """Resolve a free-text query to a seed disease match."""
        resolution = resolve_disease(query)
        return {
            "disease_name": resolution.disease_name,
            "match_score": resolution.match_score,
            "match_method": resolution.match_method,
            "query_intent": resolution.query_intent,
        }

    @mcp.tool()
    def list_trials(disease: str, limit: int = 20) -> dict:
        """List clinical trials for a disease name or query."""
        return get_trials_for_disease(disease, limit=min(max(limit, 1), 50))

    @mcp.tool()
    def graph_expand(disease: str, hops: int = 2) -> dict:
        """Expand disease-gene-trial graph from a seed disease name."""
        seed = get_seed_by_name(disease)
        orpha = (seed or {}).get("orpha_code") or ""
        if not orpha:
            return {"error": "unknown seed disease", "disease": disease}
        return expand_from_disease(orpha, hops=min(max(hops, 1), 3))

    return mcp


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    mcp = create_app()
    mcp.run()


if __name__ == "__main__":
    main()
