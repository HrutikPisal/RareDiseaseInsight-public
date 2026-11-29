"""Admin endpoints for agent performance metrics and benchmarks."""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException

from api.admin_traces import _verify_admin_key
from config.agent_models import get_agent_model_config
from observability.metrics_store import MetricsStore

router = APIRouter(prefix="/admin/metrics", tags=["admin-metrics"])


@router.get("/agents/models")
async def agent_model_registry(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    return {"agents": get_agent_model_config()}


@router.get("/agents/rollup")
async def agent_metrics_rollup(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    store = MetricsStore()
    return {
        "rollup": store.compute_rollup(),
        "latest_benchmark": store.get_benchmark_report(),
    }


@router.get("/agents/{agent_name}/runs")
async def agent_recent_runs(
    agent_name: str,
    limit: int = 50,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    allowed = {"ResearchAgent", "ClinicalAgent", "EvidenceVerificationAgent", "Synthesis"}
    legacy_qa = agent_name == "QAAgent"
    if agent_name not in allowed and not legacy_qa:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {agent_name}")
    store = MetricsStore()
    if legacy_qa:
        runs = store.get_agent_runs("EvidenceVerificationAgent", limit=limit)
        runs.extend(store.get_agent_runs("QAAgent", limit=limit))
        runs.sort(key=lambda x: x.get("recorded_at", 0), reverse=True)
        runs = runs[:limit]
        return {"agent": "EvidenceVerificationAgent", "runs": runs, "alias_from": "QAAgent"}
    return {"agent": agent_name, "runs": store.get_agent_runs(agent_name, limit=limit)}
