"""Admin endpoints for query trace inspection (Langfuse-backed)."""

from __future__ import annotations

import logging
from typing import Any

import requests
from fastapi import APIRouter, Header, HTTPException

from api.deps import get_redis
from config.settings import get_settings
from observability.trace_index import get_recent_traces

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/traces", tags=["admin-traces"])


def _verify_admin_key(x_admin_key: str | None) -> None:
    settings = get_settings()
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=503,
            detail="Admin API not configured (set ADMIN_API_KEY)",
        )
    if not x_admin_key or x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin API key")


def _langfuse_auth() -> tuple[str, str]:
    settings = get_settings()
    return settings.langfuse_public_key, settings.langfuse_secret_key


def _langfuse_base_url() -> str:
    return get_settings().langfuse_host.rstrip("/")


@router.get("/recent")
async def list_recent_traces(
    limit: int = 50,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    return {"traces": get_recent_traces(get_redis(), limit=min(limit, 200))}


@router.get("/{trace_id}/url")
async def get_trace_url(
    trace_id: str,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    settings = get_settings()
    host = settings.langfuse_host.rstrip("/")
    project_id = settings.langfuse_project_id
    if project_id:
        url = f"{host}/project/{project_id}/traces/{trace_id}"
    else:
        url = f"{host}/traces/{trace_id}"
    return {"trace_id": trace_id, "url": url, "langfuse_host": host}


@router.get("/{trace_id}")
async def get_trace_detail(
    trace_id: str,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
):
    _verify_admin_key(x_admin_key)
    settings = get_settings()
    if not settings.langfuse_secret_key:
        raise HTTPException(status_code=503, detail="Langfuse not configured")

    url = f"{_langfuse_base_url()}/api/public/traces/{trace_id}"
    public_key, secret_key = _langfuse_auth()
    try:
        resp = requests.get(
            url,
            auth=(public_key, secret_key),
            timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Langfuse request failed: {exc}") from exc

    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="Trace not found")
    if not resp.ok:
        raise HTTPException(status_code=502, detail=f"Langfuse error: {resp.status_code}")

    return resp.json()
