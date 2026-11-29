"""User feedback → Langfuse scores."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
import re

from pydantic import BaseModel, Field, field_validator

from observability.feedback import record_user_thumbs
from observability.langfuse_client import is_tracing_enabled

router = APIRouter(tags=["feedback"])


_TRACE_ID_RE = re.compile(r"^[a-f0-9]{16,64}$", re.I)


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., min_length=16, max_length=64)
    positive: bool
    comment: str | None = Field(default=None, max_length=500)

    @field_validator("trace_id")
    @classmethod
    def _trace_id_hex(cls, value: str) -> str:
        if not _TRACE_ID_RE.match(value.strip()):
            raise ValueError("trace_id must be a hex string from a completed query")
        return value.strip()


@router.post("/feedback")
async def submit_feedback(body: FeedbackRequest):
    if not is_tracing_enabled():
        raise HTTPException(
            status_code=503,
            detail="Langfuse tracing is not configured (set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)",
        )
    ok = record_user_thumbs(
        body.trace_id,
        positive=body.positive,
        comment=body.comment,
    )
    if not ok:
        raise HTTPException(status_code=502, detail="Could not record feedback in Langfuse")
    return {"ok": True, "queued": True, "trace_id": body.trace_id}
