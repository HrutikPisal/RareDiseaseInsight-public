"""
main.py — FastAPI entry point (Phase I: Chroma disease RAG + Qdrant literature).
"""

import asyncio
import json
import logging
import math
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, EmailStr, field_validator

from config.settings import get_settings
from services.query_normalize import validate_user_query

from db.redis_client import RedisStore
from observability import QueryTrace, flush_traces
from observability.trace_context import TRACE_NAME
from observability.trace_index import record_trace_index
from pipelines.rag_pipeline import RAGPipeline
from services.patient_context import parse_patient_document
from services.seed_loader import load_seed_diseases
from services.system_status import qdrant_stats
from services.trials_service import get_trials_for_disease
from tools.disease_store import get_document_count

from api.admin_traces import router as admin_traces_router
from api.admin_metrics import router as admin_metrics_router
from api.feedback import router as feedback_router
from api.deps import get_pipeline, get_redis, set_pipeline, set_redis

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_redis: RedisStore | None = None
_pipeline: RAGPipeline | None = None

class QueryRequest(BaseModel):
    question: str
    disease_filter: str | None = None
    date_from: str | None = None
    patient_context: dict | None = None
    patient_mode: bool = False

    @field_validator("question")
    @classmethod
    def _normalize_question(cls, value: str) -> str:
        return validate_user_query(
            value,
            max_length=get_settings().query_max_chars,
            field="question",
        )


class DiagnoseRequest(BaseModel):
    symptoms: str
    top_k: int = 8

    @field_validator("symptoms")
    @classmethod
    def _normalize_symptoms(cls, value: str) -> str:
        return validate_user_query(
            value,
            max_length=get_settings().query_max_chars,
            field="symptoms",
        )


def _apply_query_input_guard(
    question: str,
    *,
    patient_mode: bool = False,
) -> tuple[str, dict | None]:
    """
    Returns (sanitized_question, emergency_payload_or_none).
    Raises HTTPException 400 on prompt injection block.
    """
    from observability.instrumentation import record_guardrail_event
    from services.input_guard import apply_input_guard, emergency_bypass_payload

    guard = apply_input_guard(question, patient_mode=patient_mode)
    for event in guard.events:
        record_guardrail_event(event)

    if guard.action == "block":
        raise HTTPException(
            status_code=400,
            detail="Request blocked: potential prompt injection pattern detected.",
        )
    if guard.action == "bypass_static":
        return guard.sanitized_text, emergency_bypass_payload()
    return guard.sanitized_text, None


def _json_safe(value):
    """Replace inf/NaN floats (invalid JSON) with None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


WATCHLIST_UNAVAILABLE = "Watchlist storage is unavailable"


def _require_redis() -> RedisStore:
    if not _redis:
        raise HTTPException(status_code=503, detail=WATCHLIST_UNAVAILABLE)
    return _redis


def _redis_call(action):
    try:
        return action()
    except redis.RedisError as exc:
        logger.warning("Redis unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=WATCHLIST_UNAVAILABLE) from exc


class WatchlistRequest(BaseModel):
    disease_name: str
    user_email: EmailStr


class SeedDiseaseItem(BaseModel):
    canonical_name: str
    orpha_code: str
    category: str
    synonyms: list[str]


class DiseaseSearchItem(BaseModel):
    canonical_name: str
    orpha_code: str
    category: str
    synonyms: list[str]
    is_featured: bool = False


HOME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RareDiseaseInsight</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; background: #f9fafb; color: #111827; margin: 0; padding: 2rem 1rem; }
    .wrap { max-width: 720px; margin: 0 auto; }
    h1 { font-size: 1.75rem; margin-bottom: 0.25rem; }
    .sub { color: #6b7280; margin-bottom: 1.5rem; }
    input, button { font: inherit; }
    input[type=text] { width: 100%; padding: 0.75rem 1rem; border: 1px solid #d1d5db; border-radius: 0.5rem; margin-bottom: 0.75rem; }
    .row { display: flex; gap: 0.75rem; align-items: center; }
    button { background: #7c3aed; color: #fff; border: none; border-radius: 0.5rem; padding: 0.65rem 1.25rem; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 0.75rem; padding: 1.25rem; margin-top: 1.5rem; }
    .answer { line-height: 1.6; white-space: pre-wrap; }
    .error { color: #b91c1c; }
    .meta { font-size: 0.8rem; color: #9ca3af; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>RareDiseaseInsight</h1>
    <p class="sub">Prototype — 25 seed diseases. Use the Next.js UI at localhost:3000 for the full experience.</p>
    <p class="meta"><a href="/docs">API docs</a> · <a href="/status">Status</a></p>
  </div>
</body>
</html>"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _redis, _pipeline
    logger.info("Starting RareDiseaseInsight API...")

    _redis = RedisStore()
    _pipeline = RAGPipeline()
    set_redis(_redis)
    set_pipeline(_pipeline)

    chroma_count = get_document_count()
    qdrant_ok, qdrant_count = qdrant_stats()
    if chroma_count:
        logger.info("Chroma disease index loaded — %d documents", chroma_count)
    else:
        logger.warning("Chroma index empty or missing. Run: python build_vectorstore.py")
    logger.info("Qdrant corpus — connected=%s points=%d", qdrant_ok, qdrant_count)

    yield
    logger.info("Shutting down RareDiseaseInsight API...")
    flush_traces()


app = FastAPI(
    title="RareDiseaseInsight API",
    description="Rare disease RAG prototype — 25 seed diseases",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(admin_traces_router)
app.include_router(admin_metrics_router)
app.include_router(feedback_router)


@app.get("/", response_class=HTMLResponse)
async def home():
    return HOME_HTML


@app.get("/seed-diseases", response_model=list[SeedDiseaseItem])
async def list_seed_diseases():
    return [
        SeedDiseaseItem(
            canonical_name=s["canonical_name"],
            orpha_code=s.get("orpha_code", ""),
            category=s.get("category", ""),
            synonyms=list(s.get("synonyms", [])),
        )
        for s in load_seed_diseases()
    ]


@app.get("/diseases/search", response_model=list[DiseaseSearchItem])
async def search_diseases(
    q: str = "",
    limit: int = 20,
    offset: int = 0,
    featured_only: bool = False,
):
    from services.disease_registry import search_diseases as registry_search

    limit = max(1, min(limit, 50))
    offset = max(0, offset)
    rows = registry_search(q, limit=limit, offset=offset, featured_only=featured_only)
    return [
        DiseaseSearchItem(
            canonical_name=r["canonical_name"],
            orpha_code=r.get("orpha_code") or "",
            category=r.get("category") or "",
            synonyms=list(r.get("synonyms") or []),
            is_featured=bool(r.get("is_featured")),
        )
        for r in rows
    ]


@app.post("/query/sync")
async def query_sync(
    request: QueryRequest,
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
):
    pipeline = get_pipeline()
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    safe_question, emergency = _apply_query_input_guard(
        request.question,
        patient_mode=bool(request.patient_mode),
    )
    if emergency is not None:
        return _json_safe(emergency)

    extra_tags: list[str] = []
    if request.patient_mode:
        extra_tags.append("patient_mode")
    trace = QueryTrace.start(
        name=TRACE_NAME,
        input_data={"question": safe_question},
        session_id=(x_session_id or "").strip() or None,
        extra_tags=extra_tags or None,
    )
    sla_seconds = max(30, get_settings().query_latency_sla_seconds)
    try:
        result = await asyncio.wait_for(
            pipeline.run(
                query=safe_question,
                disease_filter=request.disease_filter,
                date_from=request.date_from,
                trace_id=trace.trace_id,
                patient_context=request.patient_context,
                patient_mode=request.patient_mode,
            ),
            timeout=float(sla_seconds),
        )
        trace.finish(
            output={
                "status": result.get("status"),
                "llm_provider": result.get("llm_provider"),
                "query_route": result.get("query_route"),
                "synthesis_mode": result.get("synthesis_mode"),
                "doc_count": result.get("doc_count"),
                "crag_confidence": result.get("crag_confidence"),
                "verification_status": result.get("verification_status"),
                "pipeline_duration_ms": result.get("pipeline_duration_ms"),
            }
        )
        record_trace_index(
            get_redis(),
            trace_id=trace.trace_id,
            question=safe_question,
            status=str(result.get("status", "unknown")),
            llm_provider=result.get("llm_provider"),
            duration_ms=trace.duration_ms,
            query_route=result.get("query_route"),
            agent_metrics=result.get("agent_metrics"),
        )
        logger.info(
            "[query/sync] trace_id=%s status=%s duration_ms=%d",
            trace.trace_id,
            result.get("status"),
            trace.duration_ms,
        )
        result["trace_id"] = trace.trace_id
        return _json_safe(result)
    except asyncio.TimeoutError:
        trace.finish(error="pipeline_timeout")
        logger.warning(
            "[query/sync] trace_id=%s exceeded %ss SLA",
            trace.trace_id,
            sla_seconds,
        )
        raise HTTPException(
            status_code=504,
            detail={
                "status": "timeout",
                "message": (
                    f"Query exceeded {sla_seconds}s. Try a narrower question "
                    "or use streaming query for long-running graph/live retrieval."
                ),
            },
        ) from None
    except Exception as exc:
        trace.finish(error=str(exc))
        logger.exception("[query/sync] trace_id=%s failed", trace.trace_id)
        raise
    finally:
        flush_traces()


@app.post("/query/with-document")
async def query_with_document(
    question: str = Form(...),
    disease_filter: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    """Run pipeline with optional patient document (session-only, not stored)."""
    try:
        question = validate_user_query(
            question,
            max_length=get_settings().query_max_chars,
            field="question",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    pipeline = get_pipeline()
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    safe_question, emergency = _apply_query_input_guard(question, patient_mode=True)
    if emergency is not None:
        return _json_safe(emergency)

    patient_document_text = None
    patient_context = None
    if file and file.filename:
        raw = await file.read()
        parsed = parse_patient_document(
            raw,
            file.content_type or "application/octet-stream",
            file.filename,
        )
        patient_document_text = parsed.get("document_text") or None
        patient_context = parsed

    trace = QueryTrace.start(
        name=TRACE_NAME,
        input_data={"question": safe_question, "has_document": bool(file)},
    )
    try:
        result = await pipeline.run(
            query=safe_question,
            disease_filter=disease_filter,
            trace_id=trace.trace_id,
            patient_context=patient_context,
            patient_document_text=patient_document_text,
        )
        trace.finish(
            output={
                "status": result.get("status"),
                "query_route": result.get("query_route"),
            }
        )
        record_trace_index(
            get_redis(),
            trace_id=trace.trace_id,
            question=safe_question,
            status=str(result.get("status", "unknown")),
            llm_provider=result.get("llm_provider"),
            duration_ms=trace.duration_ms,
        )
        return _json_safe(result)
    except Exception as exc:
        trace.finish(error=str(exc))
        raise
    finally:
        flush_traces()


@app.post("/query")
async def query(request: QueryRequest):
    pipeline = get_pipeline()
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    safe_question, emergency = _apply_query_input_guard(
        request.question,
        patient_mode=bool(request.patient_mode),
    )
    if emergency is not None:
        async def emergency_stream():
            payload = _json_safe({**emergency, "trace_id": None})
            yield f"event: result\ndata: {json.dumps(payload)}\n\n"
            yield f"event: done\ndata: {json.dumps({})}\n\n"

        return StreamingResponse(emergency_stream(), media_type="text/event-stream")

    trace = QueryTrace.start(
        name="rare-disease-query-sse",
        input_data={"question": safe_question},
    )

    async def event_stream():
        result: dict | None = None
        try:
            async for event in pipeline.stream_events(
                query=safe_question,
                disease_filter=request.disease_filter,
                date_from=request.date_from,
                trace_id=trace.trace_id,
                patient_context=request.patient_context,
                patient_mode=request.patient_mode,
            ):
                event_type = event.get("type", "message")
                if event_type == "result":
                    result = event.get("payload") or {}
                    payload = _json_safe(result)
                    yield f"event: result\ndata: {json.dumps(payload)}\n\n"
                    continue
                if event_type == "error":
                    yield f"event: error\ndata: {json.dumps({'message': event.get('message', 'unknown')})}\n\n"
                    continue
                yield f"event: {event_type}\ndata: {json.dumps(_json_safe(event))}\n\n"

            if result is not None:
                trace.finish(
                    output={
                        "status": result.get("status"),
                        "llm_provider": result.get("llm_provider"),
                    }
                )
                record_trace_index(
                    get_redis(),
                    trace_id=trace.trace_id,
                    question=request.question,
                    status=str(result.get("status", "unknown")),
                    llm_provider=result.get("llm_provider"),
                    duration_ms=trace.duration_ms,
                )
            yield "event: done\ndata: {}\n\n"
        except Exception as exc:
            trace.finish(error=str(exc))
            yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"
        finally:
            flush_traces()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/v1/diagnose")
async def diagnose_phenotypes(request: DiagnoseRequest):
    from services.phenotype_matcher import match_differential

    top_k = min(max(request.top_k, 1), 20)
    return match_differential(request.symptoms, top_k=top_k)


@app.get("/trials/{disease}")
async def get_trials(
    disease: str,
    limit: int = Query(default=50, ge=1, le=200),
):
    return get_trials_for_disease(disease, limit=limit)


@app.post("/watchlist")
async def add_to_watchlist(request: WatchlistRequest):
    from services.disease_registry import is_catalog_disease, resolve_registry_hit
    from services.seed_loader import canonicalize_seed_name

    store = _require_redis()
    if not is_catalog_disease(request.disease_name) and not resolve_registry_hit(
        request.disease_name
    ):
        raise HTTPException(
            status_code=422,
            detail=f"'{request.disease_name}' is not in the rare-disease catalog",
        )
    canonical = canonicalize_seed_name(request.disease_name)
    _redis_call(lambda: store.add_to_watchlist(canonical, str(request.user_email)))
    return {"status": "subscribed", "disease": canonical, "email": request.user_email}


@app.get("/watchlist/diseases")
async def list_watchlist_diseases():
    store = _require_redis()
    return {"diseases": _redis_call(store.list_watchlist_summary)}


@app.get("/watchlist/subscriptions")
async def list_email_subscriptions(email: str):
    store = _require_redis()
    return {"email": email, "diseases": _redis_call(lambda: store.get_diseases_for_email(email))}


@app.get("/digest/{disease}")
async def get_digest(disease: str):
    store = _require_redis()
    digest = _redis_call(lambda: store.get_digest(disease))
    return {"disease": disease, "digest": digest}


@app.post("/digest/{disease}")
async def trigger_digest(disease: str, async_mode: bool = True):
    """Generate research digest (Celery by default; sync if async_mode=false)."""
    from services.seed_loader import canonicalize_seed_name, is_seed_disease

    canonical = canonicalize_seed_name(disease)
    if not is_seed_disease(canonical):
        raise HTTPException(status_code=400, detail="Disease not in 25 seed list")

    if async_mode:
        try:
            from scheduler.cron_jobs import digest_disease_task

            task = digest_disease_task.delay(canonical)
            return {"status": "queued", "disease": canonical, "task_id": task.id}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Celery unavailable: {exc}") from exc

    try:
        from scheduler.digest_jobs import run_weekly_digest

        result = run_weekly_digest(canonical)
        return {"status": "completed", "disease": canonical, "doc_count": result.get("doc_count", 0)}
    except redis.RedisError as exc:
        logger.warning("Redis unavailable during digest: %s", exc)
        raise HTTPException(status_code=503, detail=WATCHLIST_UNAVAILABLE) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ingest/{disease}")
async def trigger_ingest(disease: str, async_mode: bool = False):
    from services.ingest_service import ingest_seed_disease
    from services.seed_loader import is_seed_disease, canonicalize_seed_name

    canonical = canonicalize_seed_name(disease)
    if not is_seed_disease(canonical):
        raise HTTPException(status_code=400, detail="Disease not in 25 seed list")

    if async_mode:
        try:
            from scheduler.cron_jobs import ingest_disease_task

            task = ingest_disease_task.delay(canonical)
            return {"status": "queued", "disease": canonical, "task_id": task.id}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Celery unavailable: {exc}") from exc

    try:
        result = ingest_seed_disease(canonical)
        return {"status": "completed", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _graph_store_stats() -> dict:
    """Postgres entity graph counts (0 if unavailable)."""
    try:
        from db.postgres_client import PostgresStore

        store = PostgresStore()
        if not store.ping():
            return {
                "postgres_connected": False,
                "entity_nodes": 0,
                "entity_edges": 0,
            }
        return {
            "postgres_connected": True,
            "entity_nodes": store.count_graph_nodes(),
            "entity_edges": store.count_graph_edges(),
        }
    except Exception:
        return {
            "postgres_connected": False,
            "entity_nodes": 0,
            "entity_edges": 0,
        }


def _catalog_disease_count() -> int:
    try:
        from services.disease_registry import registry_count

        return registry_count()
    except Exception:
        return len(load_seed_diseases())


def _build_health_payload() -> dict:
    from config.settings import get_settings
    from observability.langfuse_client import is_tracing_enabled

    settings = get_settings()
    qdrant_ok, qdrant_count = qdrant_stats()
    graph = _graph_store_stats()
    redis_connected = False
    try:
        redis_connected = bool(get_redis() and get_redis().ping())
    except Exception:
        redis_connected = False

    langfuse_configured = is_tracing_enabled()
    status = "ok"
    if not qdrant_ok or not graph.get("postgres_connected"):
        status = "degraded"
    if not redis_connected:
        status = "degraded"

    return {
        "status": status,
        "chroma_docs": get_document_count(),
        "qdrant_points": qdrant_count,
        "qdrant_connected": qdrant_ok,
        "redis_connected": redis_connected,
        "langfuse_configured": langfuse_configured,
        "seed_diseases": len(load_seed_diseases()),
        "catalog_diseases": _catalog_disease_count(),
        **graph,
        "infra_layers": {
            "graph_retrieval_enabled": settings.graph_retrieval_enabled,
            "crag_enabled": settings.crag_enabled,
            "contextual_retrieval_enabled": settings.contextual_retrieval_enabled,
            "raptor_enabled": settings.raptor_enabled,
            "raptor_min_tokens": settings.raptor_min_tokens,
        },
    }


@app.get("/health")
async def health():
    from api.health_cache import get_cached_health

    return get_cached_health(_build_health_payload)
