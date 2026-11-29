"""Shared FastAPI dependencies and app singletons."""

from __future__ import annotations

from db.redis_client import RedisStore
from pipelines.rag_pipeline import RAGPipeline

_redis: RedisStore | None = None
_pipeline: RAGPipeline | None = None


def set_redis(store: RedisStore | None) -> None:
    global _redis
    _redis = store


def get_redis() -> RedisStore | None:
    return _redis


def set_pipeline(pipeline: RAGPipeline | None) -> None:
    global _pipeline
    _pipeline = pipeline


def get_pipeline() -> RAGPipeline | None:
    return _pipeline
