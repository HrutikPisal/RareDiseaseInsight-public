"""
Celery worker + Beat tasks for ingest, digests, and cache maintenance.

Broker/backend: REDIS_URL (Upstash rediss:// or local redis://).
Upstash uses a single DB — broker and result backend share the URL with key prefixes.
"""

from __future__ import annotations

import logging
import os
import ssl

from celery import Celery
from celery.schedules import crontab
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


def _redis_ssl_options() -> dict | None:
    if REDIS_URL.startswith("rediss://"):
        return {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    return None


_ssl = _redis_ssl_options()

celery_app = Celery(
    "rare_disease_scheduler",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["scheduler.cron_jobs"],
)

celery_app.conf.update(
    timezone="UTC",
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    result_backend_transport_options={"global_keyprefix": "rdi_celery_result_"},
    broker_transport_options={"global_keyprefix": "rdi_celery_broker_"},
)

# Windows does not support prefork; use solo pool when workers start without --pool.
import sys

if sys.platform == "win32":
    celery_app.conf.worker_pool = "solo"

if _ssl:
    celery_app.conf.broker_use_ssl = _ssl
    celery_app.conf.redis_backend_use_ssl = _ssl

celery_app.conf.beat_schedule = {
    "scrape-all-sources-nightly": {
        "task": "scheduler.cron_jobs.scrape_all_sources",
        "schedule": crontab(hour=2, minute=0),
    },
    "check-watchlists": {
        "task": "scheduler.cron_jobs.check_watchlists",
        "schedule": crontab(minute=0, hour="*/6"),
    },
    "generate-weekly-digests": {
        "task": "scheduler.cron_jobs.generate_weekly_digests",
        "schedule": crontab(hour=6, minute=0, day_of_week="monday"),
    },
    "cleanup-stale-cache": {
        "task": "scheduler.cron_jobs.cleanup_stale_cache",
        "schedule": crontab(hour=3, minute=0, day_of_week="sunday"),
    },
}


@celery_app.task(name="scheduler.cron_jobs.ping")
def ping_task() -> dict:
    """Lightweight task for broker/worker health checks."""
    return {"status": "ok", "service": "rare_disease_scheduler"}


@celery_app.task(name="scheduler.cron_jobs.ingest_disease", bind=True, max_retries=2)
def ingest_disease_task(self, disease_name: str, query_intent: str = ""):
    """Manual / API-triggered prevector ingest for a seed disease."""
    logger.info("[celery] Ingesting disease: %s", disease_name)
    try:
        from services.ingest_service import ingest_seed_disease

        result = ingest_seed_disease(disease_name)
        return result
    except Exception as exc:
        logger.error("[celery] ingest_disease failed: %s", exc)
        raise self.retry(exc=exc, countdown=60) from exc


@celery_app.task(name="scheduler.cron_jobs.digest_disease", bind=True, max_retries=1)
def digest_disease_task(self, disease_name: str):
    """Generate and store a research digest for one watchlisted disease."""
    logger.info("[celery] Generating digest for: %s", disease_name)
    try:
        from scheduler.digest_jobs import run_weekly_digest

        return run_weekly_digest(disease_name)
    except Exception as exc:
        logger.error("[celery] digest_disease failed: %s", exc)
        raise self.retry(exc=exc, countdown=120) from exc


@celery_app.task(name="scheduler.cron_jobs.scrape_all_sources", bind=True, max_retries=3)
def scrape_all_sources(self):
    """Nightly: re-ingest all watchlisted seed diseases."""
    logger.info("[cron] Starting nightly ingest for watchlisted diseases")
    try:
        from db.redis_client import RedisStore

        diseases = RedisStore().get_all_watchlisted_diseases()
        queued = 0
        for disease in diseases:
            ingest_disease_task.delay(disease)
            queued += 1
        return {"queued": queued, "diseases": diseases}
    except Exception as exc:
        logger.error("[cron] scrape_all_sources failed: %s", exc)
        raise self.retry(exc=exc, countdown=300) from exc


@celery_app.task(name="scheduler.cron_jobs.check_watchlists")
def check_watchlists():
    """Every 6h: run digests for all watchlisted diseases (digest_jobs service)."""
    logger.info("[cron] Running watchlist digest check")
    from scheduler.digest_jobs import run_all_watchlist_digests

    count = run_all_watchlist_digests()
    return {"digests_run": count}


@celery_app.task(name="scheduler.cron_jobs.generate_weekly_digests")
def generate_weekly_digests():
    """Weekly: same as check_watchlists — digest_jobs is the canonical path."""
    logger.info("[cron] Generating weekly research digests")
    from scheduler.digest_jobs import run_all_watchlist_digests

    count = run_all_watchlist_digests()
    return {"digests_run": count}


@celery_app.task(name="scheduler.cron_jobs.cleanup_stale_cache")
def cleanup_stale_cache():
    logger.info("[cron] Cleaning up stale Redis cache entries")
    from db.redis_client import RedisStore

    removed = RedisStore().cleanup_stale_cache()
    logger.info("[cron] Removed %d stale cache keys", removed)
    return {"removed": removed}
