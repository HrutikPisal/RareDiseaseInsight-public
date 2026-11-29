"""
MonitorAgent — DEPRECATED. Use scheduler/digest_jobs.py instead.

Scheduled monitoring is a Celery service that re-runs Retrieval + Synthesis.
No separate agent identity is needed.
"""

import logging
import warnings
from typing import Any

logger = logging.getLogger(__name__)


class MonitorAgent:
    """Deprecated — monitoring is a scheduled service, not an agent."""

    def __init__(self):
        warnings.warn(
            "MonitorAgent is deprecated; use scheduler/digest_jobs.py.",
            DeprecationWarning,
            stacklevel=2,
        )

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        disease_name = state.get("disease_name", "")
        logger.info("[MonitorAgent] Deprecated no-op for: %s", disease_name)
        state["alerts"] = []
        return state

    def check_all_watchlists(self):
        from scheduler.digest_jobs import run_all_watchlist_digests

        run_all_watchlist_digests()
