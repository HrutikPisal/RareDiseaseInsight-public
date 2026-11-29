"""Redis-backed rolling store for agent performance metrics."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from db.redis_client import RedisStore
from observability.agent_metrics import AgentRunMetrics, aggregate_benchmarks

logger = logging.getLogger(__name__)

AGENT_RUNS_PREFIX = "rdi:metrics:agent:"
AGENT_RUNS_MAX = 500
BENCHMARK_REPORT_KEY = "rdi:metrics:benchmark:latest"


class MetricsStore:
    def __init__(self, redis: RedisStore | None = None):
        self._redis = redis or RedisStore()

    def _runs_key(self, agent: str) -> str:
        return f"{AGENT_RUNS_PREFIX}{agent}"

    def record_agent_run(self, run: AgentRunMetrics) -> None:
        payload = run.to_dict()
        payload["recorded_at"] = int(time.time())
        key = self._runs_key(run.agent)
        try:
            self._redis.client.lpush(key, json.dumps(payload))
            self._redis.client.ltrim(key, 0, AGENT_RUNS_MAX - 1)
        except Exception as exc:
            logger.debug("[metrics_store] record failed: %s", exc)

    def get_agent_runs(self, agent: str, limit: int = 100) -> list[dict[str, Any]]:
        try:
            raw = self._redis.client.lrange(self._runs_key(agent), 0, max(limit - 1, 0))
            return [json.loads(x) for x in raw]
        except Exception:
            return []

    def get_all_recent_runs(self, limit_per_agent: int = 50) -> list[dict[str, Any]]:
        agents = (
            "ResearchAgent",
            "ClinicalAgent",
            "EvidenceVerificationAgent",
            "QAAgent",
            "Synthesis",
        )
        runs: list[dict[str, Any]] = []
        for agent in agents:
            runs.extend(self.get_agent_runs(agent, limit=limit_per_agent))
        runs.sort(key=lambda x: x.get("recorded_at", 0), reverse=True)
        return runs

    def compute_rollup(self) -> dict[str, Any]:
        runs = self.get_all_recent_runs(limit_per_agent=100)
        return aggregate_benchmarks(runs)

    def store_benchmark_report(self, report: dict[str, Any]) -> None:
        try:
            self._redis.client.set(
                BENCHMARK_REPORT_KEY,
                json.dumps({**report, "stored_at": int(time.time())}),
            )
        except Exception as exc:
            logger.debug("[metrics_store] benchmark store failed: %s", exc)

    def get_benchmark_report(self) -> dict[str, Any] | None:
        try:
            raw = self._redis.client.get(BENCHMARK_REPORT_KEY)
            return json.loads(raw) if raw else None
        except Exception:
            return None
