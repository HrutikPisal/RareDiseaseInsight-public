"""Per-agent performance metrics capture and benchmark aggregation."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

_pipeline_metrics: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "pipeline_agent_metrics", default=None
)


def start_pipeline_metrics() -> list[dict[str, Any]]:
    """Begin collecting agent metrics for the current pipeline run."""
    buf: list[dict[str, Any]] = []
    _pipeline_metrics.set(buf)
    return buf


def get_pipeline_metrics() -> list[dict[str, Any]]:
    buf = _pipeline_metrics.get()
    return list(buf) if buf else []


def clear_pipeline_metrics() -> None:
    _pipeline_metrics.set(None)


@dataclass
class AgentRunMetrics:
    agent: str
    duration_ms: int
    success: bool = True
    skipped: bool = False
    llm_model: str | None = None
    llm_provider: str | None = None
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@contextmanager
def instrument_agent_run(
    agent_name: str,
    *,
    llm_model: str | None = None,
    llm_provider: str | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Context manager for agent runs — yields mutable metrics dict, records on exit.

    Usage:
        with instrument_agent_run("ResearchAgent") as meta:
            ...
            meta["chunk_count"] = 12
    """
    from config.agent_models import model_for_agent

    if llm_model is None and llm_provider is None:
        llm_model, llm_provider = model_for_agent(agent_name)

    meta: dict[str, Any] = {}
    started = time.perf_counter()
    success = True
    skipped = False
    error: str | None = None

    try:
        yield meta
        skipped = bool(meta.pop("_skipped", False))
    except Exception as exc:
        success = False
        error = str(exc)[:500]
        raise
    finally:
        duration_ms = int((time.perf_counter() - started) * 1000)
        run = AgentRunMetrics(
            agent=agent_name,
            duration_ms=duration_ms,
            success=success,
            skipped=skipped,
            llm_model=str(llm_model) if llm_model else None,
            llm_provider=str(llm_provider) if llm_provider else None,
            error=error,
            metrics=meta,
        )
        _persist_run(run)


def _persist_run(run: AgentRunMetrics) -> None:
    payload = run.to_dict()
    buf = _pipeline_metrics.get()
    if buf is not None:
        buf.append(payload)
    try:
        from observability.metrics_store import MetricsStore

        MetricsStore().record_agent_run(run)
    except Exception:
        pass


def aggregate_benchmarks(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute p50/p95 latency, success rate, and agent-specific quality means."""
    if not runs:
        return {"agents": {}, "total_runs": 0}

    by_agent: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        agent = r.get("agent", "unknown")
        if agent == "QAAgent":
            agent = "EvidenceVerificationAgent"
        by_agent.setdefault(agent, []).append(r)

    agents_summary: dict[str, Any] = {}
    for agent, agent_runs in by_agent.items():
        latencies = sorted(int(x.get("duration_ms", 0)) for x in agent_runs)
        n = len(latencies)
        success = sum(1 for x in agent_runs if x.get("success") and not x.get("skipped"))
        skipped = sum(1 for x in agent_runs if x.get("skipped"))

        def percentile(vals: list[int], p: float) -> int:
            if not vals:
                return 0
            idx = min(int(len(vals) * p), len(vals) - 1)
            return vals[idx]

        quality: dict[str, float] = {}
        if agent == "ResearchAgent":
            counts = [
                x.get("metrics", {}).get("merged_count", 0)
                for x in agent_runs
                if not x.get("skipped")
            ]
            if counts:
                quality["avg_merged_chunks"] = round(sum(counts) / len(counts), 2)
        elif agent == "ClinicalAgent":
            scores = [
                x.get("metrics", {}).get("top_match_score", 0)
                for x in agent_runs
                if not x.get("skipped")
            ]
            if scores:
                quality["avg_top_match_score"] = round(sum(scores) / len(scores), 3)
            trials = [
                x.get("metrics", {}).get("trial_count", 0)
                for x in agent_runs
                if not x.get("skipped")
            ]
            if trials:
                quality["avg_trials_surfaced"] = round(sum(trials) / len(trials), 2)
        elif agent == "EvidenceVerificationAgent":
            rates = [
                x.get("metrics", {}).get("hallucination_rate", 0)
                for x in agent_runs
                if not x.get("skipped")
            ]
            if rates:
                quality["avg_hallucination_rate"] = round(sum(rates) / len(rates), 4)
            quality["hallucination_target"] = 0.02

        models = list({x.get("llm_model") for x in agent_runs if x.get("llm_model")})

        agents_summary[agent] = {
            "runs": n,
            "success_rate": round(success / n, 3) if n else 0,
            "skip_rate": round(skipped / n, 3) if n else 0,
            "latency_ms": {
                "p50": percentile(latencies, 0.5),
                "p95": percentile(latencies, 0.95),
                "max": latencies[-1] if latencies else 0,
            },
            "llm_models": models,
            "quality": quality,
        }

    return {
        "total_runs": len(runs),
        "agents": agents_summary,
    }
