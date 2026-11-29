"""Agent plan and QA gate for cached definitional route (F3 perf)."""

from __future__ import annotations

from config.settings import get_settings
from services.agent_allocator import allocate_agents


def test_cached_route_light_disables_crag_by_default():
    settings = get_settings()
    plan = allocate_agents("cached_disease_answer", disease_resolved=True)
    if settings.cached_route_light_research:
        assert plan.run_crag is False
        assert plan.run_scraper is False
        assert plan.synthesis_mode == "definitional"
