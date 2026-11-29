# RareDiseaseInsight — API

Primary HTTP surface lives under `api/` (FastAPI + SSE for research briefs).

Typical endpoints (confirm against live OpenAPI `/docs`):

| Area | Notes |
|------|-------|
| Health | Readiness for API + vector stores |
| Query / chat | SSE stream of grounded research answers |
| Disease lookup | Cached disease answers when router allows |

Always treat responses as **research assistance**, not clinical advice.

For architecture detail see [architecture.md](architecture.md).
