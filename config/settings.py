"""
Central configuration loaded from environment variables.
Used by FastAPI, Celery, LangGraph orchestrator, and DB clients.
"""

import logging
import os
from functools import lru_cache
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def coerce_redis_url(url: str) -> str:
    """Upstash and most hosted Redis require TLS (rediss://)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "redis" and ("upstash" in host or parsed.port == 6380):
        upgraded = urlunparse(parsed._replace(scheme="rediss"))
        logger.warning(
            "REDIS_URL uses redis:// for a TLS host (%s); using rediss://",
            parsed.hostname,
        )
        return upgraded
    return url


class Settings:
    """Load API keys from .env on each instantiation (via cached get_settings)."""

    def __init__(self) -> None:
        self.anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.google_api_key: str = (
            os.getenv("GOOGLE_API_KEY", "")
            or os.getenv("GEMINI_API_KEY", "")
            or os.getenv("Gemini_API_KEY", "")
        )
        self.google_api_key_alt: str = os.getenv("GOOGLE_API_KEY2", "")
        self.hf_token: str = (
            os.getenv("HF_TOKEN", "")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
            or os.getenv("HUGGING_FACE_API_KEY", "")
        )
        self.your_email: str = os.getenv("YOUR_EMAIL", "")
        self.ncbi_api_key: str = os.getenv("NCBI_API_KEY", "")

        self.embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface")
        self.embedding_model: str = os.getenv(
            "EMBEDDING_MODEL", "NeuML/pubmedbert-base-embeddings"
        )
        self.openai_embedding_model: str = os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self.entity_normalizer_model: str = os.getenv(
            "ENTITY_NORMALIZER_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
        )

        self.qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
        self.qdrant_api_key: str = (
            os.getenv("QDRANT_API_KEY", "").strip().strip('"').strip("'")
        )
        self.qdrant_url_override: str = os.getenv("QDRANT_URL", "").strip().strip('"').strip("'")
        self.qdrant_collection: str = os.getenv(
            "QDRANT_COLLECTION", "rare_disease_corpus"
        )
        tls_env = os.getenv("QDRANT_USE_TLS", "").strip().lower()
        if tls_env in ("1", "true", "yes"):
            self.qdrant_use_tls: bool = True
        elif tls_env in ("0", "false", "no"):
            self.qdrant_use_tls = False
        else:
            # Cloud clusters require HTTPS; auto-detect from host or API key.
            self.qdrant_use_tls = bool(
                self.qdrant_api_key
                or "cloud.qdrant.io" in self.qdrant_host
                or self.qdrant_url_override.startswith("https://")
            )

        self.redis_url: str = coerce_redis_url(
            os.getenv("REDIS_URL", "redis://localhost:6379/0")
        )
        self.postgres_url: str = os.getenv(
            "POSTGRES_URL", "postgresql://rdi:rdi_pass@localhost:5432/rdi_db"
        )

        self.gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.hf_chat_model: str = os.getenv(
            "HF_CHAT_MODEL", "microsoft/Phi-3-mini-4k-instruct"
        )
        self.claude_model: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
        self.haiku_model: str = os.getenv("HAIKU_MODEL", "claude-3-5-haiku-20241022")
        self.openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "").strip().strip('"').strip("'")
        self.nvidia_base_url: str = (
            os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
            or "https://integrate.api.nvidia.com/v1"
        )
        self.nvidia_synthesis_model: str = os.getenv(
            "NVIDIA_SYNTHESIS_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"
        ).strip()
        self.nvidia_fast_model: str = os.getenv(
            "NVIDIA_FAST_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
        ).strip()
        self.html_cache_ttl: int = int(os.getenv("HTML_CACHE_TTL", str(7 * 24 * 3600)))

        self.evidence_verification_always_on: bool = os.getenv(
            "EVIDENCE_VERIFICATION_ALWAYS_ON", "true"
        ).lower() in ("1", "true", "yes")
        self.evidence_verification_confidence_threshold: float = float(
            os.getenv("EVIDENCE_VERIFICATION_CONFIDENCE_THRESHOLD", "0.85")
        )

        self.phase1_pubmed_live: bool = os.getenv("PHASE1_PUBMED_LIVE", "true").lower() in (
            "1",
            "true",
            "yes",
        )
        self.pubmed_max_results: int = int(os.getenv("PUBMED_MAX_RESULTS", "8"))
        self.pubmed_max_per_disease: int = int(
            os.getenv("PUBMED_MAX_PER_DISEASE", "250")
        )
        self.chunk_size_tokens: int = int(os.getenv("CHUNK_SIZE_TOKENS", "400"))
        self.chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))
        self.disease_match_max_distance: float = float(
            os.getenv("DISEASE_MATCH_MAX_DISTANCE", "0.85")
        )
        self.corpus_mode: str = os.getenv("CORPUS_MODE", "hybrid").strip().lower()
        self.qdrant_requires_featured: bool = os.getenv(
            "QDRANT_REQUIRES_FEATURED", "true"
        ).lower() in ("1", "true", "yes")
        self.seed_only_mode: bool = os.getenv("SEED_ONLY_MODE", "false").lower() in (
            "1",
            "true",
            "yes",
        )

        self.langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
        self.langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
        self.langfuse_host: str = (
            os.getenv("LANGFUSE_HOST", "")
            or os.getenv("LANGFUSE_BASE_URL", "")
            or "https://cloud.langfuse.com"
        )
        self.langfuse_project_id: str = os.getenv("LANGFUSE_PROJECT_ID", "")
        self.langfuse_release: str = os.getenv("LANGFUSE_RELEASE", "")
        self.langfuse_environment: str = os.getenv(
            "LANGFUSE_TRACING_ENVIRONMENT", os.getenv("LANGFUSE_ENVIRONMENT", "")
        )
        langfuse_enabled_env = os.getenv("LANGFUSE_ENABLED", "").strip().lower()
        if langfuse_enabled_env in ("0", "false", "no"):
            self.langfuse_enabled = False
        else:
            self.langfuse_enabled = bool(
                self.langfuse_public_key and self.langfuse_secret_key
            )

        self.admin_api_key: str = os.getenv("ADMIN_API_KEY", "")

        self.crag_enabled: bool = os.getenv("CRAG_ENABLED", "true").lower() in (
            "1",
            "true",
            "yes",
        )
        self.crag_confidence_threshold: float = float(
            os.getenv("CRAG_CONFIDENCE_THRESHOLD", "0.55")
        )
        self.crag_abstain_margin: float = float(os.getenv("CRAG_ABSTAIN_MARGIN", "0.08"))
        self.crag_llm_grade: bool = os.getenv("CRAG_LLM_GRADE", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.crag_max_corrective_loops: int = int(
            os.getenv("CRAG_MAX_CORRECTIVE_LOOPS", "2")
        )
        self.contextual_retrieval_enabled: bool = os.getenv(
            "CONTEXTUAL_RETRIEVAL_ENABLED", "false"
        ).lower() in ("1", "true", "yes")
        self.raptor_enabled: bool = os.getenv("RAPTOR_ENABLED", "true").lower() in (
            "1",
            "true",
            "yes",
        )
        self.raptor_min_tokens: int = int(os.getenv("RAPTOR_MIN_TOKENS", "1500"))
        self.graph_retrieval_enabled: bool = os.getenv(
            "GRAPH_RETRIEVAL_ENABLED", "true"
        ).lower() in ("1", "true", "yes")

        self.scraper_agent_enabled: bool = os.getenv(
            "SCRAPER_AGENT_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.scraper_max_urls: int = int(os.getenv("SCRAPER_MAX_URLS", "3"))
        self.research_agent_enabled: bool = os.getenv(
            "RESEARCH_AGENT_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.research_live_fetch: bool = os.getenv(
            "RESEARCH_LIVE_FETCH", "true"
        ).lower() in ("1", "true", "yes")
        self.evidence_verification_relevance_check: bool = os.getenv(
            "EVIDENCE_VERIFICATION_RELEVANCE_CHECK", "true"
        ).lower() in ("1", "true", "yes")
        self.evidence_verification_claim_verify: bool = os.getenv(
            "EVIDENCE_VERIFICATION_CLAIM_VERIFY", "false"
        ).lower() in ("1", "true", "yes")
        self.evidence_verification_claim_verify_max_sentences: int = int(
            os.getenv("EVIDENCE_VERIFICATION_CLAIM_VERIFY_MAX_SENTENCES", "40")
        )
        self.intent_planner_enabled: bool = os.getenv(
            "INTENT_PLANNER_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.intent_planner_confidence_threshold: float = float(
            os.getenv("INTENT_PLANNER_CONFIDENCE_THRESHOLD", "0.65")
        )
        self.synthesis_preferred_provider: str = os.getenv(
            "SYNTHESIS_PREFERRED_PROVIDER", "anthropic"
        ).strip().lower()
        self.synthesis_prefer_fast: bool = os.getenv(
            "SYNTHESIS_PREFER_FAST", "true"
        ).lower() in ("1", "true", "yes")
        self.cached_route_light_research: bool = os.getenv(
            "CACHED_ROUTE_LIGHT_RESEARCH", "true"
        ).lower() in ("1", "true", "yes")
        self.cached_route_skip_evidence_verification: bool = os.getenv(
            "CACHED_ROUTE_SKIP_EVIDENCE_VERIFICATION", "true"
        ).lower() in ("1", "true", "yes")
        self.query_latency_sla_seconds: int = int(
            os.getenv("QUERY_LATENCY_SLA_SECONDS", "60")
        )
        self.query_max_chars: int = int(os.getenv("QUERY_MAX_CHARS", "2000"))
        self.eligibility_llm_parse: bool = os.getenv(
            "ELIGIBILITY_LLM_PARSE", "false"
        ).lower() in ("1", "true", "yes")
        self.clinical_eligibility_llm_cap: int = int(
            os.getenv("CLINICAL_ELIGIBILITY_LLM_CAP", "12")
        )
        self.clinical_trial_fetch_limit: int = int(
            os.getenv("CLINICAL_TRIAL_FETCH_LIMIT", "50")
        )
        self.llm_mock_mode: bool = os.getenv("LLM_MOCK_MODE", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        # "" = normal .env providers; "cursor" = injected handler (see tools/cursor_llm_adapter.py)
        self.llm_adapter: str = os.getenv("LLM_ADAPTER", "").strip().lower()

        self.jev_api_key: str = (
            os.getenv("JEV_API_KEY", "").strip()
            or os.getenv("LAYA_API_KEY", "").strip()
        )
        self.jev_base_url: str = (
            os.getenv("JEV_BASE_URL", "").strip()
            or os.getenv("LAYA_BASE_URL", "").strip()
            or "https://jevtypesafeai.com/api/v1"
        )
        # TypeSafe hosted: "decide". Laya Studio / self-host Jev-compat: "v1/systemone".
        self.jev_api_path: str = (
            os.getenv("JEV_API_PATH", "").strip()
            or os.getenv("LAYA_API_PATH", "").strip()
            or "decide"
        )
        self.jev_model: str = os.getenv("JEV_MODEL", "jev-latest").strip()
        self.jev_enabled: bool = os.getenv("JEV_ENABLED", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.jev_planner: bool = os.getenv("JEV_PLANNER", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.jev_crag_grade: bool = os.getenv("JEV_CRAG_GRADE", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.jev_evidence_verification_entailment: bool = os.getenv(
            "JEV_EVIDENCE_VERIFICATION_ENTAILMENT", "false"
        ).lower() in ("1", "true", "yes")
        self.jev_trial_fit: bool = os.getenv("JEV_TRIAL_FIT", "false").lower() in (
            "1",
            "true",
            "yes",
        )
        self.jev_emergency_abstain_threshold: float = float(
            os.getenv("JEV_EMERGENCY_ABSTAIN_THRESHOLD", "0.65")
        )
        self.jev_trial_batch_size: int = int(os.getenv("JEV_TRIAL_BATCH_SIZE", "8"))
        self.qdrant_hybrid_enabled: bool = os.getenv(
            "QDRANT_HYBRID_ENABLED", "false"
        ).lower() in ("1", "true", "yes")
        self.qdrant_hybrid_collection: str = os.getenv(
            "QDRANT_HYBRID_COLLECTION", ""
        ).strip()
        self.research_async_connectors: bool = os.getenv(
            "RESEARCH_ASYNC_CONNECTORS", "true"
        ).lower() in ("1", "true", "yes")

        self.input_guard_enabled: bool = os.getenv(
            "INPUT_GUARD_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.emergency_bypass_enabled: bool = os.getenv(
            "EMERGENCY_BYPASS_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.prompt_injection_block: bool = os.getenv(
            "PROMPT_INJECTION_BLOCK", "true"
        ).lower() in ("1", "true", "yes")
        self.crag_min_chunks: int = int(os.getenv("CRAG_MIN_CHUNKS", "2"))
        self.scrape_host_allowlist: str = os.getenv(
            "SCRAPE_HOST_ALLOWLIST",
            "orpha.net,rarediseases.org,clinicaltrials.gov,ncbi.nlm.nih.gov,fda.gov,nord.org",
        )

    @property
    def allowed_scrape_hosts(self) -> frozenset[str]:
        parts = [h.strip().lower() for h in self.scrape_host_allowlist.split(",") if h.strip()]
        return frozenset(parts)

    @property
    def qdrant_url(self) -> str:
        if self.qdrant_url_override:
            return self.qdrant_url_override
        scheme = "https" if self.qdrant_use_tls else "http"
        return f"{scheme}://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def qdrant_is_cloud(self) -> bool:
        return bool(
            self.qdrant_api_key
            or "cloud.qdrant.io" in self.qdrant_host
            or "cloud.qdrant.io" in self.qdrant_url_override
        )

    def gemini_api_keys(self) -> list[str]:
        """All configured Gemini/Google keys, deduplicated."""
        keys: list[str] = []
        seen: set[str] = set()
        for key in (self.google_api_key, self.google_api_key_alt):
            if not key or not key.strip():
                continue
            k = key.strip()
            lower = k.lower()
            if lower.startswith("your-"):
                continue
            if k not in seen:
                seen.add(k)
                keys.append(k)
        return keys


@lru_cache
def get_settings() -> Settings:
    load_dotenv(override=True)
    return Settings()


settings = get_settings()
