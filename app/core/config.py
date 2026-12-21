"""Centralized application configuration via pydantic-settings.

All environment-driven configuration lives here. Do not use os.getenv()
elsewhere in the codebase.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    PRODUCTION = "production"


#: The local-development default DB password; rejected outright in production.
_DEFAULT_POSTGRES_PASSWORD = "documesh"  # noqa: S105


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "documesh"
    APP_ENV: Environment = Environment.LOCAL
    API_V1_PREFIX: str = "/api/v1"
    LOG_LEVEL: str = "INFO"
    # Comma-separated list of allowed CORS origins for browser clients.
    # Default is empty (no cross-origin access); set explicit origins in production.
    # In local/test an empty list falls back to permissive "*" (see create_app).
    CORS_ALLOW_ORIGINS: str = ""
    # When true, /docs and /redoc are served. Always off in production.
    EXPOSE_API_DOCS: bool = True

    # PostgreSQL
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "documesh"
    POSTGRES_USER: str = "documesh"
    # noqa: S105 - local development default, overridden by env in real deployments
    POSTGRES_PASSWORD: str = _DEFAULT_POSTGRES_PASSWORD  # noqa: S105

    # Optional explicit URL. When empty it is derived from the fields above.
    DATABASE_URL: str = ""

    # Connection pool
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30

    # Rate limiting. Rates use slowapi/limits format: "count/period".
    # Applies per remote IP. Set to empty string to disable.
    RATE_LIMIT_DEFAULT: str = "60/minute"
    RATE_LIMIT_INGESTION: str = "20/minute"
    RATE_LIMIT_SEARCH: str = "60/minute"
    RATE_LIMIT_QUERY: str = "30/minute"

    # Maximum HTTP request body size enforced at the ASGI layer, before parsing.
    # Larger than MAX_DOCUMENT_SIZE_BYTES to accommodate JSON overhead / metadata.
    MAX_REQUEST_BODY_BYTES: int = 2_097_152  # 2 MiB

    # Documents / ingestion
    MAX_DOCUMENT_SIZE_BYTES: int = 512_000  # 500 KiB of UTF-8 content
    MAX_CHUNKS_PER_DOCUMENT: int = 2_000
    MAX_PAGE_LIMIT: int = 100

    # Character-based chunking (units are characters, not tokens)
    CHUNK_SIZE_CHARS: int = 1_200
    CHUNK_OVERLAP_CHARS: int = 150

    # Ingestion worker (Step 3)
    INGESTION_WORKER_POLL_INTERVAL_SECONDS: float = 1.0
    INGESTION_JOB_MAX_ATTEMPTS: int = 5
    INGESTION_JOB_RETRY_BASE_SECONDS: int = 5
    # How long a worker owns a claimed job before it is considered orphaned.
    # Must comfortably exceed the slowest expected ingestion.
    INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS: int = 300
    # How often the worker scans for jobs whose worker died mid-processing.
    INGESTION_WORKER_RECOVERY_INTERVAL_SECONDS: float = 30.0

    # Embeddings (Step 4)
    # ``fake`` keeps a fresh clone runnable with no credentials. Set to
    # ``openai`` and supply EMBEDDING_API_KEY for real vectors.
    EMBEDDING_PROVIDER: Literal["fake", "openai"] = "fake"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_TIMEOUT_SECONDS: float = 30.0
    # Never commit a real key; provide it through the environment.
    EMBEDDING_API_KEY: str = ""  # noqa: S105
    EMBEDDING_BASE_URL: str = "https://api.openai.com/v1"

    # Retrieval / semantic search (Step 5).
    # ``SEARCH_DEFAULT_TOP_K`` is used when the client omits ``top_k``;
    # ``SEARCH_MAX_TOP_K`` is a hard ceiling that no request may exceed, so a
    # public caller can never ask for an unbounded result set.
    SEARCH_DEFAULT_TOP_K: int = 5
    SEARCH_MAX_TOP_K: int = 50
    # Reject absurdly long queries before paying for an embedding call.
    SEARCH_MAX_QUERY_LENGTH: int = 2_000

    # Hybrid retrieval (Step 6).
    # Each retriever fetches ``top_k * HYBRID_CANDIDATE_MULTIPLIER`` candidates
    # before Reciprocal Rank Fusion trims back to ``top_k``. More candidates let
    # each list contribute signal beyond the ones that would already win alone.
    HYBRID_CANDIDATE_MULTIPLIER: int = 4
    # RRF dampening constant (Cormack et al.); 60 is the widely used default.
    # Larger => flatter contribution curve; smaller => top ranks dominate more.
    RRF_K: int = 60

    # Reranking (Step 7). A cross-encoder reranker rescores the RRF-ordered
    # candidate set before the final top_k is returned. Only ``hybrid_rerank``
    # mode reranks; ``semantic``/``lexical``/``hybrid`` are unaffected.
    # ``fake`` keeps a fresh clone runnable with no credentials. Set to
    # ``cohere`` and supply RERANK_API_KEY for a real cross-encoder.
    RERANK_PROVIDER: Literal["fake", "cohere"] = "fake"
    RERANK_MODEL: str = "fake-reranker"
    # How many hybrid candidates are passed to the reranker. Bounded so the
    # (expensive) rerank call never sees the whole corpus and never fewer than
    # top_k. Also a hard ceiling on any per-request candidate count.
    RERANK_CANDIDATE_LIMIT: int = 20
    # Upper bound for a single rerank provider call.
    RERANK_TIMEOUT_SECONDS: float = 10.0
    # If the reranker is unavailable (transient), return the RRF ordering instead
    # of failing the request. Always logged; never a silent degradation.
    RERANK_FALLBACK_TO_RRF: bool = True
    # Never commit a real key; provide it through the environment.
    RERANK_API_KEY: str = ""  # noqa: S105
    RERANK_BASE_URL: str = "https://api.cohere.com"

    # Context assembly + prompt construction (Step 8). The final reranked chunks
    # are converted into a *bounded* context block for a future LLM. Budgets are
    # deliberately conservative; higher-ranked chunks win when they are exceeded.
    MAX_CONTEXT_CHUNKS: int = 8
    # Hard character budget for the concatenated source content. Character counts
    # are deterministic (no tokenizer dependency) and roughly track token cost.
    MAX_CONTEXT_CHARACTERS: int = 6_000
    # Optional ceiling on the rendered context block (labels + metadata + content).
    # Guards against pathological metadata even when content fits the budget.
    MAX_CONTEXT_PROMPT_CHARACTERS: int = 12_000

    # LLM answer generation (Step 9). A provider-independent generation step turns
    # the assembled prompt into a grounded answer. ``fake`` keeps a fresh clone and
    # the test suite runnable with no credentials; ``gemini`` uses the Gemini API.
    # Only the ``/query`` flow generates; retrieval/search never needs a key.
    LLM_PROVIDER: Literal["fake", "gemini"] = "fake"
    LLM_MODEL: str = "gemini-2.0-flash"
    # Never commit a real key; provide it through the environment.
    LLM_API_KEY: str = ""  # noqa: S105
    # Hard ceiling on a single generation call; a call may never hang.
    LLM_TIMEOUT_SECONDS: float = 30.0
    # Bound the completion size (maps to the provider's max-output-tokens control).
    LLM_MAX_OUTPUT_TOKENS: int = 1_024
    # Conservative for factual RAG answers — high temperature invites invention.
    LLM_TEMPERATURE: float = 0.2
    # A single bounded retry for *transient* failures (timeout/429/5xx) only.
    LLM_MAX_RETRIES: int = 1
    # Deterministic message returned when there is no usable retrieved context;
    # the LLM is not called in that case (no hallucination).
    LLM_INSUFFICIENT_CONTEXT_MESSAGE: str = (
        "I don't have enough information in the indexed documents to answer this."
    )

    # Citations, streaming, evaluation (Step 10).
    # Simple prompt version identifier for reproducibility/evaluation.
    RAG_PROMPT_VERSION: str = "v1"
    # SSE output safety cap: stop streaming a runaway completion past this many
    # characters even if the provider would keep going.
    LLM_MAX_STREAM_CHARACTERS: int = 16_000
    # Abort a stream if no chunk arrives for this long (mid-stream stall guard).
    LLM_STREAM_IDLE_TIMEOUT_SECONDS: float = 30.0
    # When true, citations to labels that were never supplied are stripped (a
    # ``citation_violations`` list reports them); when false, such answers are
    # rejected with a 502. Fabricated refs are never silently kept either way.
    CITATION_STRIP_FABRICATED: bool = True

    @model_validator(mode="after")
    def validate_chunk_config(self) -> Settings:
        if self.CHUNK_SIZE_CHARS <= 0:
            raise ValueError("CHUNK_SIZE_CHARS must be > 0")
        if self.CHUNK_OVERLAP_CHARS < 0:
            raise ValueError("CHUNK_OVERLAP_CHARS must be >= 0")
        if self.CHUNK_OVERLAP_CHARS >= self.CHUNK_SIZE_CHARS:
            raise ValueError("CHUNK_OVERLAP_CHARS must be < CHUNK_SIZE_CHARS")
        if self.MAX_DOCUMENT_SIZE_BYTES <= 0:
            raise ValueError("MAX_DOCUMENT_SIZE_BYTES must be > 0")
        if self.MAX_CHUNKS_PER_DOCUMENT <= 0:
            raise ValueError("MAX_CHUNKS_PER_DOCUMENT must be > 0")
        if self.INGESTION_JOB_MAX_ATTEMPTS < 1:
            raise ValueError("INGESTION_JOB_MAX_ATTEMPTS must be >= 1")
        if self.INGESTION_JOB_RETRY_BASE_SECONDS < 0:
            raise ValueError("INGESTION_JOB_RETRY_BASE_SECONDS must be >= 0")
        if self.INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS < 1:
            raise ValueError("INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS must be >= 1")
        if self.INGESTION_WORKER_POLL_INTERVAL_SECONDS <= 0:
            raise ValueError("INGESTION_WORKER_POLL_INTERVAL_SECONDS must be > 0")

        # Embedding configuration must fail fast, never fall back silently.
        if self.EMBEDDING_DIMENSION <= 0:
            raise ValueError("EMBEDDING_DIMENSION must be > 0")
        if self.EMBEDDING_BATCH_SIZE < 1:
            raise ValueError("EMBEDDING_BATCH_SIZE must be >= 1")
        if self.EMBEDDING_TIMEOUT_SECONDS <= 0:
            raise ValueError("EMBEDDING_TIMEOUT_SECONDS must be > 0")
        if not self.EMBEDDING_MODEL.strip():
            raise ValueError("EMBEDDING_MODEL must not be blank")
        if self.EMBEDDING_PROVIDER == "openai" and not self.EMBEDDING_API_KEY:
            raise ValueError(
                "EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=openai"
            )

        # Retrieval bounds must be sane and internally consistent.
        if self.SEARCH_DEFAULT_TOP_K < 1:
            raise ValueError("SEARCH_DEFAULT_TOP_K must be >= 1")
        if self.SEARCH_MAX_TOP_K < 1:
            raise ValueError("SEARCH_MAX_TOP_K must be >= 1")
        if self.SEARCH_DEFAULT_TOP_K > self.SEARCH_MAX_TOP_K:
            raise ValueError("SEARCH_DEFAULT_TOP_K must be <= SEARCH_MAX_TOP_K")
        if self.SEARCH_MAX_QUERY_LENGTH < 1:
            raise ValueError("SEARCH_MAX_QUERY_LENGTH must be >= 1")

        # Hybrid retrieval must have a sane candidate expansion and RRF constant.
        if self.HYBRID_CANDIDATE_MULTIPLIER < 1:
            raise ValueError("HYBRID_CANDIDATE_MULTIPLIER must be >= 1")
        if self.RRF_K < 1:
            raise ValueError("RRF_K must be >= 1")

        # Reranking configuration must fail fast, never fall back silently on a
        # misconfiguration (only *transient* failures may fall back, at runtime).
        if not self.RERANK_MODEL.strip():
            raise ValueError("RERANK_MODEL must not be blank")
        if self.RERANK_CANDIDATE_LIMIT < 1:
            raise ValueError("RERANK_CANDIDATE_LIMIT must be >= 1")
        if self.RERANK_TIMEOUT_SECONDS <= 0:
            raise ValueError("RERANK_TIMEOUT_SECONDS must be > 0")
        if self.RERANK_PROVIDER == "cohere" and not self.RERANK_API_KEY:
            raise ValueError(
                "RERANK_API_KEY is required when RERANK_PROVIDER=cohere"
            )

        # Context/prompt budgets must be sane positives.
        if self.MAX_CONTEXT_CHUNKS < 1:
            raise ValueError("MAX_CONTEXT_CHUNKS must be >= 1")
        if self.MAX_CONTEXT_CHARACTERS < 1:
            raise ValueError("MAX_CONTEXT_CHARACTERS must be >= 1")
        if self.MAX_CONTEXT_PROMPT_CHARACTERS < 1:
            raise ValueError("MAX_CONTEXT_PROMPT_CHARACTERS must be >= 1")

        # LLM generation configuration must fail fast, never fall back silently.
        if not self.LLM_MODEL.strip():
            raise ValueError("LLM_MODEL must not be blank")
        if self.LLM_TIMEOUT_SECONDS <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be > 0")
        if self.LLM_MAX_OUTPUT_TOKENS < 1:
            raise ValueError("LLM_MAX_OUTPUT_TOKENS must be >= 1")
        if not 0.0 <= self.LLM_TEMPERATURE <= 2.0:
            raise ValueError("LLM_TEMPERATURE must be between 0.0 and 2.0")
        if self.LLM_MAX_RETRIES < 0:
            raise ValueError("LLM_MAX_RETRIES must be >= 0")
        if not self.LLM_INSUFFICIENT_CONTEXT_MESSAGE.strip():
            raise ValueError("LLM_INSUFFICIENT_CONTEXT_MESSAGE must not be blank")
        if self.LLM_PROVIDER == "gemini" and not self.LLM_API_KEY:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER=gemini")

        if not self.RAG_PROMPT_VERSION.strip():
            raise ValueError("RAG_PROMPT_VERSION must not be blank")
        if self.LLM_MAX_STREAM_CHARACTERS < 1:
            raise ValueError("LLM_MAX_STREAM_CHARACTERS must be >= 1")
        if self.LLM_STREAM_IDLE_TIMEOUT_SECONDS <= 0:
            raise ValueError("LLM_STREAM_IDLE_TIMEOUT_SECONDS must be > 0")

        # Production hardening: never ship a placeholder DB password or wildcard
        # CORS. Fail fast at boot rather than silently running insecure.
        if self.APP_ENV == Environment.PRODUCTION:
            if self.POSTGRES_PASSWORD == _DEFAULT_POSTGRES_PASSWORD:
                raise ValueError(
                    "POSTGRES_PASSWORD must be changed from the default in production"
                )
            if not self.cors_allow_origins:
                raise ValueError(
                    "CORS_ALLOW_ORIGINS must be set in production"
                )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_allow_origins(self) -> list[str]:
        """Parsed CORS allowlist (empty means no configured origins)."""
        return [o.strip() for o in self.CORS_ALLOW_ORIGINS.split(",") if o.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def docs_enabled(self) -> bool:
        """Docs are never served in production, regardless of EXPOSE_API_DOCS."""
        return self.EXPOSE_API_DOCS and self.APP_ENV != Environment.PRODUCTION

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> str:
        """Effective async database URL."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
