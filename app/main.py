"""DocuMesh FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.router import build_root_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.db.session import create_engine, create_session_factory
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.llm.factory import create_llm_provider
from app.middleware.body_limit import BodyLimitMiddleware
from app.middleware.rate_limit import limiter
from app.middleware.request_context import RequestContextMiddleware
from app.rerankers.factory import create_reranker


def create_app() -> FastAPI:
    configure_logging()
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Re-read settings at startup: tests (and hot-reload) swap configuration
        # after import, and the embedder must match what the process actually runs.
        current = get_settings()
        engine = create_engine()
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        # Built once per process and shared: search requests embed their query
        # with exactly the provider/model the worker uses for chunk vectors.
        app.state.embedder = EmbeddingService(
            create_embedding_provider(current),
            batch_size=current.EMBEDDING_BATCH_SIZE,
        )
        # Reranker built once per process from settings (fake by default; cohere
        # when configured). Injected into hybrid_rerank search requests.
        app.state.reranker = create_reranker(current)
        # LLM provider built once per process (fake by default; gemini when
        # configured). Only the /query flow uses it.
        app.state.llm_provider = create_llm_provider(current)
        yield
        # Close external provider HTTP clients before the engine.
        for provider in (
            app.state.embedder.provider,
            app.state.reranker,
            app.state.llm_provider,
        ):
            if hasattr(provider, "close"):
                await provider.close()
        await engine.dispose()

    app = FastAPI(
        title=settings.APP_NAME,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
    )

    app.add_middleware(RequestContextMiddleware)
    # In local/test an empty allowlist is permissive (browser dev tooling); in
    # production the settings validator requires an explicit allowlist.
    cors_origins = settings.cors_allow_origins or (
        ["*"] if settings.APP_ENV != "production" else []
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    # Body size limit: outermost middleware (added last, executes first in ASGI).
    # Rejects oversized payloads at the transport layer before parsing.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.MAX_REQUEST_BODY_BYTES)
    # Rate limiting: attach the limiter to app.state so slowapi can find it.
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    register_exception_handlers(app)
    app.include_router(build_root_router())

    return app


app = create_app()
