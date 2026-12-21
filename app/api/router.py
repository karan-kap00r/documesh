"""Aggregates API routers. Versioned v1 routes live under /api/v1."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import documents, health, ingestion_jobs, query, rag, search
from app.core.config import Environment, get_settings

api_v1_router = APIRouter()

api_v1_router.include_router(documents.router)
api_v1_router.include_router(ingestion_jobs.router)
api_v1_router.include_router(search.router)
api_v1_router.include_router(query.router)
# Internal-only: exposes full assembled prompts (Step 8). Never mounted in
# production, where full prompts must not be default-exposed.
if get_settings().APP_ENV != Environment.PRODUCTION:
    api_v1_router.include_router(rag.router)


def build_root_router() -> APIRouter:
    """Root router: unversioned infra endpoints + versioned v1 prefix."""
    settings = get_settings()
    root = APIRouter()
    root.include_router(health.router)  # /health, /ready — unversioned on purpose
    root.include_router(api_v1_router, prefix=settings.API_V1_PREFIX)
    return root
