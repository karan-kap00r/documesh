"""Infrastructure health and readiness routes (unversioned on purpose)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.health import check_database
from app.db.session import get_session

router = APIRouter(tags=["infrastructure"])


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["available", "unavailable"]


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness. Independent of PostgreSQL availability."""
    from app.core.config import get_settings

    return HealthResponse(status="ok", service=get_settings().APP_NAME)


@router.get(
    "/ready",
    response_model=ReadyResponse,
    status_code=status.HTTP_200_OK,
    responses={503: {"description": "Database unavailable"}},
)
async def ready(request: Request, response: Response) -> ReadyResponse:
    """Readiness. Requires a lightweight PostgreSQL connectivity check.

    Returns HTTP 200 when PostgreSQL is reachable, HTTP 503 otherwise.
    """
    @asynccontextmanager
    async def request_session() -> AsyncGenerator[AsyncSession]:
        # The dependency's finally block performs rollback/close; aclose() runs it.
        session_gen = get_session(request.app.state.session_factory)
        session = await anext(session_gen)
        try:
            yield session
        finally:
            await session_gen.aclose()  # type: ignore[attr-defined]  # async generator aclose

    try:
        async with request_session() as session:
            await check_database(session)
    except Exception:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadyResponse(status="not_ready", database="unavailable")
    return ReadyResponse(status="ready", database="available")



