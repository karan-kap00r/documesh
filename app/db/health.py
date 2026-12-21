"""Lightweight database connectivity check."""

from __future__ import annotations

from typing import Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DatabaseUnavailableError


async def check_database(session: AsyncSession) -> None:
    """Execute SELECT 1; raise DatabaseUnavailableError if unreachable."""
    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:
        raise DatabaseUnavailableError from exc


async def database_status(session: AsyncSession) -> Literal["available", "unavailable"]:
    """Return a simple database status string for the readiness endpoint."""
    try:
        await check_database(session)
    except DatabaseUnavailableError:
        return "unavailable"
    return "available"
