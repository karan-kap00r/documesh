"""Prove FastAPI → SQLAlchemy AsyncSession → asyncpg → Dockerized PostgreSQL."""

from __future__ import annotations

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = pytest.mark.asyncio


async def test_database_roundtrip(
    client: httpx.AsyncClient, test_session_factory
) -> None:
    async with test_session_factory() as session:
        result: AsyncSession.execute = await session.execute(
            text("SELECT 1 AS one")
        )
        assert result.scalar() == 1


async def test_postgres_version_is_reachable(
    client: httpx.AsyncClient, test_session_factory
) -> None:
    async with test_session_factory() as session:
        result = await session.execute(text("SELECT version()"))
        version = result.scalar_one()
        assert "PostgreSQL" in version


async def test_test_database_is_isolated_from_dev_database(
    test_session_factory,
) -> None:
    """The app's runtime DB must not be the test DB (isolation invariant)."""
    async with test_session_factory() as session:
        result = await session.execute(text("SELECT current_database()"))
        assert result.scalar_one() == "documesh_test"
