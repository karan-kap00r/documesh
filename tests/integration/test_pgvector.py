"""Verify the pgvector extension is enabled after Alembic migrations."""

from __future__ import annotations

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.asyncio


async def test_pgvector_extension_enabled(test_session_factory) -> None:
    async with test_session_factory() as session:
        result = await session.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
        assert result.scalar_one() == "vector"


async def test_vector_type_usable(test_session_factory) -> None:
    """Infrastructure sanity: the extension's operators exist and function."""
    async with test_session_factory() as session:
        result = await session.execute(text("SELECT '[1,2,3]'::vector <-> '[1,2,3]'::vector"))
        assert result.scalar_one() == 0.0
