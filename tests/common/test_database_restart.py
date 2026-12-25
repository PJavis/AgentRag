"""After a restart of the database the app goes on by itself.

Each process kept its old connections, and the first request failed with an error.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from src.agentrag.database import AsyncSessionLocal

pytestmark = pytest.mark.needs_postgres


async def test_a_connection_that_is_gone_is_replaced(db):
    pid = text("SELECT pg_backend_pid()")
    async with AsyncSessionLocal() as killer:
        await killer.scalar(pid)  # so that it has a connection of its own
        async with AsyncSessionLocal() as session:
            old = await session.scalar(pid)
        await killer.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": old})
        async with AsyncSessionLocal() as session:
            assert await session.scalar(pid) != old
