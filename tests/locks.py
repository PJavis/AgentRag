"""For tests in which one transaction waits for another."""
from __future__ import annotations

import asyncio

from sqlalchemy import text

_WAITING = text("SELECT EXISTS (SELECT 1 FROM pg_locks WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid)))")


async def somebody_waits_for(session) -> None:
    """Until another transaction waits for a row that this one has locked."""
    for _ in range(200):
        if await session.scalar(_WAITING):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("nobody waits for this transaction")
