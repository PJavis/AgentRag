"""A Redis that accepts connections and never answers counts as failed.

The request limit asks it before every request, so the whole app stood still
until somebody restarted Redis.
"""
from __future__ import annotations

import asyncio

import pytest
from redis.exceptions import TimeoutError as RedisTimeoutError

from src.agentrag.adapter import rate_limit
from src.agentrag.common import corpus_version
from src.agentrag.common.progress import publish_progress
from src.agentrag.common.redis_options import REDIS_OPTIONS
from src.agentrag.config import settings
from src.agentrag.generation.mindmap_service import MindmapService
from src.agentrag.observability import cost
from src.agentrag.services import answer_cache
from src.agentrag.worker import pool


class _Redis:
    """Says OK to every command, or nothing at all."""

    answers = False

    async def serve(self, reader, writer):
        while data := await reader.read(65536):
            if self.answers:
                writer.write(b"+OK\r\n" * data.count(b"*"))
        writer.close()


@pytest.fixture
async def silent_redis(monkeypatch):
    redis = _Redis()
    server = await asyncio.start_server(redis.serve, "127.0.0.1", 0)
    monkeypatch.setattr(settings, "REDIS_URL", f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0")
    # The app has to bring its own limits. Shortened here, so that the tests do not wait for them.
    assert 0 < REDIS_OPTIONS.get("socket_connect_timeout", 0) <= 5
    assert 0 < REDIS_OPTIONS.get("socket_timeout", 0) <= 5
    monkeypatch.setitem(REDIS_OPTIONS, "socket_timeout", 0.2)
    for module, name in (
        (rate_limit, "_redis"), (corpus_version, "_CLIENT"), (answer_cache, "_CLIENT"),
        (cost, "_ASYNC_CLIENT"), (cost, "_SYNC_CLIENT"), (MindmapService, "_valkey"),
    ):
        monkeypatch.setattr(module, name, None)
    yield redis
    server.close()


@pytest.mark.parametrize("ask", [
    lambda: rate_limit._hits_this_minute("read:user:1"),
    lambda: MindmapService()._cache_get("k"),
    lambda: asyncio.to_thread(corpus_version.get_corpus_version),
    lambda: asyncio.to_thread(answer_cache.AnswerCache().get, "k"),
    lambda: publish_progress(None, "s", "parsing"),
], ids=["request limit", "mindmap", "corpus version", "answer", "live update"])
async def test_nobody_waits_for_it(silent_redis, ask):
    assert await asyncio.wait_for(ask(), timeout=5) is None


async def test_the_queue_does_not_wait_for_it_either(silent_redis):
    silent_redis.answers = True
    queue = await pool.init_pool(settings.REDIS_URL)
    silent_redis.answers = False
    try:
        with pytest.raises(RedisTimeoutError):
            await asyncio.wait_for(pool.is_waiting(queue, "job"), timeout=5)
    finally:
        await pool.close_pool()
