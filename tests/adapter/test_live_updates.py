"""The live updates of the source list, when Redis is not there.

The stream broke after its headers, the browser asked again every second, and
each broken stream made the web app's proxy fail other requests with a 500: a
quarter of them in a test.
"""
from __future__ import annotations

import httpx
import pytest
import redis.asyncio
from redis.exceptions import ConnectionError as RedisConnectionError

import main
from src.agentrag.config import settings


@pytest.fixture(autouse=True)
def no_login(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


async def _listen() -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as ui:
        return await ui.get("/on/api/sources/progress/stream")


@pytest.mark.parametrize("url", ["redis://127.0.0.1:1/0", ""])
async def test_no_redis_is_said_before_the_stream_starts(monkeypatch, url):
    monkeypatch.setattr(settings, "REDIS_URL", url)
    assert (await _listen()).status_code == 503


async def test_a_stream_that_loses_redis_ends_instead_of_breaking(monkeypatch):
    class _PubSub:
        messages = [{"type": "message", "data": '{"stage": "parsing"}'}]

        async def subscribe(self, _channel):
            return None

        async def get_message(self, **_kw):
            if not self.messages:
                raise RedisConnectionError("gone")
            return self.messages.pop()

        async def unsubscribe(self, _channel):
            raise RedisConnectionError("gone")

        async def aclose(self):
            return None

    class _Redis:
        def pubsub(self):
            return _PubSub()

        async def aclose(self):
            return None

    monkeypatch.setattr(settings, "REDIS_URL", "redis://x")
    monkeypatch.setattr(redis.asyncio.Redis, "from_url", lambda *_a, **_kw: _Redis())

    answer = await _listen()

    assert answer.status_code == 200
    assert answer.text == ': connected\n\nevent: progress\ndata: {"stage": "parsing"}\n\n'
