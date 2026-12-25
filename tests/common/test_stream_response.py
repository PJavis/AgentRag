"""Streams must reach the browser piece by piece, through nginx and through Next.js."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

from src.agentrag.common.streaming import stream_response

ROOT = Path(__file__).resolve().parents[2]


async def _frames():
    yield "event: token\ndata: {}\n\n"


def test_no_proxy_may_hold_a_stream_back():
    response = stream_response(_frames(), headers={"X-Conversation-Id": "c1"})
    assert response.media_type == "text/event-stream"
    # The Next.js proxy gzips what it may transform, and gzip keeps text back
    # until its buffer is full: a whole answer fits in it.
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"  # nginx
    assert response.headers["x-conversation-id"] == "c1"


async def test_a_reader_who_leaves_ends_the_stream_at_once():
    """What a stream does at its end, such as saving an answer or stopping a model,
    waited until Python happened to collect the generator."""
    sending, ended = asyncio.Event(), []

    async def pieces():
        try:
            while True:
                yield "x"
        finally:
            await asyncio.sleep(0)
            ended.append(True)

    async def send(message):
        if message["type"] == "http.response.body":
            sending.set()
            await asyncio.sleep(30)  # the reader takes nothing any more

    async def receive():
        await sending.wait()
        return {"type": "http.disconnect"}

    stream = pieces()
    await asyncio.wait_for(stream_response(stream)({"type": "http"}, receive, send), 5)
    assert ended


def test_every_stream_of_the_app_uses_it():
    files = [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]
    direct = [str(f.relative_to(ROOT)) for f in files
              if re.search(r"\bStreamingResponse\b", f.read_text(encoding="utf-8"))]
    assert direct == ["src/agentrag/common/streaming.py"]
