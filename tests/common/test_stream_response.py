"""Streams must reach the browser piece by piece, through nginx and through Next.js."""
from __future__ import annotations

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


def test_every_stream_of_the_app_uses_it():
    files = [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]
    direct = [str(f.relative_to(ROOT)) for f in files
              if re.search(r"\bStreamingResponse\(", f.read_text(encoding="utf-8"))]
    assert direct == ["src/agentrag/common/streaming.py"]
