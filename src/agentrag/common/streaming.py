"""Responses that are sent piece by piece."""
from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse


def stream_response(
    pieces: AsyncIterator[str],
    media_type: str = "text/event-stream",
    headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """`no-transform` stops the Next.js proxy from gzipping the stream, which would
    hold a whole answer back until its end; `X-Accel-Buffering` does it for nginx."""
    return StreamingResponse(
        pieces,
        media_type=media_type,
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", **(headers or {})},
    )
