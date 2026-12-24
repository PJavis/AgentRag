"""Responses that are sent piece by piece."""
from __future__ import annotations

from collections.abc import AsyncGenerator

import anyio
from fastapi.responses import StreamingResponse
from starlette.types import Send


class _PieceByPiece(StreamingResponse):
    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            # A reader who leaves while a piece is on its way leaves the generator
            # standing at that `yield`. What it does at its end, such as saving an
            # answer, would wait until Python happens to collect it.
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def stream_response(
    pieces: AsyncGenerator[str, None],
    media_type: str = "text/event-stream",
    headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """`no-transform` stops the Next.js proxy from gzipping the stream, which would
    hold a whole answer back until its end; `X-Accel-Buffering` does it for nginx."""
    return _PieceByPiece(
        pieces,
        media_type=media_type,
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", **(headers or {})},
    )
