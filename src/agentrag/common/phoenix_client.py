"""Arize Phoenix tracing — local OTEL trace + eval UI, alongside Langfuse.

When `PHOENIX_ENABLED`, `init_phoenix()` registers an OTEL tracer pointed at the
local Phoenix collector and auto-instruments the OpenAI client via
OpenInference. Every LLM call (built through `make_async_openai`) is then traced
to Phoenix in addition to whatever Langfuse captures, and so are embeddings made
with that client. Prompts, answers and embedded text are hidden unless
`OBSERVABILITY_CAPTURE_CONTENT` is on. Disabled by default → zero overhead. Lazy
imports so `arize-phoenix` is only needed when enabled.
"""
from __future__ import annotations

import logging
import os

from src.agentrag.config import settings

log = logging.getLogger(__name__)

_REGISTERED = False


def init_phoenix() -> None:
    """Register the Phoenix OTEL tracer + OpenAI auto-instrumentation (once)."""
    global _REGISTERED
    if not settings.PHOENIX_ENABLED or _REGISTERED:
        return
    if not settings.OBSERVABILITY_CAPTURE_CONTENT:
        # Read by OpenInference when it instruments the client.
        os.environ["OPENINFERENCE_HIDE_INPUTS"] = "true"
        os.environ["OPENINFERENCE_HIDE_OUTPUTS"] = "true"
        # These two do not cover embeddings. Text can be recovered from a vector too.
        os.environ["OPENINFERENCE_HIDE_EMBEDDINGS_TEXT"] = "true"
        os.environ["OPENINFERENCE_HIDE_EMBEDDINGS_VECTORS"] = "true"
    try:
        from phoenix.otel import register

        register(
            project_name=settings.PHOENIX_PROJECT,
            endpoint=settings.PHOENIX_COLLECTOR_ENDPOINT,
            auto_instrument=True,  # instruments installed OpenInference libs (openai)
            batch=True,  # in a thread: otherwise every span is sent in the event loop
        )
        _REGISTERED = True
        log.info("Phoenix tracing enabled → %s", settings.PHOENIX_COLLECTOR_ENDPOINT)
    except Exception as exc:  # arize-phoenix not installed / collector unreachable
        log.warning("Phoenix init skipped (%s): %s", type(exc).__name__, exc)
