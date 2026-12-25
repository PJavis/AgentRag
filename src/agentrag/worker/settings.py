"""ARQ WorkerSettings — used by the arq CLI to start background workers.

Start a worker process:
    arq src.agentrag.worker.settings.WorkerSettings

Or with uvicorn + worker in separate terminals:
    uvicorn main:app --reload          # API server
    arq src.agentrag.worker.settings.WorkerSettings   # background worker
"""
from __future__ import annotations

import logging

from arq import cron, func
from arq.connections import RedisSettings

from src.agentrag.common.build_info import log_build_banner
from src.agentrag.common.logs import log_lines
from src.agentrag.config import settings as app_settings
from src.agentrag.worker.functions import (
    chat_memory,
    consolidate,
    enrich_segments,
    graph_ingest,
    interrupted_uploads,
    upload_ingest,
    vision_extract,
)
from src.agentrag.worker.pool import JOBS_ARE_KEPT_MS, set_pool

log_lines()
logging.getLogger("arq").propagate = False  # the arq command gives it a handler of its own


async def _on_startup(ctx: dict) -> None:
    """Which code is actually running. The worker ingests documents, so a stale
    image here corrupts a whole corpus silently rather than erroring."""
    log_build_banner("worker")
    # upload_ingest runs ingest_folder here, which enqueues graph_ingest /
    # vision_extract through get_pool(). Reuse the worker's own connection.
    set_pool(ctx["redis"])
    # The worker runs vision + graph ingest; a bad config there corrupts a corpus
    # silently. Refuse to start, same as the api lifespan.
    from src.agentrag.config_validation import validate_settings

    validate_settings(app_settings)
    # Same embedding-dims guard as the api: the worker is the process that
    # writes vectors, so it must not start against the wrong embedding server.
    from src.agentrag.health.embedding_dims import check_embedding_dims_at_startup

    await check_embedding_dims_at_startup(app_settings)


class WorkerSettings:
    functions = [
        consolidate, chat_memory, upload_ingest, enrich_segments,
        # Each run goes on where the last one stopped, so a long scan may take several, and a
        # few restarts of the worker as well.
        func(graph_ingest, max_tries=10),
        func(vision_extract, max_tries=10),
    ]
    cron_jobs = [cron(interrupted_uploads, minute=set(range(0, 60, 10)))]
    on_startup = _on_startup
    redis_settings = RedisSettings.from_dsn(
        app_settings.REDIS_URL or "redis://127.0.0.1:6379/0"
    )
    # Max concurrent document jobs per worker process (keep 1 for local Ollama)
    max_jobs = app_settings.STRUCTMEM_WORKER_MAX_JOBS
    # Timeout per job (seconds) — covers the full document, not a single chunk
    job_timeout = app_settings.STRUCTMEM_JOB_TIMEOUT_SECONDS
    # Liveness key (arq:health-check) refreshed every 60 s, so it expires about a
    # minute after the worker dies. POST /sources checks it before handing an
    # upload to the queue — no live worker means ingest in-process instead of a
    # document stuck "pending" forever.
    health_check_interval = 60
    # Keep job result in Redis for 1 hour (for status inspection)
    keep_result = 3600
    # A job that the worker did not finish, because it was stopped or killed, is run once more.
    # One that fails is not.
    max_tries = 2
    expires_extra_ms = JOBS_ARE_KEPT_MS
