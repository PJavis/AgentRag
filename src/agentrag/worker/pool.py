"""ARQ Redis pool singleton — shared across the FastAPI app process."""
from __future__ import annotations

import time
from typing import Any

from arq import ArqRedis, create_pool
from arq.connections import RedisSettings
from arq.constants import (
    default_queue_name,
    in_progress_key_prefix,
    job_key_prefix,
    result_key_prefix,
    retry_key_prefix,
)
from redis.asyncio import ConnectionPool

from src.agentrag.common.redis_options import REDIS_OPTIONS
from src.agentrag.config import settings

#: How long the queue keeps a job that nobody has run. arq drops it after a day: the computer
#: was off over a weekend, and the pictures of a scan were never described.
JOBS_ARE_KEPT_MS = 30 * 24 * 3600 * 1000

_pool: ArqRedis | None = None


async def init_pool(redis_url: str) -> ArqRedis:
    global _pool
    # ARQ waits some seconds for a Redis that is just starting, but has no setting for
    # a time limit on the answers.
    await (await create_pool(RedisSettings.from_dsn(redis_url))).aclose()
    limits = {name: value for name, value in REDIS_OPTIONS.items() if name != "decode_responses"}
    _pool = ArqRedis.from_pool(ConnectionPool.from_url(redis_url, **limits))
    _pool.expires_extra_ms = JOBS_ARE_KEPT_MS
    return _pool


def set_pool(pool: ArqRedis) -> None:
    """Install an existing pool (the ARQ worker passes its own ctx['redis'])."""
    global _pool
    _pool = pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.aclose()
        _pool = None


def get_pool() -> ArqRedis:
    if _pool is None:
        raise RuntimeError("ARQ pool not initialized — call init_pool() during app startup")
    return _pool


async def enqueue_once(pool: Any, function: str, job_id: str, **kwargs: Any) -> bool:
    """Queue a job under a fixed id; False when it is already queued or running.
    ARQ also refuses an id whose RESULT is still kept (keep_result, 1 h). Callers
    only queue when the work is needed now, so that stale result is dropped first."""
    await pool.delete(result_key_prefix + job_id)
    return await pool.enqueue_job(function, _job_id=job_id, **kwargs) is not None


async def is_waiting(pool: Any, job_id: str) -> bool:
    """Queued or running: a job leaves the queue only when it has ended."""
    return await pool.zscore(default_queue_name, job_id) is not None


async def drop_dead_job(pool: Any, job_id: str) -> None:
    """For a caller who knows that nobody runs this job. When Redis was away while it ended, or
    the worker was killed, it stays marked as running for an hour, and its id cannot be queued."""
    if await pool.exists(in_progress_key_prefix + job_id):
        await pool.zrem(default_queue_name, job_id)
        await pool.delete(job_key_prefix + job_id, in_progress_key_prefix + job_id, retry_key_prefix + job_id)


def time_is_up(started: float) -> bool:
    """For a job that is cancelled; `started` is the time.monotonic() of its start. Either its
    time was up, and the queue gives it up, or the worker stops, and the queue runs it again."""
    return time.monotonic() - started > settings.STRUCTMEM_JOB_TIMEOUT_SECONDS - 5
