"""Per-user rate limiter backed by Redis (fixed one-minute windows).

We classify requests into buckets:
  - "upload"  → POST /api/sources, /api/sources/json   (RATE_LIMIT_UPLOAD_PER_MIN)
  - "read"    → GET, unless a model answers it         (10 × RATE_LIMIT_PER_MIN_DEFAULT)
  - "default" → everything else                        (RATE_LIMIT_PER_MIN_DEFAULT)
Pictures and health / config probes are not counted.

Rate limit keys are scoped to the authenticated user (or remote IP for
unauthenticated public routes). On any Redis error we fail open — better
to over-serve than to block legitimate traffic.
"""
from __future__ import annotations

import hashlib
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.agentrag.common.redis_options import REDIS_OPTIONS
from src.agentrag.config import settings

LOGIN_ATTEMPTS_PER_MIN = 10

_UPLOAD_PATHS = (
    "/api/sources",
    "/api/sources/json",
)


def _bucket_for(request: Request) -> str:
    path = request.url.path
    if request.method == "POST" and any(path.endswith(p) for p in _UPLOAD_PATHS):
        return "upload"
    # A page asks for its lists again while documents are read; that must not use up
    # the questions. The questions a chat starts with are written by a model, and
    # Google's sign-in is open to everybody: both stay strict.
    if request.method == "GET" and not path.endswith("/starters") and "/api/auth/" not in path:
        return "read"
    return "default"


def _limit_for(bucket: str) -> int:
    if bucket == "upload":
        return settings.RATE_LIMIT_UPLOAD_PER_MIN
    return settings.RATE_LIMIT_PER_MIN_DEFAULT * (10 if bucket == "read" else 1)


def _actor_key(request: Request) -> str:
    identity = getattr(request.state, "auth_identity", None)
    if identity and identity.user_id:
        return f"user:{identity.user_id}"
    # Not X-Forwarded-For: a client can send any value, and a new one per
    # request bypassed the limit. uvicorn already resolves that header into
    # client.host, for proxies listed in FORWARDED_ALLOW_IPS only.
    return f"ip:{request.client.host if request.client else 'unknown'}"


_redis = None


def _client():
    """Shared async client, or None when REDIS_URL is not set."""
    global _redis
    if _redis is None and settings.REDIS_URL:
        import redis.asyncio as aioredis

        _redis = aioredis.from_url(settings.REDIS_URL, **REDIS_OPTIONS)
    return _redis


async def _hits_this_minute(key: str) -> int | None:
    """Count one event under `key` (fixed 1-minute window). None when Valkey is
    off or failing: callers let the request through."""
    try:
        redis = _client()
        if redis is None:
            return None
        key = f"rl:{key}:{int(time.time()) // 60}"
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 65)
        return count
    except Exception:  # noqa: BLE001 — fail open
        return None


async def login_attempt_allowed(email: str) -> bool:
    """At most LOGIN_ATTEMPTS_PER_MIN password tries per account, whatever
    address they come from: the per-IP limit alone does not stop guessing
    from many addresses."""
    if not settings.RATE_LIMIT_ENABLED:
        return True
    account = hashlib.sha256(email.strip().lower().encode()).hexdigest()
    count = await _hits_this_minute(f"login:{account}")
    return count is None or count <= LOGIN_ATTEMPTS_PER_MIN


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not settings.RATE_LIMIT_ENABLED or request.method == "OPTIONS":
            return await call_next(request)
        # Don't rate-limit health / config probes, nor pictures: a page with a long
        # scan loads more than a minute's worth of them at once.
        path = request.url.path
        if "/api/images/" in path or any(
            path.endswith(p) for p in ("/health", "/api/config", "/api/auth/status")
        ):
            return await call_next(request)

        bucket = _bucket_for(request)
        limit = _limit_for(bucket)
        count = await _hits_this_minute(f"{bucket}:{_actor_key(request)}")
        if count is None:
            return await call_next(request)

        if count > limit:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded",
                    "bucket": bucket,
                    "limit": limit,
                    "retry_after_seconds": 60 - (int(time.time()) % 60),
                },
                headers={"Retry-After": str(60 - (int(time.time()) % 60))},
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(max(limit - count, 0))
        return response
