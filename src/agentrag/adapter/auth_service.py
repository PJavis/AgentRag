"""User auth: signup/login + JWT + Google OAuth.

Replaces the shared-password model with per-user accounts. JWTs are
emitted as plain bearer tokens so the existing open-notebook frontend's
`Authorization: Bearer <token>` flow keeps working unchanged.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import bcrypt
import httpx
import jwt
from sqlalchemy import select

from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import EventLog, User

log = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
#: Signing secret generated when JWT_SECRET is blank. Outside .cache/agentrag so
#: `make reset-data` keeps it; docker-compose keeps /app/.cache on a volume.
GENERATED_JWT_SECRET_PATH = Path(".cache/jwt_secret")
JWT_DEFAULT_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
LEGACY_PASSWORD_USER_ID = "legacy-password"
#: event_log.event_type of the marker an account wipe leaves behind.
ACCOUNT_DELETED = "account_deleted"


@dataclass
class AuthIdentity:
    """Resolved request actor — either a real user or the legacy shared password."""

    user_id: str
    email: str | None
    name: str | None
    is_admin: bool
    is_legacy: bool = False


@lru_cache(maxsize=1)
def _generated_jwt_secret() -> str:
    """A random secret, created once and shared by every worker through a file.

    It used to be derived from the Postgres password and database name. With the
    shipped defaults anyone could compute it and sign themselves an admin token."""
    path = GENERATED_JWT_SECRET_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_urlsafe(48))
            log.warning("JWT_SECRET is blank: generated one in %s", path)
        for _ in range(50):  # another worker may have created it a moment ago
            if secret := path.read_text().strip():
                return secret
            time.sleep(0.02)
    except OSError as exc:
        raise RuntimeError(f"JWT_SECRET is blank and {path} is not usable ({exc}). Set JWT_SECRET.") from exc
    raise RuntimeError(f"{path} is empty. Delete it, or set JWT_SECRET.")


def jwt_secret() -> str:
    """The JWT signing secret. The api calls this at startup, so an install that
    can neither read nor create one refuses to start."""
    return settings.JWT_SECRET or _generated_jwt_secret()


MAX_PASSWORD_BYTES = 72  # bcrypt refuses more


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str | None) -> bool:
    if not hashed:
        return False
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


def issue_token(user: User, ttl_seconds: int = JWT_DEFAULT_TTL_SECONDS) -> str:
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "name": user.name,
        "admin": bool(user.is_admin),
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
    }
    return jwt.encode(payload, jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any] | None:
    try:
        return jwt.decode(token, jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None


async def _deletion_marker(session: Any, uid: uuid.UUID) -> bool:
    found = await session.execute(
        select(EventLog.id)
        .where(EventLog.event_type == ACCOUNT_DELETED, EventLog.target_id == uid)
        .limit(1)
    )
    return found.first() is not None


async def account_deleted(user_id: str) -> bool:
    """True when this token's owner erased the account. False when unsure."""
    try:
        uid = uuid.UUID(str(user_id))
        async with AsyncSessionLocal() as session:
            return await session.get(User, uid) is None and await _deletion_marker(session, uid)
    except Exception:  # noqa: BLE001 — not a UUID, or no database
        return False


async def ensure_user_row(user_id: str, email: str | None, name: str | None, is_admin: bool) -> bool:
    """Self-heal after `make reset-data` — JWTs survive a wiped users
    table. Recreate the row on first authenticated request when missing.
    No-op when the row already exists. Best-effort: failures logged + swallowed.

    Returns False when the owner deleted the account: the token must be refused.
    """
    try:
        uid = uuid.UUID(str(user_id))
    except (ValueError, TypeError):
        return True
    if not email:
        # Need at least an email to satisfy NOT NULL. Synthesize from id.
        email = f"{uid}@unknown.local"
    try:
        async with AsyncSessionLocal() as session:
            existing = await session.get(User, uid)
            if existing is not None:
                return True
            if await _deletion_marker(session, uid):
                return False
            session.add(User(
                id=uid,
                email=email.lower(),
                name=name,
                is_admin=is_admin,
            ))
            await session.commit()
    except Exception:
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "ensure_user_row failed for %s", user_id, exc_info=True
        )
    return True


async def get_user_by_email(email: str) -> User | None:
    async with AsyncSessionLocal() as session:
        row = await session.execute(select(User).where(User.email == email.lower()))
        return row.scalar_one_or_none()


async def get_user_by_id(user_id: str) -> User | None:
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        return None
    async with AsyncSessionLocal() as session:
        return await session.get(User, uid)


def _is_admin_email(email: str) -> bool:
    """Check ADMIN_EMAILS whitelist (case-insensitive comma-separated list)."""
    from src.agentrag.config import settings as _settings
    raw = (_settings.ADMIN_EMAILS or "").strip()
    if not raw:
        return False
    target = email.lower().strip()
    return any(target == e.strip().lower() for e in raw.split(",") if e.strip())


async def create_user(
    email: str,
    password: str | None = None,
    name: str | None = None,
    google_id: str | None = None,
    avatar_url: str | None = None,
    email_verified: bool = False,
) -> User:
    """`email_verified`: the caller proved the person owns the mailbox. Only then
    does ADMIN_EMAILS apply; signup with a password proves nothing, so anyone
    could claim an address on that list before its owner registered."""
    # bcrypt takes a few hundred ms: off the event loop.
    password_hash = await asyncio.to_thread(hash_password, password) if password else None
    async with AsyncSessionLocal() as session:
        user = User(
            email=email.lower(),
            password_hash=password_hash,
            name=name,
            google_id=google_id,
            avatar_url=avatar_url,
            is_admin=email_verified and _is_admin_email(email),
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        return user


async def update_last_login(user_id: uuid.UUID) -> None:
    from datetime import datetime, timezone

    async with AsyncSessionLocal() as session:
        u = await session.get(User, user_id)
        if u:
            u.last_login_at = datetime.now(timezone.utc)
            await session.commit()


async def authenticate(email: str, password: str) -> User | None:
    user = await get_user_by_email(email)
    if user is None:
        return None
    if not await asyncio.to_thread(verify_password, password, user.password_hash):
        return None
    return user


async def make_admin(email: str) -> bool:
    """Promote an existing account (`python cli.py users make-admin`, run by someone
    with access to the server). False when there is no such account."""
    async with AsyncSessionLocal() as session:
        user = (await session.execute(
            select(User).where(User.email == email.lower().strip())
        )).scalar_one_or_none()
        if user is None:
            return False
        user.is_admin = True
        await session.commit()
        return True


# ── Google OAuth ──────────────────────────────────────────────────────────────

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"


def google_auth_url(state: str, redirect_uri: str) -> str | None:
    if not settings.GOOGLE_CLIENT_ID:
        return None
    from urllib.parse import urlencode

    params = {
        "client_id": settings.GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


async def google_exchange(code: str, redirect_uri: str) -> dict[str, Any] | None:
    if not (settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET):
        return None
    async with httpx.AsyncClient(timeout=10.0) as client:
        token_resp = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code >= 400:
            return None
        access_token = token_resp.json().get("access_token")
        if not access_token:
            return None
        userinfo = await client.get(
            GOOGLE_USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"}
        )
        if userinfo.status_code >= 400:
            return None
        return userinfo.json()


async def upsert_google_user(profile: dict[str, Any]) -> User:
    """Create or update a user from Google userinfo payload."""
    google_id = str(profile.get("sub") or "")
    email = (profile.get("email") or "").lower()
    if not email or not google_id:
        raise ValueError("Google profile missing email or sub")
    verified = str(profile.get("email_verified")).lower() == "true"

    user = await get_user_by_email(email)
    if user is None:
        return await create_user(
            email=email,
            password=None,
            name=profile.get("name"),
            google_id=google_id,
            avatar_url=profile.get("picture"),
            email_verified=verified,
        )
    # Backfill google_id / avatar if missing
    async with AsyncSessionLocal() as session:
        u = await session.get(User, user.id)
        if verified and not u.is_admin and _is_admin_email(email):
            u.is_admin = True
            if not u.google_id and u.password_hash:
                # The password was set at signup, by someone who never showed
                # they own this address. It must not open an admin account.
                u.password_hash = None
                log.warning("%s promoted to admin; its unverified password was removed", u.id)
        if not u.google_id:
            u.google_id = google_id
        if profile.get("picture") and not u.avatar_url:
            u.avatar_url = profile["picture"]
        if profile.get("name") and not u.name:
            u.name = profile["name"]
        await session.commit()
        await session.refresh(u)
        return u


# ── Token helpers ─────────────────────────────────────────────────────────────


def random_state() -> str:
    return secrets.token_urlsafe(24)
