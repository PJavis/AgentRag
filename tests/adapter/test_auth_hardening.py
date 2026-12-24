"""An outsider must not become admin, or guess passwords without a limit."""
from __future__ import annotations

import stat
import uuid

import httpx
import jwt
import pytest
from starlette.requests import Request
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from src.agentrag.adapter import auth_service, rate_limit
from src.agentrag.config import settings
from src.agentrag.database.models import User


@pytest.fixture
def blank_secret(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "jwt_secret"
    monkeypatch.setattr(settings, "JWT_SECRET", None)
    monkeypatch.setattr(auth_service, "GENERATED_JWT_SECRET_PATH", path)
    auth_service._generated_jwt_secret.cache_clear()
    yield path
    auth_service._generated_jwt_secret.cache_clear()


# ── signing secret ───────────────────────────────────────────────────────────


def test_a_token_signed_with_the_old_derived_secret_is_refused(blank_secret):
    guess = f"agentrag-dev-{settings.POSTGRES_PASSWORD}-{settings.POSTGRES_DB}"
    forged = jwt.encode({"sub": str(uuid.uuid4()), "admin": True}, guess, algorithm="HS256")
    assert auth_service.decode_token(forged) is None


def test_the_generated_secret_is_private_and_survives_a_restart(blank_secret):
    first = auth_service.jwt_secret()
    assert len(first) >= 48
    assert stat.S_IMODE(blank_secret.stat().st_mode) == 0o600
    auth_service._generated_jwt_secret.cache_clear()  # another worker, or a restart
    assert auth_service.jwt_secret() == first


def test_no_usable_secret_is_an_error_not_a_guessable_default(blank_secret):
    blank_secret.parent.write_text("a file where the folder should be")
    with pytest.raises(RuntimeError, match="Set JWT_SECRET"):
        auth_service.jwt_secret()


# ── who becomes admin ────────────────────────────────────────────────────────


@pytest.fixture
def boss(monkeypatch):
    email = f"boss-{uuid.uuid4().hex}@clinic.test"
    monkeypatch.setattr(settings, "ADMIN_EMAILS", f"x@y.test, {email.upper()}")
    return email


@pytest.mark.needs_postgres
async def test_password_signup_with_an_admin_address_is_not_admin(db, boss):
    assert (await auth_service.create_user(boss, "secret-1")).is_admin is False
    assert (await auth_service.authenticate(boss, "secret-1")).is_admin is False
    assert await auth_service.authenticate(boss, "wrong") is None


@pytest.mark.needs_postgres
async def test_google_promotes_only_a_verified_address(db, boss):
    profile = {"sub": uuid.uuid4().hex, "email": boss}
    assert (await auth_service.upsert_google_user({**profile, "email_verified": False})).is_admin is False
    assert (await auth_service.upsert_google_user({**profile, "email_verified": True})).is_admin is True


@pytest.mark.needs_postgres
async def test_a_squatters_password_does_not_open_the_promoted_account(db, boss):
    await auth_service.create_user(boss, "squatter")
    owner = await auth_service.upsert_google_user(
        {"sub": uuid.uuid4().hex, "email": boss, "email_verified": True})
    assert owner.is_admin is True
    assert await auth_service.authenticate(boss, "squatter") is None


@pytest.mark.needs_postgres
async def test_make_admin_promotes_an_existing_account_only(db, boss):
    assert await auth_service.make_admin(boss) is False
    user = await auth_service.create_user(boss, "secret-1")
    assert await auth_service.make_admin(boss.upper()) is True
    async with db() as s:
        assert (await s.get(User, user.id)).is_admin is True


# ── long passwords ───────────────────────────────────────────────────────────


@pytest.mark.needs_postgres
@pytest.mark.parametrize("password,status", [
    ("a" * 72, 200),
    ("a" * 73, 400),
    ("ấ" * 24, 200),  # three bytes each
    ("ấ" * 25, 400),
    ("a" * 200, 400),
])
async def test_a_password_that_bcrypt_cannot_take_is_refused_with_the_reason(db, monkeypatch, password, status):
    import main

    monkeypatch.setattr(settings, "AUTH_ALLOW_SIGNUP", True)
    email = f"long-{uuid.uuid4().hex}@clinic.test"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        answer = await ui.post("/auth/signup", json={"email": email, "password": password})
    assert answer.status_code == status, answer.text
    assert (await auth_service.get_user_by_email(email) is not None) is (status == 200)
    if status == 400:
        assert "72 bytes" in answer.json()["detail"]


# ── rate limit ───────────────────────────────────────────────────────────────


class _Valkey:
    def __init__(self):
        self.counts: dict[str, int] = {}

    async def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, *_a):
        pass


async def test_password_guesses_are_limited_per_account(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(rate_limit, "_client", lambda valkey=_Valkey(): valkey)
    monkeypatch.setattr(rate_limit.time, "time", lambda: 1_000_000.0)
    tries = [await rate_limit.login_attempt_allowed("Victim@x.test ") for _ in range(12)]
    assert tries == [True] * rate_limit.LOGIN_ATTEMPTS_PER_MIN + [False] * 2
    assert await rate_limit.login_attempt_allowed("someone@x.test") is True


async def test_login_works_without_valkey():
    assert settings.REDIS_URL is None
    assert await rate_limit.login_attempt_allowed("a@x.test") is True


async def test_the_pictures_of_a_long_scan_do_not_use_up_the_limit(monkeypatch):
    """The page of a 150-page scan loads them all at once, and <img> sends no token."""
    import main

    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN_DEFAULT", 3)
    monkeypatch.setattr(rate_limit, "_client", lambda valkey=_Valkey(): valkey)
    monkeypatch.setattr(rate_limit.time, "time", lambda: 1_000_000.0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as page:
        for path in ("/on/api/images", "/images"):
            pictures = [(await page.get(f"{path}/none-{n}.png")).status_code for n in range(10)]
            assert pictures == [404] * 10
        others = [(await page.post("/on/api/ontology/none")).status_code for _ in range(4)]
    assert others == [404] * 3 + [429]


async def test_waiting_for_documents_does_not_use_up_the_questions(monkeypatch):
    """The page asks for its documents again while they are read. With ten of them the
    minute's 120 requests were gone after 13 seconds, and the next question was refused."""
    import main

    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN_DEFAULT", 2)
    monkeypatch.setattr(rate_limit, "_client", lambda valkey=_Valkey(): valkey)
    monkeypatch.setattr(rate_limit.time, "time", lambda: 1_000_000.0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as page:
        reads = [(await page.get("/ontology/none")).status_code for _ in range(21)]
        assert reads == [404] * 20 + [429]
        assert (await page.post("/ontology/none")).status_code == 404
        # The questions a chat starts with are written by a model, so they count as one.
        starters = [(await page.get("/sources/none/chat/starters")).status_code for _ in range(2)]
        assert starters == [404, 429]


@pytest.mark.parametrize("peer,forwarded,expected", [
    ("172.18.0.5", "6.6.6.6, 203.0.113.9", "ip:203.0.113.9"),  # nginx appended the real client
    ("172.18.0.7", "6.6.6.6, 203.0.113.9, 172.18.0.5", "ip:203.0.113.9"),  # nginx, then the frontend
    ("192.168.1.50", "6.6.6.6", "ip:192.168.1.50"),  # straight to the api: header ignored
])
async def test_a_client_cannot_pick_its_own_rate_limit_key(peer, forwarded, expected):
    seen = []

    async def app(scope, _receive, _send):
        seen.append(rate_limit._actor_key(Request(scope)))

    # The FORWARDED_ALLOW_IPS default in docker-compose.yml.
    proxied = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1,172.16.0.0/12")
    await proxied({"type": "http", "client": (peer, 1234), "scheme": "http",
                   "headers": [(b"x-forwarded-for", forwarded.encode())]}, None, None)
    assert seen == [expected]
