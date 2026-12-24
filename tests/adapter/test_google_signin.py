"""Google must send the browser back to an address that the browser can open, and must not
open an account where sign-up is closed."""
from __future__ import annotations

import uuid

import httpx
import pytest

import main
from src.agentrag.adapter import auth_service
from src.agentrag.config import settings


async def _sign_in(monkeypatch, google) -> tuple[httpx.QueryParams, httpx.Response]:
    """What Google was asked, and where the browser goes in the end."""
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", "secret")
    monkeypatch.setattr(auth_service, "google_exchange", google)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://api:8000/on/api") as proxy:
        start = await proxy.get("/auth/google/start")
        sent = httpx.URL(start.headers["location"]).params
        return sent, await proxy.get("/auth/google/callback", params={"code": "c", "state": sent["state"]})


@pytest.mark.parametrize("configured, expected", [
    (None, "https://vital.test/api/auth/google/callback"),
    ("", "https://vital.test/api/auth/google/callback"),  # GOOGLE_REDIRECT_URI= in .env
    ("https://old.test/on/api/auth/google/callback", "https://old.test/on/api/auth/google/callback"),
])
async def test_google_returns_to_the_web_app_unless_told_otherwise(monkeypatch, configured, expected):
    """The web app passes the sign-in on, so the API is asked under its own name
    in the compose network, which no browser can open."""
    monkeypatch.setattr(settings, "GOOGLE_REDIRECT_URI", configured)
    monkeypatch.setattr(settings, "FRONTEND_URL", "https://vital.test/")
    exchanged = []

    async def google(_code, redirect_uri):
        exchanged.append(redirect_uri)

    sent, _ = await _sign_in(monkeypatch, google)
    # Google compares the two, and both with the addresses registered there.
    assert [sent["redirect_uri"], *exchanged] == [expected, expected]


@pytest.mark.needs_postgres
@pytest.mark.parametrize("signup, known, status", [(False, False, 403), (False, True, 302), (True, False, 302)],
                         ids=["closed, a stranger", "closed, with an account", "open, a stranger"])
async def test_a_google_address_opens_no_account_where_sign_up_is_closed(db, monkeypatch, signup, known, status):
    """Any Google account got one, and with it every document."""
    email = f"person-{uuid.uuid4().hex}@clinic.test"
    if known:
        await auth_service.create_user(email, "secret-1")
    monkeypatch.setattr(settings, "AUTH_ALLOW_SIGNUP", signup)

    async def google(_code, _redirect_uri):
        return {"sub": uuid.uuid4().hex, "email": email.upper(), "email_verified": True}

    _, answer = await _sign_in(monkeypatch, google)
    assert (answer.status_code, "#token=" in answer.headers.get("location", "")) == (status, status == 302)
    assert (await auth_service.get_user_by_email(email) is not None) is (status == 302)
