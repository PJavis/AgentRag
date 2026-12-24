"""Google must send the browser back to an address that the browser can open."""
from __future__ import annotations

import httpx
import pytest

import main
from src.agentrag.adapter import auth_service
from src.agentrag.config import settings


@pytest.mark.parametrize("configured, expected", [
    (None, "https://vital.test/api/auth/google/callback"),
    ("", "https://vital.test/api/auth/google/callback"),  # GOOGLE_REDIRECT_URI= in .env
    ("https://old.test/on/api/auth/google/callback", "https://old.test/on/api/auth/google/callback"),
])
async def test_google_returns_to_the_web_app_unless_told_otherwise(monkeypatch, configured, expected):
    """The web app passes the sign-in on, so the API is asked under its own name
    in the compose network, which no browser can open."""
    given = {"GOOGLE_CLIENT_ID": "id", "GOOGLE_CLIENT_SECRET": "secret",
             "GOOGLE_REDIRECT_URI": configured, "FRONTEND_URL": "https://vital.test/"}
    for name, value in given.items():
        monkeypatch.setattr(settings, name, value)
    exchanged = []

    async def google(_code, redirect_uri):
        exchanged.append(redirect_uri)

    monkeypatch.setattr(auth_service, "google_exchange", google)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://api:8000/on/api") as proxy:
        start = await proxy.get("/auth/google/start")
        sent = httpx.URL(start.headers["location"]).params
        await proxy.get("/auth/google/callback", params={"code": "c", "state": sent["state"]})
    # Google compares the two, and both with the addresses registered there.
    assert [sent["redirect_uri"], *exchanged] == [expected, expected]
