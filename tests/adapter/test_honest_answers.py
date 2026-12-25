"""What the UI's API answers when it cannot do what was asked.

A malformed id was a server error. Saving an API key, a setting or a default
prompt, or rebuilding the index, was a success that changed nothing.
"""
from __future__ import annotations

import re

import httpx
import pytest

import main
from src.agentrag.adapter.app import adapter
from src.agentrag.config import settings


@pytest.fixture(autouse=True)
def no_login(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


async def _ask(method: str, path: str, **kw) -> httpx.Response:
    transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t/on") as ui:
        return await ui.request(method, path, json={}, **kw)


def _calls_with_a_malformed_id():
    for path, operations in adapter.openapi()["paths"].items():
        for method, operation in operations.items():
            if "_id}" in path:
                yield method, re.sub(r"{\w+}", "abc", path)
            for p in operation.get("parameters", []):
                if p["in"] == "query" and p["name"].endswith("_id"):
                    yield method, re.sub(r"{\w+}", "abc", path) + f"?{p['name']}=abc"


@pytest.mark.parametrize("method, path", sorted(set(_calls_with_a_malformed_id())))
async def test_a_malformed_id_names_nothing(method, path):
    assert (await _ask(method, path)).status_code == 404


@pytest.mark.parametrize("method, path", [
    ("put", "/api/settings"),
    ("post", "/api/chat/context"),
    ("post", "/api/notebooks/11111111-1111-4111-8111-111111111111/context"),
    ("post", "/api/credentials"),
    ("post", "/api/credentials/migrate-from-env"),
    ("post", "/api/embed"),
    ("post", "/api/embeddings/rebuild"),
    ("post", "/api/commands/jobs"),
    ("post", "/api/models/auto-assign"),
    ("put", "/api/transformations/default-prompt"),
])
async def test_nothing_claims_to_have_saved_what_it_dropped(method, path):
    assert (await _ask(method, path)).status_code in (404, 405)


@pytest.mark.parametrize("login, admin, expected", [(True, False, 403), (True, True, 200), (False, False, 200)])
async def test_with_logins_only_an_admin_clears_everyones_cost_figures(monkeypatch, login, admin, expected):
    from src.agentrag.adapter import auth
    from src.agentrag.observability import cost

    async def _known(**user):
        return True

    cleared = []
    monkeypatch.setattr(cost, "clear_shared_ledger", lambda: cleared.append(1))
    monkeypatch.setattr(settings, "AUTH_ENABLED", login)
    monkeypatch.setattr(auth, "ensure_user_row", _known)
    monkeypatch.setattr(auth, "_identity_from_token",
                        lambda token: auth.AuthIdentity("u", None, None, is_admin=admin))

    answer = await _ask("post", "/api/metrics/cost/reset", headers={"Authorization": "Bearer x"})

    assert (answer.status_code, len(cleared)) == (expected, int(expected == 200))
