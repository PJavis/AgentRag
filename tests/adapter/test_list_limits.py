"""How many rows a list can be asked for. A negative or a huge number reached
Postgres and came back as a bare 500, or as a list without its first message."""
from __future__ import annotations

import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from src.agentrag.adapter import auth_service
from src.agentrag.config import settings
from src.agentrag.database.models import Conversation, EventLog, User

LISTS = [
    "/documents",
    "/conversations",
    "/conversations/{chat}/messages",
    "/on/api/sources",
    "/on/api/activity/events",
    "/on/api/activity/ingest-progress",
    "/on/api/admin/activity/events",
    "/on/api/admin/activity/ingest-progress",
    "/on/api/metrics/cost/recent",
]


@pytest.mark.parametrize("path, name, value", [
    *((path, "limit", value) for path in LISTS for value in (0, 501)),
    *(("/on/api/sources", "offset", value) for value in (-1, 2**31)),
])
def test_a_number_out_of_range_is_refused_and_named(monkeypatch, path, name, value):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    client = TestClient(main.app, raise_server_exceptions=False)
    answer = client.get(path.format(chat=uuid.uuid4()), params={name: value})
    assert answer.status_code == 422, answer.text
    assert answer.json()["detail"][0]["loc"] == ["query", name]


@pytest.mark.needs_postgres
async def test_every_list_gives_up_to_500_rows(db, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    async with db() as s:
        admin = User(email=f"{uuid.uuid4()}@example.org", is_admin=True)
        s.add(admin)
        await s.flush()
        chat = Conversation(user_id=admin.id)
        s.add_all([chat, *(EventLog(user_id=admin.id, event_type="search") for _ in range(201))])
        await s.commit()
    signed_in = {"Authorization": f"Bearer {auth_service.issue_token(admin)}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://t", headers=signed_in
    ) as api:
        for path in LISTS:
            answer = await api.get(path.format(chat=chat.id), params={"limit": 500})
            assert answer.status_code == 200, (path, answer.text)
        events = await api.get("/on/api/activity/events", params={"limit": 500})
        last = await api.get("/on/api/sources", params={"offset": 2**31 - 1})
    assert len(events.json()["entries"]) == 201
    assert (last.status_code, last.json()) == (200, [])
