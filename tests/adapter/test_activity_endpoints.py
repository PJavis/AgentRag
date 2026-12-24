"""S6 — activity endpoint privacy + admin scope."""
from __future__ import annotations

import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from src.agentrag.adapter.app import adapter
from src.agentrag.config import settings
from src.agentrag.database.models import Document, EventLog, Project, User
from src.agentrag.observability.activity import record_event


@pytest.mark.asyncio
async def test_personal_summary_requires_auth():
    transport = ASGITransport(app=adapter)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.get("/api/activity/summary")
        assert r.status_code in (401, 403)


@pytest.mark.asyncio
async def test_personal_events_requires_auth():
    transport = ASGITransport(app=adapter)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.get("/api/activity/events")
        assert r.status_code in (401, 403)


@pytest.mark.asyncio
async def test_admin_users_blocked_without_token():
    transport = ASGITransport(app=adapter)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.get("/api/admin/activity/users")
        assert r.status_code in (401, 403)


@pytest.mark.asyncio
async def test_admin_events_blocked_without_token():
    transport = ASGITransport(app=adapter)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        r = await ac.get("/api/admin/activity/events")
        assert r.status_code in (401, 403)


@pytest.mark.needs_postgres
@pytest.mark.asyncio
async def test_without_sign_in_the_activity_is_that_of_the_anonymous_person(db, monkeypatch):
    """The page asked for a sign-in that does not exist, so the web app led away from it."""
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "ADAPTER_ADMIN_TOKEN", "operator")
    question, too_many = uuid.uuid4().hex, 10**12  # tokens
    async with db() as s:
        project, somebody = Project(name="p"), User(email=f"{question}@x.vn")
        s.add_all([project, somebody])
        await s.flush()
        theirs = EventLog(user_id=somebody.id, event_type="chat_turn",
                          payload={"question": question, "tokens_in": too_many})
        s.add_all([theirs, *(Document(project_id=project.id, title=question, source_type="pdf",
                                      graph_status="parsing", user_id=owner) for owner in (None, somebody.id))])
        await s.commit()
    await record_event("anonymous", "chat_turn", payload={"question": question, "tokens_in": 7})

    async with AsyncClient(transport=ASGITransport(app=adapter), base_url="http://test/api") as ac:
        answers = [await ac.get(f"/activity/{path}") for path in ("events", "summary", "ingest-progress?limit=500")]
        assert [r.status_code for r in answers] == [200, 200, 200]
        events, summary, ingest = (r.json() for r in answers)
        [mine] = [e for e in events["entries"] if e["payload"].get("question") == question]
        assert (mine["user_id"], mine["payload"]["tokens_in"]) == (None, 7)
        assert summary["counts"]["chat_turn"] and 7 <= summary["tokens_total"] < too_many
        assert [d["title"] for d in ingest["items"]].count(question) == 1
        assert (await ac.get(f"/activity/events/{mine['id']}")).json() == mine
        assert (await ac.get(f"/activity/events/{theirs.id}")).status_code == 404

        # Everybody's activity stays with the operator.
        assert (await ac.get("/admin/activity/events")).status_code == 403
        ac.headers["X-Admin-Token"] = "operator"
        everybody = (await ac.get("/admin/activity/events")).json()["entries"]
        assert {str(theirs.id), mine["id"]} <= {e["id"] for e in everybody}
        assert (await ac.get("/admin/activity/summary")).json()["tokens_total"] >= too_many
        ingest = (await ac.get("/admin/activity/ingest-progress?limit=500")).json()
        assert [d["title"] for d in ingest["items"]].count(question) == 2
    async with db() as s:
        await s.execute(delete(Document).where(Document.title == question))
        await s.commit()
