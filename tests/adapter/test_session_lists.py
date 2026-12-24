"""A notebook lists all its chats. The list used to be cut from the 200 newest
conversations of the whole system, so a chat disappeared once others were busy."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime

import httpx
import pytest

import main
from src.agentrag.config import settings
from src.agentrag.database.models import ChatMessage, Conversation, Document, Project

pytestmark = pytest.mark.needs_postgres


@pytest.fixture(autouse=True)
def no_login(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


@pytest.mark.parametrize("kind, path", [
    ("notebook_id", "/chat/sessions?notebook_id={id}"), ("source_id", "/sources/{id}/chat/sessions")])
async def test_an_old_chat_stays_in_its_list(db, kind, path):
    mine = str(uuid.uuid4())
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        s.add(Document(id=uuid.UUID(mine), project_id=project.id, title="Metformin.pdf", source_type="pdf"))
        old = Conversation(id=uuid.uuid4(), title="Hội chẩn", extra_metadata={kind: mine},
                           created_at=datetime(2020, 1, 1, tzinfo=UTC))
        s.add_all([old, *(Conversation(id=uuid.uuid4(), extra_metadata={kind: "khác"}) for _ in range(201))])
        await s.flush()
        s.add_all([ChatMessage(conversation_id=old.id, role=role, content="x") for role in ("user", "assistant")])
        await s.commit()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        listed = (await ui.get(path.format(id=mine))).json()

    assert [(c["id"], c["title"], c["message_count"]) for c in listed] == [(str(old.id), "Hội chẩn", 2)]
