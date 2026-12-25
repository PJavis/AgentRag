"""Deleting a chat or an account must not leave patient text behind.

Facts extracted from a deleted chat stayed in Elasticsearch, attached images
and uploaded originals stayed on disk, and after an account wipe the old token
still worked and recreated the account.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

import main
from src.agentrag.adapter import auth_service
from src.agentrag.adapter.account_deletion import delete_user_data
from src.agentrag.chat import structmem
from src.agentrag.chat.history import ConversationStore, chat_upload_dir
from src.agentrag.config import settings
from src.agentrag.database.models import Conversation, Document, EventLog, Project, User
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.worker import functions

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def purged(tmp_path, monkeypatch):
    """Conversation ids whose chat memory was purged; files go to tmp_path."""
    ids: list[str] = []

    async def _refresh(**_kw):
        pass

    async def _delete_by_query(*, index, body, **_kw):
        assert index == settings.CHAT_MEMORY_INDEX
        ids.extend(body["query"]["bool"]["should"][0]["terms"]["conversation_id.keyword"])

    class _Store:
        client = SimpleNamespace(indices=SimpleNamespace(refresh=_refresh), delete_by_query=_delete_by_query)

        async def delete_document(self, *_a, **_kw):
            return {}

    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", _Store)
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(settings, "ORIGINALS_DIR", str(tmp_path / "originals"))
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    return ids


def _attach_image(conversation_id) -> None:
    folder = chat_upload_dir(str(conversation_id))
    folder.mkdir(parents=True)
    (folder / "xray.jpg").write_bytes(b"x")


async def _user(db, **kw) -> User:
    async with db() as s:
        user = User(id=uuid.uuid4(), email=f"{uuid.uuid4()}@t.test", **kw)
        s.add(user)
        await s.commit()
        return user


async def _get(path: str, token: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as c:
        return await c.get(path, headers={"Authorization": f"Bearer {token}"})


async def test_deleting_a_chat_removes_its_memory_images_and_question_text(db, purged):
    async with db() as s:
        chat, other = Conversation(id=uuid.uuid4()), Conversation(id=uuid.uuid4())
        s.add_all([chat, other])
        s.add(EventLog(event_type="chat_turn", target_kind="conversation", target_id=chat.id,
                       payload={"message": "bệnh nhân Nguyễn Văn A", "reasoning_path": "semantic"}))
        await s.commit()
    _attach_image(chat.id)
    _attach_image(other.id)

    assert await ConversationStore().delete_conversation(str(chat.id)) is True

    assert purged == [str(chat.id)]
    assert not chat_upload_dir(str(chat.id)).exists()
    assert chat_upload_dir(str(other.id)).exists()
    async with db() as s:
        payload = (await s.execute(select(EventLog.payload).where(EventLog.target_id == chat.id))).scalar_one()
    assert payload == {"reasoning_path": "semantic"}


async def test_memory_written_while_the_chat_was_being_deleted_is_removed(db, purged, monkeypatch):
    async with db() as s:
        chat = Conversation(id=uuid.uuid4())
        s.add(chat)
        await s.commit()
    answer = await ConversationStore().append_message(str(chat.id), "assistant", "a")
    turns: list[str] = []

    class _Memory:
        async def process_turn(self, conversation_id, **_kw):
            turns.append(conversation_id)
            await ConversationStore().delete_conversation(conversation_id)  # the user, mid-job
            purged.clear()

        async def count_unconsolidated(self, _conversation_id):
            return 0

    monkeypatch.setattr(structmem, "chat_memory_service", _Memory)
    job = {"conversation_id": str(chat.id), "user_message": "q", "assistant_message": "a",
           "turn_id": answer["message_id"], "turn_timestamp": answer["created_at"]}

    await functions.chat_memory({}, **job)
    assert purged == [str(chat.id)]
    await functions.chat_memory({}, **job)  # a job that starts after the delete
    assert turns == [str(chat.id)]


async def test_account_wipe_removes_files_and_refuses_the_old_token(db, purged, tmp_path):
    user = await _user(db, is_admin=True)
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(id=uuid.uuid4(), project_id=project.id, user_id=user.id, source_type="pdf", title="benh-an")
        chat = Conversation(id=uuid.uuid4(), user_id=user.id)
        s.add_all([doc, chat])
        await s.commit()
    _attach_image(chat.id)
    originals = tmp_path / "originals"
    originals.mkdir()
    (originals / f"{doc.id}.pdf").write_bytes(b"%PDF")
    (originals / "someone-else.pdf").write_bytes(b"%PDF")
    token = auth_service.issue_token(user)
    assert (await _get("/on/api/notebooks", token)).status_code == 200
    assert (await _get("/conversations", token)).status_code == 200

    await delete_user_data(str(user.id))

    assert [p.name for p in originals.iterdir()] == ["someone-else.pdf"]
    assert not chat_upload_dir(str(chat.id)).exists()
    assert purged == [str(chat.id)]
    assert (await _get("/on/api/notebooks", token)).status_code == 401
    assert (await _get("/conversations", token)).status_code == 401  # admin routes too
    async with db() as s:
        assert await s.get(User, user.id) is None


async def test_a_token_that_outlived_a_reset_database_still_heals(db):
    # `make reset-data` empties the users table; that is not an account wipe.
    lost = SimpleNamespace(id=uuid.uuid4(), email=f"{uuid.uuid4()}@t.test", name="U", is_admin=False)
    assert await auth_service.ensure_user_row(str(lost.id), lost.email, lost.name, False) is True
    async with db() as s:
        assert (await s.get(User, lost.id)).email == lost.email
