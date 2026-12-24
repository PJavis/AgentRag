"""The messages of a chat are read from the database, where they are written.

A copy in Redis was up to five minutes old: when somebody opened the chat while
an answer was being stored, or when Redis had been away for a moment, the newest
question and answer were missing on the page and in what the model was given.
"""
from __future__ import annotations

import json

import pytest
import redis.asyncio

from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings

pytestmark = pytest.mark.needs_postgres


class _RedisWithAnOldCopy:
    async def get(self, _key):
        return json.dumps([{"role": "user", "content": "old"}])

    async def set(self, *_args, **_kw):
        return True

    async def delete(self, *_keys):
        return 0


@pytest.fixture
async def chat(db, monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "redis://x")
    monkeypatch.setattr(redis.asyncio.Redis, "from_url", lambda *_a, **_kw: _RedisWithAnOldCopy())
    store = ConversationStore()
    conversation = (await store.create_conversation("Liều"))["conversation_id"]
    for number in range(5):
        await store.append_message(conversation, "user", f"question {number}")
    return store, conversation


async def test_what_was_stored_is_there(chat):
    store, conversation = chat
    assert [m["content"] for m in await store.list_messages(conversation)] == [f"question {n}" for n in range(5)]


async def test_the_model_gets_the_newest_ones_in_their_order(chat):
    store, conversation = chat
    assert [m["content"] for m in await store.list_messages(conversation, limit=2)] == ["question 3", "question 4"]
