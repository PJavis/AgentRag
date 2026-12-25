"""A thumbs rating is sent to Langfuse as a score on that turn's trace.

The lookup used the API's ChatMessage model instead of the table. It raised on
every call and the error was swallowed, so no rating ever arrived.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentrag.adapter.models import ChatFeedback
from src.agentrag.adapter.routers import chat
from src.agentrag.chat.history import ConversationStore
from src.agentrag.common import langfuse_client
from src.agentrag.config import settings


@pytest.mark.needs_postgres
async def test_a_rating_is_scored_on_the_trace_of_its_turn(db, monkeypatch):
    scores = []
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(langfuse_client, "score_trace", lambda trace_id, **kw: scores.append((trace_id, kw["value"])))
    store = ConversationStore()
    conv = await store.create_conversation(title="t")
    turn = await store.append_message(
        conv["conversation_id"], role="assistant", content="a", extra_metadata={"langfuse_trace_id": "trace-1"})
    request = SimpleNamespace(state=SimpleNamespace(), headers={}, cookies={})
    await chat.submit_chat_feedback(ChatFeedback(turn_id=turn["message_id"], rating=-1), request)
    assert scores == [("trace-1", -1.0)]


@pytest.mark.needs_postgres
async def test_a_rating_is_kept_when_langfuse_fails(db, monkeypatch):
    def down(*_a, **_kw):
        raise ConnectionError("langfuse is down")

    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(langfuse_client, "score_trace", down)
    store = ConversationStore()
    conv = await store.create_conversation(title="t")
    turn = await store.append_message(conv["conversation_id"], role="assistant", content="a")
    request = SimpleNamespace(state=SimpleNamespace(), headers={}, cookies={})
    assert (await chat.submit_chat_feedback(ChatFeedback(turn_id=turn["message_id"], rating=1), request))["ok"] is True
