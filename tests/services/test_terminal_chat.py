"""The chat in the terminal, `python cli.py chat`."""
from __future__ import annotations

import io
import json

import pytest
from rich.console import Console

from src.agentrag.chat.history import ConversationStore
from src.agentrag.cli import chat, state


def _frame(event: str, **data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@pytest.mark.needs_postgres
async def test_a_turn_follows_the_same_rules_as_in_the_web_app(db, monkeypatch, tmp_path):
    histories = []

    class _Agent:
        async def chat_stream(self, question, document_title, chat_history):
            histories.append([m["content"] for m in chat_history])
            yield _frame("token", text="Tài liệu không đề cập ")
            yield _frame("token", text="[1][2].")
            yield _frame("done", answer="Tài liệu không đề cập.", citations=[])

    typed = iter(["Thời tiết hôm nay?", "Còn ngày mai?", "/quit"])
    screen = Console(file=io.StringIO(), width=100)
    monkeypatch.setattr(screen, "input", lambda *_: next(typed))
    monkeypatch.setattr(chat, "console", screen)
    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(state, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(state, "_STATE_FILE", tmp_path / "state.json")

    await chat._chat_loop(None, None)

    # The first question has no history: it is searched for as it was typed.
    assert histories == [[], ["Thời tiết hôm nay?", "Tài liệu không đề cập."]]
    # The tokens are a draft. What counts is the text of `done`, whose markers all have a source.
    assert "Tài liệu không đề cập." in screen.file.getvalue()
    assert "[1]" not in screen.file.getvalue()
    stored = await ConversationStore().list_messages(state.get_active_conversation()[0], limit=10)
    assert [m["content"] for m in stored] == [
        "Thời tiết hôm nay?", "Tài liệu không đề cập.", "Còn ngày mai?", "Tài liệu không đề cập."]


async def test_a_broken_answer_comes_without_the_thoughts_before_it():
    class _Agent:
        async def chat_stream(self, **_kw):
            yield _frame("token", text="Cần xem đoạn 1.</think>500 mg")
            yield _frame("error", message="reset by peer")

    assert await chat._stream_turn(_Agent(), "Liều?", None, []) == ("500 mg", [], {})
