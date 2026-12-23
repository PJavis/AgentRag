"""What a streamed turn leaves behind. The UI shows the stream once; every later
visit shows the saved message, so that is where the final text, the citations,
the suggestions and the trace id have to be."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from src.agentrag.adapter.models import ExecuteChatRequest
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.chat import turns
from src.agentrag.config import settings
from src.agentrag.retrieval.context import current_retrieval_filters
from src.agentrag.services import container

SESSION = str(uuid.uuid4())


def _frame(event: str, **data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@pytest.fixture
def turn(monkeypatch):
    """turn(frames) runs one streamed turn with an agent that emits `frames`.
    `turn.log` is the order in which things happened."""
    log: list = []

    class _Store:
        async def get_conversation(self, _id):
            return {"extra_metadata": {}}

        async def append_message(self, conversation_id, role, content, **kw):
            log.append(("saved", role, content, kw))
            return {"message_id": "m1"}

    class _Agent:
        async def chat_stream(self, **kw):
            log.append(("filters", current_retrieval_filters()))
            for frame in run.frames:
                yield frame

    async def suggest(**kw):
        log.append(("asked for suggestions", kw["answer"]))
        return ["Còn gì nữa?"]

    async def attach(_store, _id, appended, follow_ups):
        log.append(("suggestions saved", appended["message_id"], follow_ups))

    async def remember(_id, question, answer):
        log.append(("remembered", question, answer))

    async def nothing(*_a, **_kw):
        return None

    async def no_history(*_a, **_kw):
        return []

    monkeypatch.setattr(chat, "ConversationStore", _Store)
    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(followups, "generate_followups", suggest)
    monkeypatch.setattr(turns, "attach_follow_ups", attach)
    monkeypatch.setattr(turns, "record_turn_memory", remember)
    monkeypatch.setattr(chat, "load_history", no_history)
    for name in ("_resolve_document_hint", "_resolve_turn_scope", "_single_scope_title"):
        monkeypatch.setattr(chat, name, nothing)
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", False)

    async def run(*frames, **body):
        run.frames = frames
        request = ExecuteChatRequest(session_id=SESSION, message="Liều metformin?", **body)
        response = await chat.execute_chat_stream(request, SimpleNamespace())
        async for frame in response.body_iterator:
            log.append(("shown", frame.split("\n", 1)[0].removeprefix("event: ")))
        return [entry for entry in log if entry[0] == "saved" and entry[1] == "assistant"]

    run.log = log
    return run


async def test_the_final_text_and_its_trace_are_saved(turn):
    # A refusal loses its citation markers after they were already on screen.
    saved = await turn(
        _frame("token", text="Không có thông tin [1]."),
        _frame("done", answer="Không có thông tin.", citations=[], langfuse_trace_id="t-1"),
    )
    [(_, _, content, kw)] = saved
    assert content == "Không có thông tin."
    assert kw["extra_metadata"]["langfuse_trace_id"] == "t-1"


async def test_without_a_final_text_the_tokens_are_saved(turn):
    [(_, _, content, _)] = await turn(_frame("token", text="500 "), _frame("token", text="mg"), _frame("done"))
    assert content == "500 mg"


async def test_the_answer_is_safe_before_anything_slow_happens(turn):
    await turn(_frame("token", text="500 mg"), _frame("done"))
    steps = [entry[0] if entry[0] != "shown" else f"shown {entry[1]}" for entry in turn.log]
    assert steps[-5:] == [
        "saved", "shown done", "asked for suggestions", "suggestions saved", "remembered"]


async def test_a_broken_answer_is_kept_but_not_remembered(turn):
    saved = await turn(_frame("token", text="500"), _frame("error", message="reset"))
    assert [content for _, _, content, _ in saved] == ["500"]
    assert not [entry for entry in turn.log if entry[0] in ("asked for suggestions", "remembered")]


async def test_an_answer_that_quotes_the_protocol_is_saved_whole(turn):
    # Frames used to be recognised by a substring of the whole frame.
    [(_, _, content, _)] = await turn(_frame("token", text="event: error"), _frame("done"))
    assert content == "event: error"


# ── which medical field the search is limited to ─────────────────────────────


@pytest.fixture
def router_guess(monkeypatch):
    calls: list[str] = []

    class _Router:
        async def classify(self, question):
            calls.append(question)
            # Below the confidence threshold the router returns its top three.
            return SimpleNamespace(systems=["noi_tiet", "than_kinh", "tim_mach"], specialties=["duoc_ly"])

    monkeypatch.setattr(container, "get_container", lambda: SimpleNamespace(domain_router=_Router(), llm=None))
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", True)
    monkeypatch.setattr(settings, "AGENT_BACKEND", "graph")
    return calls


async def test_an_unsure_guess_searches_every_field_it_names(turn, router_guess):
    await turn(_frame("done"))
    [(_, filters)] = [entry for entry in turn.log if entry[0] == "filters"]
    assert filters == {"systems": ["noi_tiet", "than_kinh", "tim_mach"], "specialties": ["duoc_ly"]}


async def test_the_field_picked_in_the_ui_wins(turn, router_guess):
    await turn(_frame("done"), domain_filter={"system": "tim_mach"})
    [(_, filters)] = [entry for entry in turn.log if entry[0] == "filters"]
    assert (filters, router_guess) == ({"systems": ["tim_mach"]}, [])


async def test_the_pipeline_does_not_guess(turn, router_guess, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_BACKEND", "pipeline")
    await turn(_frame("done"))
    assert router_guess == []
    assert [entry for entry in turn.log if entry[0] == "filters"] == [("filters", None)]


async def test_left_out_sources_reach_the_search_and_stop_the_name_hint(turn, monkeypatch):
    asked = []

    async def scope(*args):
        asked.append(args)
        return []

    async def hint(*_a):
        asked.append("hint")

    monkeypatch.setattr(chat, "_resolve_turn_scope", scope)
    monkeypatch.setattr(chat, "_resolve_document_hint", hint)
    await turn(_frame("done"), excluded_source_ids=["a"])
    await turn(_frame("done"), excluded_source_ids=[])  # everything ticked is a choice too
    assert asked == [(None, None, None, ["a"]), (None, None, None, [])]
