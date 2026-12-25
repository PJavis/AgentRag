"""What a streamed turn leaves behind. The UI shows the stream once; every later
visit shows the saved message, so that is where the final text, the citations,
the suggestions and the trace id have to be."""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values

from src.agentrag.adapter.models import ExecuteChatRequest
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.chat import turns
from src.agentrag.config import Settings, settings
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

    async def attach(_id, appended, follow_ups):
        log.append(("suggestions saved", appended["message_id"], follow_ups))

    async def remember(_id, question, answer, _stored):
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


async def test_a_broken_answer_is_kept_and_marked_but_not_remembered(turn):
    saved = await turn(_frame("token", text="500"), _frame("error", message="reset"))
    # The web app shows this word as "the answer is not complete".
    assert [(content, kw["extra_metadata"]["reasoning_path"]) for _, _, content, kw in saved] == [("500", "interrupted")]
    # Saved first: the web app reads the conversation again as soon as it sees the error.
    assert [entry[:2] for entry in turn.log[-3:]] == [("shown", "token"), ("saved", "assistant"), ("shown", "error")]


async def test_a_broken_answer_is_kept_without_the_thoughts_before_it(turn):
    # Some models close their thoughts without having opened them, so these are streamed.
    [(_, _, content, _)] = await turn(
        _frame("token", text="Cần xem đoạn 1.</think>"), _frame("token", text="500 mg"), _frame("error"))
    assert content == "500 mg"


# ── a reader who leaves in the middle (Stop, a closed tab) ───────────────────


@pytest.fixture
def leave(turn, monkeypatch):
    """leave(frames, at): what is saved once the request is over, as (text, reasoning_path).
    The reader leaves while the server is
      waiting: all frames are sent, the model is busy with the next one;
      sending: the last frame is still on its way;
      saving:  the answer is being written to the database."""

    async def run(frames: list[str], at: str) -> list[tuple[str, str]]:
        left, saved = asyncio.Event(), []

        class _Store:
            async def get_conversation(self, _id):
                return {"extra_metadata": {}}

            async def append_message(self, conversation_id, role, content, extra_metadata=None, **_kw):
                if role == "user":
                    return
                if at == "saving":
                    left.set()
                await asyncio.sleep(0.02)  # the real one needs a moment as well
                saved.append((content, extra_metadata["reasoning_path"]))
                return {"message_id": "m1"}

        class _Agent:
            async def chat_stream(self, **_kw):
                for frame in frames:
                    yield frame
                if at == "waiting":
                    left.set()
                await asyncio.sleep(30)

        async def send(message):
            if at == "sending" and message.get("body") == frames[-1].encode():
                left.set()
                await asyncio.sleep(30)

        async def receive():
            await left.wait()
            return {"type": "http.disconnect"}

        monkeypatch.setattr(chat, "ConversationStore", _Store)
        monkeypatch.setattr(chat, "get_agent_service", _Agent)
        request = ExecuteChatRequest(session_id=SESSION, message="Liều metformin?")
        response = await chat.execute_chat_stream(request, SimpleNamespace())
        await asyncio.wait_for(response({"type": "http"}, receive, send), 5)
        assert not [entry for entry in turn.log if entry[0] in ("asked for suggestions", "remembered")]
        return saved

    return run


@pytest.mark.parametrize("at", ["waiting", "sending"])
async def test_what_was_said_is_kept_when_the_reader_leaves(leave, at):
    said = [_frame("status", step="answer"), _frame("token", text="500 "), _frame("token", text="mg")]
    assert await leave(said, at) == [("500 mg", "interrupted")]


@pytest.mark.parametrize("at", ["waiting", "sending"])
async def test_nothing_is_kept_when_nothing_was_said(leave, at):
    assert await leave([_frame("status", step="retrieve")], at) == []


@pytest.mark.parametrize("at", ["waiting", "sending", "saving"])
async def test_a_finished_answer_is_saved_once(leave, at):
    said = [_frame("token", text="500 mg"), _frame("done", reasoning_path="semantic")]
    assert await leave(said, at) == [("500 mg", "semantic")]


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


@pytest.mark.parametrize("shipped", [
    Settings.model_fields["DOMAIN_FILTER_ENABLED"].default,
    dotenv_values(Path(__file__).parents[2] / ".env.example")["DOMAIN_FILTER_ENABLED"] == "true",
], ids=["config.py", ".env.example"])
async def test_no_field_is_guessed_with_the_settings_as_shipped(turn, router_guess, monkeypatch, shipped):
    """A passage on kidney failure answers "Metformin chống chỉ định khi nào?" as well as one on
    diabetes. With a guess, those of every other field were left out."""
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", shipped)
    await turn(_frame("done"))
    await turn(_frame("done"), domain_filter={"system": "than_kinh"})
    assert [entry[1] for entry in turn.log if entry[0] == "filters"] == [None, {"systems": ["than_kinh"]}]
    assert router_guess == []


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
