"""A model that fails does not make a document without facts.

Without credit, or during an outage, every passage came back empty. The document was "done"
with no facts, and the empty results were kept: deleting the file and adding it again did not
ask the model either.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from src.agentrag.config import settings
from src.agentrag.database.models import Document
from src.agentrag.graph import graph_jobs, structmem_service
from src.agentrag.graph.structmem_service import StructMemService
from tests.services.test_deleted_during_ingest import _extract_facts, indexed, memory  # noqa: F401
from tests.services.test_reingest_in_place import ingest  # noqa: F401


def _error(status: int, message: str = "no", code: str | None = None) -> openai.APIStatusError:
    kind = {400: openai.BadRequestError, 401: openai.AuthenticationError, 429: openai.RateLimitError,
            500: openai.InternalServerError}.get(status, openai.APIStatusError)
    response = httpx.Response(status, request=httpx.Request("POST", "http://model"))
    return kind(message, response=response, body={"code": code})


class _Model:
    """`answer(passage)`: what the model says about it, or raises."""

    def __init__(self):
        self.asked: list[str] = []
        self.answer = self.a_fact

    @staticmethod
    def a_fact(passage: str) -> str:
        return json.dumps({"factual_entries": [{"content": f"Sự kiện: {passage}"}]})

    async def create(self, *, messages, **_kw):
        passage = messages[1]["content"].split("Passage:\n")[1].split("\n\nExtract")[0]
        self.asked.append(passage)
        await asyncio.sleep(0)
        answer = self.answer(passage)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


@pytest.fixture
def model(monkeypatch, tmp_path) -> _Model:
    model = _Model()
    for name, value in {"EXTRACTION_PROVIDER": "ollama", "STRUCTMEM_CACHE_DIR": str(tmp_path / "facts"),
                        "STRUCTMEM_CHUNK_RETRIES": 0, "STRUCTMEM_MAX_CONCURRENCY": 1}.items():
        monkeypatch.setattr(settings, name, value)
    return model


@pytest.fixture
def service(model) -> StructMemService:
    service = StructMemService()
    service._client = SimpleNamespace(chat=SimpleNamespace(completions=model))
    return service


def _passages(count: int) -> list[dict]:
    return [{"content": f"đoạn {n}", "content_hash": str(n)} for n in range(count)]


async def _facts(service: StructMemService, passages: list[dict]) -> list[str]:
    results = await service.sync_chunks(passages, group_id="g", document_ref="d")
    return [fact["content"] for result in results for fact in result["factual_entries"]]


@pytest.mark.needs_postgres
@pytest.mark.parametrize("error, reason", [
    (_error(500, "overloaded"), "overloaded"), (_error(402, "Insufficient Balance"), "Insufficient Balance"),
    (openai.APIConnectionError(message="Connection error.", request=httpx.Request("POST", "http://model")), "Connection"),
])
async def test_the_document_says_that_its_facts_are_missing(  # noqa: F811
    db, indexed, memory, model, service, monkeypatch, tmp_path, error, reason,  # noqa: F811
):
    async def _service():
        return service

    def _fails(_passage):
        raise error

    async def _state():
        async with db() as s:
            doc = await s.get(Document, indexed)
        return doc.graph_status, reason in (doc.graph_last_error or ""), len(memory.facts)

    monkeypatch.setattr(graph_jobs, "_get_structmem_service", _service)
    model.answer = _fails
    assert await _extract_facts(db, indexed, tmp_path) == []
    assert await _state() == ("done_partial", True, 0)

    model.answer = model.a_fact  # and the file is ingested again
    await _extract_facts(db, indexed, tmp_path)
    assert await _state() == ("done", False, 1)


async def test_a_passage_the_model_refuses_does_not_cost_the_others_their_facts(model, service):
    """For example one that is too long. It is asked again when the file is, the others are not."""
    def _refuses_one(passage):
        if passage == "đoạn 1":
            raise _error(400, "too long")
        return model.a_fact(passage)

    model.answer = _refuses_one
    assert await _facts(service, _passages(3)) == ["Sự kiện: đoạn 0", "Sự kiện: đoạn 2"]
    model.answer, model.asked = model.a_fact, []
    assert len(await _facts(service, _passages(3))) == 3
    assert set(model.asked) == {"đoạn 1"}


@pytest.mark.parametrize("reply", ["Xin lỗi, tôi không thể", "[]", '{"factual_entries": "none"}'])
async def test_a_reply_that_cannot_be_read_is_no_failure(model, service, reply):
    model.answer = lambda _passage: reply
    assert await _facts(service, _passages(2)) == []


@pytest.fixture
def clock(monkeypatch):
    """Waiting takes no time, but the clock goes on."""
    clock, sleep = SimpleNamespace(now=0.0), asyncio.sleep

    async def _sleep(seconds):
        clock.now += seconds
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _sleep)
    monkeypatch.setattr(structmem_service.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(settings, "STRUCTMEM_CHUNK_RETRIES", 3)
    monkeypatch.setattr(settings, "STRUCTMEM_CHUNK_TIMEOUT_SECONDS", 300)
    return clock


async def test_a_document_outlasts_some_minutes_without_answers(model, service, clock):
    """A model with few calls a minute refuses the rest of them. One passage that was given
    up took the facts of the whole document with it."""
    def _limited(passage):
        if clock.now < 180:
            raise _error(429, "rate limit")
        return model.a_fact(passage)

    model.answer = _limited
    assert len(await _facts(service, _passages(100))) == 100


@pytest.mark.parametrize("error, seconds", [
    (_error(429, "rate limit"), 330), (_error(429, "no credit", "insufficient_quota"), 30), (_error(500), 30)])
async def test_it_does_not_wait_for_ever(model, service, clock, error, seconds):
    def _fails(_passage):
        raise error

    model.answer = _fails
    with pytest.raises(type(error)):
        await _facts(service, _passages(100))
    assert 20 < clock.now <= seconds


async def test_nobody_asks_on_when_the_time_of_the_job_is_up(model, service):
    """The other passages went on in the background, next to the job that came after it."""
    job = asyncio.create_task(_facts(service, _passages(50)))
    while not model.asked:
        await asyncio.sleep(0)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    asked = len(model.asked)
    await asyncio.sleep(0.1)
    assert len(model.asked) == asked < 10
