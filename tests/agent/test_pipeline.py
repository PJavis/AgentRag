"""The pipeline flow: understand the question, search once, stream the answer.

The models, Elasticsearch and the cross-encoder are replaced; the merging, the
relevance floor, the prompts and the event protocol are the real ones.
"""
from __future__ import annotations

import asyncio
import inspect
import json

import pytest

from src.agentrag.agent import pipeline as pl
from src.agentrag.agent.service import BUSY_MESSAGE
from src.agentrag.config import settings
from src.agentrag.retrieval.context import set_document_scope

HISTORY = [
    {"role": "user", "content": "Metformin dùng để làm gì?"},
    {"role": "assistant", "content": "Metformin điều trị đái tháo đường típ 2 [1]."},
]
FOLLOW_UP = "Liều của nó cho người già?"
IN_FULL = "Liều metformin cho người già là bao nhiêu?"
DOSE = "Metformin: người già khởi đầu 500 mg mỗi ngày."


class _Gateway:
    def __init__(self, plan=None, answer=("Khởi đầu ", "500 mg [1]."), wait: asyncio.Event | None = None):
        self.plan, self.answer, self.wait = plan or {}, answer, wait
        self.answers: list[dict] = []
        self.left_early = False

    def has_route(self, task):
        return False

    async def json_response(self, **kw):
        if self.wait:
            await self.wait.wait()
        return self.plan, 1.0

    async def text_response(self, **kw):
        return "Chào bạn!"

    async def stream_text(self, system_prompt, user_prompt, task="answer", model=None, image_urls=None):
        self.answers.append({"system": system_prompt, "user": json.loads(user_prompt), "model": model, "images": image_urls})
        try:
            for part in self.answer:
                if isinstance(part, Exception):
                    raise part
                if isinstance(part, asyncio.Event):
                    await part.wait()
                    continue
                yield part
        except (asyncio.CancelledError, GeneratorExit):
            self.left_early = True
            raise


class _Search:
    """Finds a passage when the query names its subject."""

    def __init__(self, passages: dict[str, str], fail: str | None = None):
        self.passages, self.fail, self.calls = passages, fail, []
        self.started = asyncio.Event()

    async def search(self, **kw):
        self.calls.append(kw)
        self.started.set()
        if self.fail is not None and self.fail in kw["query"]:
            raise ConnectionError("elasticsearch is down")
        hits = [
            {"content_hash": word, "document_title": "d", "content": text, "rrf_score": 0.01}
            for word, text in self.passages.items()
            if word in f"{kw['query']} {kw.get('dense_query') or ''}".lower()
        ]
        return {"mode": kw["mode"], "results": hits}


class _Scorer:
    def __init__(self, score: float = 0.9):
        self.score, self.questions = score, []

    async def maybe_rerank(self, query, items, top_k, force=False, depth=None):
        self.questions.append(query)
        for item in items[:depth]:
            item["rerank_score"] = self.score
        return items, True, "ok"


@pytest.fixture
def make(monkeypatch):
    """Builds the service with fakes at its three outside connections."""
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_ENABLED", True)
    monkeypatch.setattr(settings, "RETRIEVAL_RELEVANCE_GATE_ENABLED", True)
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", True)
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", False)
    monkeypatch.setattr(settings, "VISION_ANSWER_MODEL", "")

    async def no_database(citations):
        return None

    monkeypatch.setattr(pl, "_attach_source_ids", no_database)

    def build(gateway, search, score=0.9):
        service = pl.PipelineAgentService()
        service._inner.llm_gateway = gateway
        service._retriever = search
        service._assembler._reranker = _Scorer(score)
        return service

    return build


def _parse(frame: str) -> tuple[str, dict]:
    event, data = frame.strip().split("\n", 1)
    return event.removeprefix("event: "), json.loads(data.removeprefix("data: "))


async def _events(service, question=FOLLOW_UP, **kw) -> list[tuple[str, dict]]:
    async def read():
        return [_parse(f) async for f in service.chat_stream(question=question, **kw)]

    return await asyncio.wait_for(read(), timeout=10)


def _text(events) -> str:
    return "".join(d["text"] for e, d in events if e == "token")


METFORMIN = {"metformin": DOSE}
# Two passages, because a single candidate is never scored.
TWO = {"metformin": DOSE, "người già": "Paracetamol: người già dùng liều thường."}


async def test_a_follow_up_is_searched_and_ranked_with_its_subject(make):
    gateway, search = _Gateway({"question": IN_FULL}), _Search(TWO)
    service = make(gateway, search)
    events = await _events(service, chat_history=HISTORY)
    assert [c["query"] for c in search.calls] == [FOLLOW_UP, IN_FULL]
    assert service._assembler._reranker.questions == [IN_FULL]
    asked = gateway.answers[0]["user"]
    assert (asked["question"], asked["question_in_full"]) == (FOLLOW_UP, IN_FULL)
    assert DOSE in json.dumps(asked["context"], ensure_ascii=False)
    done = events[-1]
    assert done[0] == "done"
    assert DOSE in [c["excerpt"] for c in done[1]["citations"]]
    assert done[1]["answer"] == _text(events) == "Khởi đầu 500 mg [1]."


async def test_the_answer_is_shown_while_the_model_is_still_writing(make):
    seen = asyncio.Event()
    service = make(_Gateway(answer=("Khởi đầu ", seen, "500 mg [1].")), _Search(METFORMIN))
    texts = []
    async with asyncio.timeout(10):
        async for frame in service.chat_stream(question="Liều metformin?"):
            event, data = _parse(frame)
            if event == "token":
                texts.append(data["text"])
                seen.set()  # the model writes the rest only after the first part was shown
    assert texts == ["Khởi đầu ", "500 mg [1]."]


async def test_the_typed_question_is_searched_without_waiting_for_the_model(make):
    search = _Search(METFORMIN)
    # The understanding call returns only once a search has started.
    service = make(_Gateway(wait=search.started), search)
    assert (await _events(service, question="Liều metformin?"))[-1][0] == "done"


async def test_extra_queries_and_the_passage_widen_one_ranking(make):
    plan = {"queries": ["thuốc aspirin"], "passage": "Đoạn văn về warfarin."}
    search = _Search({"metformin": DOSE, "aspirin": "Aspirin 81 mg.", "warfarin": "Warfarin 5 mg."})
    service = make(_Gateway(plan), search)
    result = await service.chat("Liều metformin?")
    assert {c["content_hash"] for c in result["context"]} == {"metformin", "aspirin", "warfarin"}
    assert service._assembler._reranker.questions == ["Liều metformin?"]
    assert all(c["rerank"] is False for c in search.calls)


async def test_every_search_stays_inside_the_documents_of_the_turn(make):
    search = _Search(METFORMIN)
    service = make(_Gateway({"question": IN_FULL, "queries": ["thuốc aspirin"], "passage": "x"}), search)
    set_document_scope(["doc-1"])
    try:
        await _events(service, chat_history=HISTORY, document_title="Dược thư")
    finally:
        set_document_scope(None)
    assert len(search.calls) == 3
    assert all(c["filters"] == {"document_ids": ["doc-1"]} for c in search.calls)
    assert all(c["document_title"] == "Dược thư" for c in search.calls)


async def test_one_failed_search_does_not_stop_the_answer(make):
    service = make(_Gateway({"queries": ["thuốc aspirin"]}), _Search(METFORMIN, fail="aspirin"))
    assert (await _events(service, question="Liều metformin?"))[-1][0] == "done"


async def test_a_dead_search_engine_is_an_error_not_a_refusal(make):
    gateway = _Gateway()
    events = await _events(make(gateway, _Search(METFORMIN, fail="")), question="Liều metformin?")
    assert events[-1] == ("error", {"message": "elasticsearch is down"})
    assert gateway.answers == []


async def test_nothing_relevant_is_refused_without_asking_the_model(make):
    gateway = _Gateway()
    events = await _events(make(gateway, _Search(TWO), score=0.01), question="Liều metformin cho người già?")
    assert gateway.answers == []
    assert "không có thông tin" in _text(events)
    assert events[-1][1]["citations"] == []


async def test_a_refusal_over_weak_context_cites_nothing(make, monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RELEVANCE_GATE_ENABLED", False)
    service = make(_Gateway(answer=("Tài liệu không có thông tin này [1].",)), _Search(TWO), score=0.01)
    name, done = (await _events(service, question="Liều metformin cho người già?"))[-1]
    assert (name, done["answer"], done["citations"]) == ("done", "Tài liệu không có thông tin này.", [])


async def test_an_answer_that_breaks_off_ends_with_an_error(make):
    service = make(_Gateway(answer=("Khởi đầu ", ConnectionError("reset by peer"))), _Search(METFORMIN))
    events = await _events(service, question="Liều metformin?")
    assert events[-1] == ("error", {"message": "reset by peer"})
    assert _text(events) == "Khởi đầu "  # saved as it is, and marked as interrupted


@pytest.mark.parametrize("answer", [(), ("  ", "\n")])
async def test_a_model_that_says_nothing_is_reported_as_busy(make, answer):
    service = make(_Gateway(answer=answer), _Search(METFORMIN))
    assert (await _events(service, question="Liều metformin?"))[-1] == ("error", {"message": BUSY_MESSAGE})
    result = await service.chat("Liều metformin?")
    assert (result["answer"], result["timed_out"]) == (BUSY_MESSAGE, True)


async def test_a_stuck_turn_ends_with_the_busy_message(make, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TOTAL_TIMEOUT_S", 0.1)
    service = make(_Gateway(answer=(asyncio.Event(),)), _Search(METFORMIN))
    assert (await _events(service, question="Liều metformin?"))[-1] == ("error", {"message": BUSY_MESSAGE})
    assert (await service.chat("Liều metformin?"))["timed_out"] is True


async def test_leaving_the_page_stops_the_model(make):
    gateway = _Gateway(answer=("Khởi đầu ", asyncio.Event()))
    stream = make(gateway, _Search(METFORMIN)).chat_stream(question="Liều metformin?")
    async with asyncio.timeout(10):
        async for frame in stream:
            if frame.startswith("event: token"):
                break
        await stream.aclose()
        while not gateway.left_early:
            await asyncio.sleep(0.01)


async def test_small_talk_is_answered_without_a_search(make):
    search = _Search(METFORMIN)
    events = await _events(make(_Gateway(), search), question="xin chào")
    assert _text(events) == "Chào bạn!"
    assert events[-1][1]["reasoning_path"] == "chitchat"
    assert search.calls == []


async def test_images_are_shown_to_the_vision_model_with_text_as_the_fallback(make, monkeypatch):
    monkeypatch.setattr(settings, "VISION_ANSWER_MODEL", "gemini-2.5-flash")

    class _ImageSearch(_Search):
        async def search(self, **kw):
            out = await super().search(**kw)
            for hit in out["results"]:
                hit.update(segment_type="image", image_url="http://x/1.png")
            return out

    class _Blind(_Gateway):
        async def stream_text(self, *a, **kw):
            if kw.get("image_urls"):
                raise RuntimeError("no vision")
            async for part in super().stream_text(*a, **kw):
                yield part

    gateway = _Gateway()
    await _events(make(gateway, _ImageSearch(METFORMIN)), question="Liều metformin?")
    assert gateway.answers[0]["images"] == ["http://x/1.png"]
    gateway = _Blind()
    events = await _events(make(gateway, _ImageSearch(METFORMIN)), question="Liều metformin?", model_override="m")
    assert _text(events) == "Khởi đầu 500 mg [1]."
    assert (gateway.answers[0]["images"], gateway.answers[0]["model"]) == ([], "m")


async def test_both_flows_can_be_called_and_read_the_same_way(make, monkeypatch):
    from src.agentrag.agent import graph_service as gs

    class _Graph:
        async def ainvoke(self, initial, config=None):
            return {"answer": "x", "packed_context": [], "tool_trace": []}

    monkeypatch.setattr(gs, "_GRAPH", _Graph())
    graph, straight = gs.GraphAgentService(), make(_Gateway(), _Search(METFORMIN))
    for method in ("chat", "chat_stream"):
        assert inspect.signature(getattr(graph, method)) == inspect.signature(getattr(straight, method))
    question = "Liều metformin?"
    assert set(await graph.chat(question)) <= set(await straight.chat(question))
    ours, theirs = [await _events(s, question=question) for s in (straight, graph)]
    assert set(theirs[-1][1]) <= set(ours[-1][1])
    assert {"total", "plan", "tool", "assemble", "answer", "first_token"} <= set(ours[-1][1]["timings_ms"])
