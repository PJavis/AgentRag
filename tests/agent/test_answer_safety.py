"""What the answer step is given, and what it is told when nothing fits.

Runs the live path (ContextAssembler, AgentService._answer, the graph nodes).
The refusal prompt used to exist only in a function nothing called.
"""
from __future__ import annotations

import asyncio
import json


from src.agentrag.agent import graph_service as gs
from src.agentrag.agent.context import ContextAssembler
from src.agentrag.agent.service import (
    BUSY_MESSAGE,
    LOW_RELEVANCE_RULE,
    AgentService,
    _is_thin_context,
)
from src.agentrag.config import settings
from src.agentrag.services.llm_gateway import LLMGateway

QUESTION = "Liều metformin tối đa cho bệnh nhân suy thận mạn giai đoạn ba là bao nhiêu"


def _chunk(i: int, content: str, score: float | None = None) -> dict:
    chunk = {"content_hash": f"h{i}", "document_title": f"d{i}", "content": content, "rrf_score": 0.01}
    return {**chunk, "rerank_score": score} if score is not None else chunk


def _pack(chunks: list[dict]) -> list[dict]:
    return ContextAssembler()._stage_rank_trim(QUESTION, chunks)


def test_the_best_reranked_chunk_beats_chunks_the_reranker_never_saw(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_MAX_CONTEXT_TOKENS", 600)
    # Unscored candidates repeat the question's words, which the fallback
    # heuristic counts at 0.2 each.
    pool = [_chunk(i, f"{QUESTION} " * 3) for i in range(30)]
    pool.append(_chunk(99, "eGFR 30-44: giảm còn 1000 mg mỗi ngày.", score=0.95))
    assert _pack(pool)[0]["content_hash"] == "h99"


def test_an_out_of_corpus_question_is_recognised_as_such(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_MAX_CONTEXT_TOKENS", 600)
    pool = [_chunk(i, f"{QUESTION} " * 3) for i in range(30)]
    pool += [_chunk(100 + i, "không liên quan", score=0.02) for i in range(20)]
    assert _is_thin_context(_pack(pool), settings.RETRIEVAL_RELEVANCE_MIN_PROB) is True


# ── the live prompt ──────────────────────────────────────────────────────────


class _Gateway:
    def __init__(self, answer="Liều tối đa 1000 mg [1]."):
        self.calls: list[dict] = []
        self.answer = answer

    async def json_response(self, **kw):
        self.calls.append(kw)
        return {"answer": self.answer, "citations": [], "highlights": []}, 1.0


async def _live_prompt(score: float) -> str:
    service = AgentService()
    service.llm_gateway = _Gateway()
    await service._answer(QUESTION, [_chunk(1, "x", score=score)], [], None, None)
    return service.llm_gateway.calls[0]["system_prompt"]


async def test_low_relevance_context_adds_the_rule_to_the_live_prompt(monkeypatch):
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", True)
    assert LOW_RELEVANCE_RULE in await _live_prompt(0.02)
    assert LOW_RELEVANCE_RULE not in await _live_prompt(0.9)
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", False)
    assert LOW_RELEVANCE_RULE not in await _live_prompt(0.02)


async def test_the_gray_band_gate_reaches_the_live_prompt(monkeypatch):
    just_over = settings.RETRIEVAL_RELEVANCE_MIN_PROB + 0.01
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", True)
    monkeypatch.setattr(settings, "ANSWERABILITY_GATE_ENABLED", False)
    assert LOW_RELEVANCE_RULE not in await _live_prompt(just_over)
    monkeypatch.setattr(settings, "ANSWERABILITY_GATE_ENABLED", True)
    assert LOW_RELEVANCE_RULE in await _live_prompt(just_over)


async def test_the_answer_model_reads_a_passage_to_its_end(monkeypatch):
    """A passage of 512 tokens has up to 2,500 characters in English. The prompt had the first 1,500."""
    monkeypatch.setattr(settings, "RETRIEVAL_INCLUDE_RAW_QUERY", False)
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_ENABLED", False)
    passage = "Amiodarone interacts with warfarin. " * 60 + "Loading dose: 200 mg three times daily."
    found = await ContextAssembler().assemble(QUESTION, [{"results": [_chunk(1, passage)]}])
    service = AgentService()
    service.llm_gateway = _Gateway()
    await service._answer(QUESTION, found["packed_context"], [], None, None)
    assert passage in service.llm_gateway.calls[0]["user_prompt"]


# ── the model picker ─────────────────────────────────────────────────────────


async def test_the_picked_model_answers(monkeypatch):
    gateway = _Gateway()
    monkeypatch.setattr(gs._INNER, "llm_gateway", gateway)

    class _AnswerOnly:
        async def ainvoke(self, initial, config=None):
            return await gs.answer_node({**initial, "packed_context": [_chunk(1, "x", 0.9)], "tool_trace": []})

    monkeypatch.setattr(gs, "_GRAPH", _AnswerOnly())
    service = gs.GraphAgentService()
    frames = [f async for f in service.chat_stream(question=QUESTION, model_override="deepseek-v4-pro")]
    assert not [f for f in frames if f.startswith("event: error")]
    await service.chat(question=QUESTION, model_override="gemini-2.5-pro")
    await service.chat(question=QUESTION)
    assert [c.get("model") for c in gateway.calls] == ["deepseek-v4-pro", "gemini-2.5-pro", None]


async def test_the_gateway_calls_the_picked_model_not_the_routed_one(monkeypatch):
    class _Client:
        def __init__(self, name):
            self.name = name

        async def json_response(self, *_a, **_kw):
            return {"by": self.name}

    gateway = LLMGateway()
    monkeypatch.setattr(gateway, "_client_for_model", _Client)
    monkeypatch.setattr(gateway, "_resolve_client", lambda *_a, **_kw: _Client("routed"))
    assert (await gateway.json_response("s", "u", task="answer", model="picked"))[0] == {"by": "picked"}
    assert (await gateway.json_response("s", "u", task="answer"))[0] == {"by": "routed"}


# ── the time limit ───────────────────────────────────────────────────────────


async def test_a_stuck_stream_ends_with_a_busy_error(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TOTAL_TIMEOUT_S", 0.05)

    class _Stuck:
        async def ainvoke(self, initial, config=None):
            await asyncio.sleep(30)

    monkeypatch.setattr(gs, "_GRAPH", _Stuck())

    async def collect():
        return [f async for f in gs.GraphAgentService().chat_stream(question="q")]

    frames = await asyncio.wait_for(collect(), timeout=5)
    assert frames[-1].startswith("event: error")
    assert json.loads(frames[-1].split("data: ", 1)[1])["message"] == BUSY_MESSAGE
