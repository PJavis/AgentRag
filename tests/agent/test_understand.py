"""The one call that prepares a search: what it returns, and what happens when it fails."""
from __future__ import annotations

import asyncio
import json

import pytest

from src.agentrag.agent.understand import SearchPlan, understand
from src.agentrag.config import settings

HISTORY = [
    {"role": "user", "content": "Metformin dùng để làm gì?"},
    {"role": "assistant", "content": "Metformin điều trị đái tháo đường típ 2 [1]."},
]


class _Gateway:
    """Answers like the model would; remembers what it was asked."""

    def __init__(self, reply=None, delay: float = 0.0, task_map: dict | None = None):
        self.reply, self.delay, self.task_map, self.calls = reply, delay, task_map or {}, []

    def has_route(self, task: str) -> bool:
        return task in self.task_map

    async def json_response(self, **kw):
        self.calls.append(kw)
        await asyncio.sleep(self.delay)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, 1.0


async def test_a_follow_up_gets_its_subject_from_the_history():
    gateway = _Gateway({"question": "Liều metformin cho người già là bao nhiêu?", "queries": [], "passage": ""})
    plan = await understand("Liều của nó cho người già?", HISTORY, gateway)
    assert plan.question == "Liều metformin cho người già là bao nhiêu?"
    sent = json.loads(gateway.calls[0]["user_prompt"])
    assert "Metformin" in json.dumps(sent["history"], ensure_ascii=False)


async def test_a_first_question_is_never_reworded():
    # The relevance floor is calibrated on scores of the question as typed.
    gateway = _Gateway({"question": "Một câu hỏi khác", "queries": [], "passage": "Đoạn văn."})
    plan = await understand("Liều metformin tối đa?", [], gateway)
    assert (plan.question, plan.passage) == ("Liều metformin tối đa?", "Đoạn văn.")


@pytest.mark.parametrize(
    "typed, rewritten, kept",
    [
        ("Còn ở người cao tuổi thì sao?", "Liều metformin ở người cao tuổi là bao nhiêu?", True),
        ("Tại sao?", "Tại sao metformin chống chỉ định khi suy thận?", True),
        ("Chống chỉ định của nó?", "Chống chỉ định của metformin là gì?", True),
        ("What about its side effects?", "What are the side effects of metformin?", True),
        # A new topic that the model forced back onto the old one.
        ("Triệu chứng viêm ruột thừa?", "Triệu chứng khi dùng metformin là gì?", False),
        ("Liều của nó?", "", False),
        ("Liều của nó?", "Liều " + "rất " * 400, False),
    ],
)
async def test_a_rewrite_that_drops_the_users_words_is_refused(typed, rewritten, kept):
    plan = await understand(typed, HISTORY, _Gateway({"question": rewritten, "queries": [], "passage": ""}))
    assert plan.question == (rewritten if kept else typed)


@pytest.mark.parametrize("reply", [RuntimeError("503"), {}, {"queries": "x", "passage": 3, "question": None}, ["no"]])
async def test_a_failed_call_means_searching_the_question_as_typed(reply):
    assert await understand("Liều của nó?", HISTORY, _Gateway(reply)) == SearchPlan("Liều của nó?")


async def test_a_slow_call_is_cut_off(monkeypatch):
    monkeypatch.setattr(settings, "UNDERSTAND_TIMEOUT_S", 0.05)
    gateway = _Gateway({"question": "Liều metformin?"}, delay=30)
    plan = await asyncio.wait_for(understand("Liều của nó?", HISTORY, gateway), timeout=5)
    assert plan == SearchPlan("Liều của nó?")


async def test_extra_searches_are_cleaned_and_capped(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_PLAN_MAX_SUBQUERIES", 3)
    queries = ["So sánh A và B?", " liều A ", "Liều A", 7, "", "liều B", "tác dụng phụ A", "tác dụng phụ B"]
    plan = await understand("so sánh a và b?", [], _Gateway({"queries": queries}))
    assert plan.queries == ("liều A", "liều B", "tác dụng phụ A")


async def test_the_existing_switches_still_turn_each_part_off(monkeypatch):
    reply = {"question": "q", "queries": ["liều A"], "passage": "Đoạn văn."}
    monkeypatch.setattr(settings, "QUERY_REWRITE_HYDE", False)
    assert (await understand("q", [], _Gateway(reply))).passage is None
    monkeypatch.setattr(settings, "AGENT_PLAN_THEN_EXECUTE_ENABLED", False)
    gateway = _Gateway(reply)
    assert (await understand("q", [], gateway)).queries == ()
    assert gateway.calls == []  # a first question with both parts off needs no call


async def test_history_goes_to_the_model_that_already_sees_it_unless_one_is_set():
    gateway = _Gateway({})
    await understand("Liều của nó?", HISTORY, gateway)
    assert gateway.calls[0]["task"] == "decide"
    gateway = _Gateway({}, task_map={"understand": "some-model"})
    await understand("Liều của nó?", HISTORY, gateway)
    assert gateway.calls[0]["task"] == "understand"


async def test_long_history_is_cut():
    history = [{"role": "user", "content": f"câu {i} " + "x" * 5000} for i in range(50)]
    gateway = _Gateway({})
    await understand("Liều của nó?", history, gateway)
    assert len(gateway.calls[0]["user_prompt"]) < 5000
    assert "câu 49" in gateway.calls[0]["user_prompt"]
