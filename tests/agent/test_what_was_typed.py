"""How the words of a message decide what is searched.

A question that held a word such as "chi tiết" or "trình bày" was thrown away, and the one
before it was answered again. One that held a greeting, or "ty" as in "ty thể", was answered
by the model alone, without the documents."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.agentrag.agent import graph_service as gs

FIRST = "Liều insulin nền khởi đầu?"


@pytest.fixture
def searched(monkeypatch):
    """searched(question, *earlier): what the turn searches and answers, streamed or not, after
    these questions of the reader. None: it is small talk."""
    seen: list[dict] = []

    class _Graph:
        async def ainvoke(self, state, config=None):
            seen.append(state)
            return {"answer": "x", **await gs.chitchat_check(state)}

    monkeypatch.setattr(gs, "_GRAPH", _Graph())

    async def ask(question: str, *earlier: str) -> str | None:
        seen.clear()
        history = [m for q in earlier for m in ({"role": "user", "content": q}, {"role": "assistant", "content": "10 đơn vị."})]
        service = gs.GraphAgentService()
        await service.chat(question, chat_history=history)
        async for _ in service.chat_stream(question, chat_history=history):
            pass
        asked, streamed = (state["question"] for state in seen)
        assert asked == streamed
        return None if gs._is_chitchat(asked) else asked

    return ask


# ── a subject of its own ─────────────────────────────────────────────────────


@pytest.mark.parametrize("question", [
    "Tác dụng phụ chi tiết của metformin",
    "Trình bày tác dụng của Paracetamol",
    "Phân tích khí máu động mạch",
    "Phân tích nước tiểu",
    "Tổng quan về suy tim",
    "Tóm tắt phác đồ điều trị lao",
    "Tổng hợp protein diễn ra ở đâu?",
    "Khái quát hệ bạch huyết",
    "Giới thiệu thang điểm Glasgow",
    "Giải thích thêm về cơ chế của insulin",
    "Nói rõ chỉ định của aspirin",
    "Các kỹ thuật mở rộng đường mật",
    "Thời gian tác dụng của glargine có dài hơn NPH không?",
    "Cho ví dụ về thuốc lợi tiểu quai",
    "Overview of heart failure",
    "Explain more about insulin resistance",
    "Tóm tắt nội dung tài liệu",
    "Các bệnh đường hô hấp trên thường gặp",
    "Gãy chi trên ở trẻ em, trình bày cách sơ cứu",
    "Tác dụng của thuốc trên thận",
    "Các bước nội soi phần trên của ống tiêu hoá",
])
async def test_a_question_with_a_subject_is_searched_as_it_was_typed(searched, question):
    assert await searched(question, FIRST) == question


def _buttons(name: str) -> list[str]:
    source = (Path(__file__).parents[2] / "frontend/src/components/source/ChatPanel.tsx").read_text(encoding="utf-8")
    texts = re.findall(r"q: '([^']+)'", re.search(rf"const {name}\b.*?\n  \]", source, re.DOTALL)[0])
    assert texts
    return texts


@pytest.mark.parametrize("question", [*_buttons("FIXED_STARTERS"), *_buttons("INTENT_BUTTONS")])
async def test_a_button_that_asks_about_the_document_does_not_repeat_the_last_question(searched, question):
    assert await searched(question, FIRST) == question


# ── a follow-up ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("question", [
    *_buttons("QUICK_ACTIONS"),
    "chi tiết hơn",
    "viết dài hơn được không?",
    "Bạn giải thích rõ hơn giúp mình với ạ",
    "Mình chưa hiểu, nói rõ hơn đi",
    "Cảm ơn bạn, trình bày chi tiết hơn nhé",
    "Cho ví dụ",
    "Tóm tắt lại ý trên",
    "More detail, please",
    "Cơ chế của phần trên là gì?",
    "Các thuốc trên có dùng được cho phụ nữ có thai không?",
    "So sánh nội dung trên với metformin",
    "Câu trả lời vừa rồi áp dụng cho trẻ em thế nào?",
    "Is the above also true for children?",
])
async def test_a_follow_up_is_searched_together_with_its_subject(searched, question):
    assert await searched(question, FIRST) == f"{FIRST}\n{question}"


@pytest.mark.parametrize("between", [
    ["chi tiết hơn"],
    ["chi tiết hơn", "Cho ví dụ minh hoạ cụ thể cho nội dung trên.", "Cảm ơn bạn nhiều"],
    ["Tổng quan về suy tim", FIRST, "chi tiết hơn"],
])
async def test_the_subject_outlives_several_follow_ups(searched, between):
    assert await searched("chi tiết hơn nữa", FIRST, *between) == f"{FIRST}\nchi tiết hơn nữa"


async def test_what_a_follow_up_added_is_part_of_the_subject(searched):
    compare = "So sánh nội dung trên với metformin"
    assert await searched("chi tiết hơn", FIRST, compare) == f"{FIRST}\n{compare}\nchi tiết hơn"
    # The same question again, because its answer had failed.
    assert await searched(compare, FIRST, compare) == f"{FIRST}\n{compare}"


async def test_a_follow_up_without_a_question_before_it_stays_as_it_is(searched):
    assert await searched("chi tiết hơn") == "chi tiết hơn"
    assert await searched("chi tiết hơn", "Xin chào") == "chi tiết hơn"


# ── small talk ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("message", [
    "Xin chào", "Chào bạn", "Hi", "Hello bạn ơi!", "Chào bác sĩ ạ", "chào buổi sáng", "Alo, có ai ở đó không",
    "Bạn khỏe không?", "How are you today?", "Cảm ơn", "Cảm ơn bạn rất nhiều nhé!", "cám ơn ạ", "ok thanks",
    "Ok cảm ơn bạn", "Thanks a lot", "Thank you so much for your help", "ty", "Mình đã hiểu rồi, cảm ơn bạn",
    "Cảm ơn câu trả lời trên", "Cảm ơn, câu trả lời rất hay và dễ hiểu", "Tạm biệt, hẹn gặp lại", "Bye bye",
])
async def test_small_talk_is_not_searched(searched, message):
    assert await searched(message, FIRST) is None


@pytest.mark.parametrize("question", [
    "Vai trò của ty thể trong tế bào",
    "Chức năng của ty thể",
    "hội chứng Hi Lạp",
    "Chào bạn, cho mình liều metformin cho người cao tuổi",
    "Cảm ơn bạn. Liều paracetamol tối đa cho người cao tuổi",
    "ok cảm ơn, còn trẻ em",
    "Mình đã hiểu cơ chế, chống chỉ định là",
    "Hello, heart failure stages",
    "Chào bạn, phát ban",
])
async def test_a_question_with_a_greeting_is_searched(searched, question):
    assert await searched(question, FIRST) == question
