"""The answer model is given the end of the conversation that is on the screen.

With the chat memory switched on, which is the default, it got nothing of the last answer
until a background job was done, and never anything about a picture."""
from __future__ import annotations

import json

import pytest

from src.agentrag.agent.service import AgentService
from src.agentrag.config import settings


@pytest.mark.parametrize("verbosity", [None, "concise", "detailed"])
async def test_the_last_question_and_its_answer_always_go_along(monkeypatch, verbosity):
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", True)
    sent: list[dict] = []

    class _Gateway:
        async def json_response(self, *, user_prompt, **_kw):
            sent.append(json.loads(user_prompt))
            return {"answer": "Kháng sinh [1]."}, 1.0

    said = [("user", "Liều metformin?"), ("assistant", "500 mg."),
            ("user", "Trong ảnh có gì bất thường?"), ("assistant", "Viêm phổi thuỳ. " + "x" * 5000)]
    service = AgentService()
    service.llm_gateway = _Gateway()
    await service._answer("Bệnh này điều trị thế nào?", [{"source": 1, "excerpt": "Kháng sinh."}], [], None,
                          [{"role": role, "content": text} for role, text in said], verbosity=verbosity)
    [question, answer] = sent[0]["chat_history"]
    assert question == {"role": "user", "content": "Trong ảnh có gì bất thường?"}
    assert answer["content"].startswith("Viêm phổi thuỳ.") and len(answer["content"]) == 1200
