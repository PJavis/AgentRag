"""Request fields that only one provider understands."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentrag.agent.llm import AgentLLM
from src.agentrag.config import settings
from src.agentrag.observability import cost


@pytest.fixture
def call(monkeypatch):
    """call(model, task) makes one JSON and one streamed call; returns both requests."""
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "k")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=40))

    class _Stream:
        async def __aiter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="mg"))], usage=None)
            yield SimpleNamespace(choices=[], usage=usage)

    async def run(model, task):
        requests = []

        async def create(self, **kw):
            requests.append(kw)
            if kw.get("stream"):
                return _Stream()
            message = SimpleNamespace(content='{"a": 1}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

        monkeypatch.setattr(AgentLLM, "_create", create)
        llm = AgentLLM(model_override=model)
        await llm.json_response("s", "u", task=task)
        assert [t async for t in llm.stream_text("s", "u", task=task)] == ["mg"]
        return requests

    return run


async def test_thinking_is_switched_off_for_the_listed_tasks_only(call, monkeypatch):
    monkeypatch.setattr(settings, "DEEPSEEK_NO_THINKING_TASKS", "answer, understand")
    off = {"thinking": {"type": "disabled"}}
    assert [r.get("extra_body") for r in await call("deepseek-v4-flash", "answer")] == [off, off]
    assert [r.get("extra_body") for r in await call("deepseek-v4-flash", "eval_judge")] == [None, None]
    # Another provider may refuse a field it does not know.
    assert [r.get("extra_body") for r in await call("gemini-2.5-flash", "answer")] == [None, None]


async def test_by_default_the_provider_decides(call):
    assert settings.DEEPSEEK_NO_THINKING_TASKS == ""
    assert [r.get("extra_body") for r in await call("deepseek-v4-flash", "answer")] == [None, None]


async def test_reasoning_is_visible_in_the_cost_log(call, monkeypatch):
    monkeypatch.setattr(settings, "LLM_COST_TRACKING_ENABLED", True)
    before = len(cost._LEDGER)
    requests = await call("deepseek-v4-flash", "answer")
    entries = list(cost._LEDGER)[before:]
    # Streams report their usage only when asked to.
    assert requests[1]["stream_options"] == {"include_usage": True}
    assert [(e["out_tokens"], e["reasoning_tokens"], e["usage_source"]) for e in entries] == [(50, 40, "provider")] * 2
