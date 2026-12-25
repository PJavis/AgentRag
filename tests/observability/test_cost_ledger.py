"""Cost ledger smoke tests (S1)."""
from __future__ import annotations

import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from src.agentrag.config import settings
from src.agentrag.observability import cost as ledger


@pytest.fixture(autouse=True)
def _reset_ledger(monkeypatch):
    monkeypatch.setattr(settings, "LLM_COST_TRACKING_ENABLED", True)
    ledger.reset_ledger()
    yield
    ledger.reset_ledger()


def test_record_then_summary_aggregates():
    ledger.record_llm_call(task="answer", model="gemini-2.5-flash", latency_ms=120, in_text="x" * 40, out_text="y" * 80)
    ledger.record_llm_call(task="answer", model="gemini-2.5-flash", latency_ms=80, in_text="x" * 20, out_text="y" * 40)
    ledger.record_llm_call(task="decide", model="gemini-2.5-flash-lite", latency_ms=50, in_text="x" * 10, out_text="y" * 5)

    s = ledger.cost_summary()
    assert s["total_calls"] == 3
    assert s["per_task"]["answer"]["calls"] == 2
    assert s["per_task"]["decide"]["calls"] == 1
    assert "gemini-2.5-flash" in s["per_model"]


def test_recent_calls_newest_first_with_timestamp_and_id():
    ledger.record_llm_call(task="a", model="m", latency_ms=10, in_text="x", out_text="y")
    ledger.record_llm_call(task="b", model="m", latency_ms=10, in_text="x", out_text="y")
    r = ledger.recent_calls(limit=10)
    assert len(r) == 2
    assert r[0]["task"] == "b"  # newest first
    assert r[1]["task"] == "a"
    assert r[0]["id"] > r[1]["id"]
    for e in r:
        assert "timestamp" in e
        assert e["timestamp"] > 0


def test_recent_calls_respects_limit():
    for i in range(20):
        ledger.record_llm_call(task=f"t{i}", model="m", latency_ms=1, in_text="x", out_text="y")
    r = ledger.recent_calls(limit=5)
    assert len(r) == 5


def test_recent_calls_since_filter():
    ledger.record_llm_call(task="old", model="m", latency_ms=1, in_text="x", out_text="y")
    cut = time.time() + 0.01
    time.sleep(0.02)
    ledger.record_llm_call(task="new", model="m", latency_ms=1, in_text="x", out_text="y")
    r = ledger.recent_calls(limit=10, since=cut)
    assert [e["task"] for e in r] == ["new"]


def test_record_no_op_when_tracking_disabled(monkeypatch):
    monkeypatch.setattr(settings, "LLM_COST_TRACKING_ENABLED", False)
    ledger.record_llm_call(task="x", model="m", latency_ms=1, in_text="x", out_text="y")
    assert ledger.cost_summary()["total_calls"] == 0


class _Valkey:
    """The stream, with a switch for the server."""

    def __init__(self):
        self.up, self.entries = True, []

    def _ask(self):
        if not self.up:
            raise RedisConnectionError("gone")

    def xadd(self, _key, fields, **_kw):
        self._ask()
        self.entries.append((f"{len(self.entries)}-0", fields))

    def xrange(self, _key, min="-", max="+", count=None):
        self._ask()
        return self.entries[:count]


@pytest.fixture
def valkey(monkeypatch):
    server = _Valkey()
    monkeypatch.setattr(ledger, "_sync_client", lambda: server)
    return server


def _call(task):
    ledger.record_llm_call(task=task, model="m", latency_ms=1, in_text="x", out_text="y")


# Until the process was restarted, the costs of all later calls were kept in its
# memory only: missing in the other processes, and lost with it.
def test_the_ledger_is_used_again_when_valkey_is_back(valkey):
    _call("before")
    valkey.up = False
    _call("while it is away")
    assert ledger.cost_summary()["backend"] == "in-process"
    valkey.up = True
    _call("after")
    assert [fields["task"] for _, fields in valkey.entries] == ["before", "after"]
    assert ledger.cost_summary()["backend"] == "valkey"


# Valkey cuts the stream only now and then, so that it holds up to 99 calls more
# than its limit. The newest of them were missing on the cost page.
def test_a_full_ledger_shows_the_newest_call(valkey, monkeypatch):
    monkeypatch.setattr(ledger, "_STREAM_MAXLEN", 3)
    for n in range(5):
        _call(f"call {n}")
    assert ledger.recent_calls(limit=1)[0]["task"] == "call 4"
