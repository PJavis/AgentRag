"""local_cross_encoder backend — defaults + validation (no model download)."""
from __future__ import annotations

import copy

import pytest

from src.agentrag.config import settings
from src.agentrag.config_validation import _validate_retrieval_reranker_settings
from src.agentrag.retrieval import reranker
from src.agentrag.retrieval.reranker import LLMReranker


def test_local_backend_rejects_api_model_name():
    # backend=local but model is an API/chat name (the silent OSError trap):
    # CrossEncoder would try to load "gemini-2.5-flash-lite" from HuggingFace.
    s = copy.copy(settings)
    s.RETRIEVAL_RERANK_ENABLED = True
    s.RETRIEVAL_RERANK_BACKEND = "local_cross_encoder"
    s.RETRIEVAL_RERANK_MODEL = "gemini-2.5-flash-lite"
    with pytest.raises(ValueError, match="cross-encoder"):
        _validate_retrieval_reranker_settings(s)


def test_local_backend_accepts_hf_cross_encoder():
    s = copy.copy(settings)
    s.RETRIEVAL_RERANK_ENABLED = True
    s.RETRIEVAL_RERANK_BACKEND = "local_cross_encoder"
    s.RETRIEVAL_RERANK_MODEL = "dengcao/bge-reranker-v2-m3"
    _validate_retrieval_reranker_settings(s)  # no raise


def test_local_backend_defaults_to_bge(monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "local_cross_encoder")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_MODEL", None)
    r = LLMReranker()
    assert r.backend == "local_cross_encoder"
    assert r.model == "dengcao/bge-reranker-v2-m3"
    assert r.client is None  # no API client for local backend


def test_local_backend_validation_passes_without_model():
    s = copy.copy(settings)
    s.RETRIEVAL_RERANK_ENABLED = True
    s.RETRIEVAL_RERANK_BACKEND = "local_cross_encoder"
    s.RETRIEVAL_RERANK_MODEL = None
    _validate_retrieval_reranker_settings(s)  # no raise — reranker defaults the model


def test_local_backend_disabled_short_circuits():
    s = copy.copy(settings)
    s.RETRIEVAL_RERANK_ENABLED = False
    _validate_retrieval_reranker_settings(s)  # no raise


def test_local_backend_scores_numpy_array(monkeypatch):
    # CrossEncoder.predict returns a numpy array; the shared scoring helper must
    # not test it for truthiness ("truth value of an array is ambiguous").
    import asyncio

    import numpy as np

    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "local_cross_encoder")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TOP_N", 20)
    r = LLMReranker()

    class _Model:
        def predict(self, pairs):
            return np.array([-1.0, 2.0], dtype=np.float32)

    monkeypatch.setattr(r, "_get_local_cross_encoder", lambda: _Model())
    out, ok, reason = asyncio.run(
        r.maybe_rerank("q", [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}], top_k=2, force=True)
    )
    assert ok and reason == "ok_local_cross_encoder"
    assert [c["id"] for c in out] == ["b", "a"]


def test_local_backend_stores_predict_probability_unchanged(monkeypatch):
    # CrossEncoder.predict already returns sigmoid(logit); rerank_score must be
    # that probability, not sigmoid of it (the pre-2026-10-04 0.5–0.731 squeeze).
    import asyncio

    import numpy as np

    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "local_cross_encoder")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TOP_N", 20)
    r = LLMReranker()

    class _Model:
        def predict(self, pairs):
            return np.array([0.000016, 0.853], dtype=np.float32)

    monkeypatch.setattr(r, "_get_local_cross_encoder", lambda: _Model())
    out, ok, _ = asyncio.run(
        r.maybe_rerank("q", [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}], top_k=2, force=True)
    )
    assert ok
    assert out[0]["rerank_score"] == pytest.approx(0.853, abs=1e-4)
    assert out[1]["rerank_score"] == pytest.approx(0.000016, abs=1e-6)


async def test_the_model_is_loaded_once_per_process(monkeypatch):
    # /search and source chat build a retriever per request, and the agent holds
    # three. Each used to load its own copy of a 2 GB model.
    import asyncio
    import sys
    import time
    from types import SimpleNamespace

    loads = []

    class _CrossEncoder:
        def __init__(self, name, **_kw):
            loads.append(name)
            time.sleep(0.05)

        def predict(self, pairs):
            return [0.5] * len(pairs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=_CrossEncoder))
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "local_cross_encoder")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_MODEL", "test/model-loaded-once")
    pool = [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}]
    replies = await asyncio.gather(
        *(LLMReranker().maybe_rerank("q", [dict(c) for c in pool], top_k=2, force=True) for _ in range(4)))
    assert all(ok for _, ok, _ in replies)
    assert loads == ["test/model-loaded-once"]


@pytest.fixture
def hub(monkeypatch):
    """A model that loads slowly; `hub.broken` makes it fail."""
    import sys
    import threading
    from types import SimpleNamespace

    state = SimpleNamespace(loads=[], broken=False, go_on=threading.Event())

    class _CrossEncoder:
        def __init__(self, name, **_kw):
            state.loads.append(name)
            state.go_on.wait(5)
            if state.broken:
                raise OSError("huggingface.co cannot be reached")

        def predict(self, pairs):
            return [0.5] * len(pairs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=_CrossEncoder))
    monkeypatch.setattr(reranker, "_CROSS_ENCODERS", {})
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_ENABLED", True)
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "local_cross_encoder")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_MODEL", "test/slow")
    yield state
    state.go_on.set()


PASSAGES = [{"id": "a", "content": "x"}, {"id": "b", "content": "y"}]


async def test_the_model_is_loaded_before_the_first_question(hub):
    """The first question started a download of about 2 GB, and it and those after it ran out
    of time until the model was there."""
    import asyncio

    loading = reranker.load_in_background()
    question = asyncio.create_task(LLMReranker().maybe_rerank("q", [dict(p) for p in PASSAGES], top_k=2))
    await asyncio.sleep(0.1)
    hub.go_on.set()
    assert (await question)[1:] == (True, "ok_local_cross_encoder")
    loading.join(5)
    assert hub.loads == ["test/slow"]


async def test_after_a_failed_download_the_next_question_tries_again(hub, caplog):
    hub.broken = True
    hub.go_on.set()
    reranker.load_in_background().join(5)
    assert "huggingface.co cannot be reached" in caplog.text
    hub.broken = False
    assert (await LLMReranker().maybe_rerank("q", [dict(p) for p in PASSAGES], top_k=2))[1]
    assert hub.loads == ["test/slow"] * 2


@pytest.mark.parametrize("name, value", [("RETRIEVAL_RERANK_ENABLED", False), ("RETRIEVAL_RERANK_BACKEND", "tei")])
def test_a_model_that_is_not_used_is_not_loaded(hub, monkeypatch, name, value):
    monkeypatch.setattr(settings, name, value)
    assert reranker.load_in_background() is None
    assert hub.loads == []
