"""The comparison that decides whether the pipeline may replace the graph."""
from __future__ import annotations

import json

import pytest

from scripts.eval import compare_backends as cb
from scripts.eval import make_followup_pairs as pairs
from src.agentrag.agent import factory
from src.agentrag.config import settings
from src.agentrag.eval.benchmark_datasets import EvalExample, load_local_jsonl
from src.agentrag.eval.correctness_judge import ensemble
from src.agentrag.retrieval import elasticsearch_retriever

GOLD = "Metformin: người cao tuổi khởi đầu 500 mg mỗi ngày, chỉnh theo eGFR."
HISTORY = [{"role": "user", "content": "Metformin là thuốc gì?"}]


def _row(backend: str, qid: str, gold: bool = True, refused: bool = False, first=1.0, failed=False, **more) -> dict:
    return {"backend": backend, "id": qid, "gold": gold, "refused": refused, "first_word_s": first,
            "total_s": 2.0, "calls": 3, "failed": failed, **more}


def test_history_reaches_the_script_from_the_question_file(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (
        {"id": "a", "question": "Liều của nó?", "gold_contexts": [GOLD], "history": HISTORY,
         "original_question": "Liều metformin?"},
        {"id": "b", "question": "Liều metformin?", "gold_contexts": [GOLD]})), encoding="utf-8")
    rows = load_local_jsonl(str(path))
    assert [ex.history for ex in rows] == [HISTORY, []]
    assert [ex.original_question for ex in rows] == ["Liều metformin?", ""]


@pytest.mark.parametrize("a, b, p", [(0, 0, 1.0), (5, 5, 1.0), (0, 5, 0.0625), (0, 6, 0.03125), (12, 2, 0.01294)])
def test_the_sign_test_matches_the_exact_binomial(a, b, p):
    assert cb.sign_test(a, b) == pytest.approx(p, abs=1e-4) == cb.sign_test(b, a)


def test_the_size_a_question_set_needs():
    # At 25 % (20 %) of questions with a different outcome, 80 % power, 5 % two-sided.
    assert cb.pairs_needed(differing=0.25, gain=0.15) == pytest.approx(85, abs=2)
    assert cb.pairs_needed(differing=0.20, gain=0.10) == pytest.approx(155, abs=2)


def test_only_questions_both_flows_finished_are_compared():
    rows = [_row("graph", "1", gold=False), _row("pipeline", "1"),
            _row("graph", "2"), _row("pipeline", "2", failed=True),
            _row("graph", "3", refused=True, first=3.0), _row("pipeline", "3", first=2.0)]
    s = cb.summarise(rows)
    assert (s["n"], s["failed"]) == (2, {"graph": 0, "pipeline": 1})
    assert s["gold"] == {"n": 2, "graph": 1, "pipeline": 2, "only_graph": 0, "only_pipeline": 1, "p": 1.0}
    assert (s["refused"], s["first_word_s"]) == ({"graph": 1, "pipeline": 0}, {"graph": 2.0, "pipeline": 1.5})
    assert "correct" not in s  # nobody judged the answers


def test_a_question_the_judge_failed_on_does_not_count_as_wrong():
    rows = [_row("graph", "1", correct=True), _row("pipeline", "1", correct=None),
            _row("graph", "2", correct=False), _row("pipeline", "2", correct=True)]
    assert cb.summarise(rows)["correct"] == {
        "n": 1, "graph": 0, "pipeline": 1, "only_graph": 0, "only_pipeline": 1, "p": 1.0}


def test_the_report_names_both_flows_and_the_size_that_would_settle_it():
    rows = [_row(b, str(i), gold=(b == "pipeline" or i > 3)) for i in range(20) for b in cb.BACKENDS]
    text = cb.render(cb.summarise(rows), {"question set": "x.jsonl"})
    assert "| Gold passage reached the answer model | 16 of 20 | 20 of 20 |" in text
    assert "graph only 0, pipeline only 4, p = 0.125" in text
    assert "x.jsonl" in text


async def test_a_turn_is_measured_on_what_the_answer_model_was_given(monkeypatch):
    asked = {}

    class _Service:
        async def chat(self, **kw):
            asked.update(kw, cached=len(elasticsearch_retriever._RESULT_CACHE))
            return {"answer": "500 mg [1].", "citations": [{}], "timings_ms": {"first_token": 700.0},
                    "context": [{"excerpt": GOLD}], "tool_trace": [{"tool_input": {"query": "liều metformin"}}]}

    monkeypatch.setattr(factory, "_pipeline", _Service)
    monkeypatch.setattr(settings, "AGENT_BACKEND", "graph")
    monkeypatch.setitem(elasticsearch_retriever._RESULT_CACHE, "a search of the other flow", {})
    example = EvalExample(id="a", question="Liều của nó?", reference_answer="", gold_contexts=[GOLD], history=HISTORY)
    row = await cb.run_turn("pipeline", example)
    assert (row["gold"], row["refused"], row["searched"], row["failed"]) == (True, False, ["liều metformin"], False)
    assert row["kind"] == "answered"  # "hallucinated" is for questions without an answer
    assert (asked["chat_history"], asked["cached"]) == (HISTORY, 0)
    assert 0.7 <= row["first_word_s"] < 0.8
    assert settings.AGENT_BACKEND == "graph"  # put back


async def test_answers_are_judged_when_a_judge_is_given(monkeypatch):
    class _Service:
        async def chat(self, **kw):
            return {"answer": "500 mg [1]."}

    async def score(question, answer, gold, gold_context, gateway):
        assert (question, answer, gold, gold_context) == ("Liều metformin?", "500 mg [1].", "500 mg", GOLD)
        return ensemble(nugget=1.0, rubric=0.8)

    monkeypatch.setattr(factory, "_pipeline", _Service)
    monkeypatch.setattr(cb, "score_correctness", score)
    # The judge gets the question that can be read without the conversation.
    example = EvalExample(id="a", question="Liều của nó?", reference_answer="500 mg", gold_contexts=[GOLD],
                          history=HISTORY, original_question="Liều metformin?")
    assert (await cb.run_turn("pipeline", example, judge=object()))["correct"] is True


async def test_a_crash_is_a_failed_row_not_a_refusal(monkeypatch):
    class _Service:
        async def chat(self, **kw):
            raise ConnectionError("503")

    monkeypatch.setattr(factory, "_pipeline", _Service)
    row = await cb.run_turn("pipeline", EvalExample(id="a", question="q", reference_answer="", gold_contexts=[GOLD]))
    assert (row["failed"], row["error"]) == (True, "ConnectionError: 503")


async def test_a_question_becomes_a_follow_up_with_the_same_gold():
    class _Gateway:
        def __init__(self, reply):
            self.reply = reply

        async def json_response(self, **kw):
            return self.reply, 1.0

    row = {"id": "a", "question": "Liều metformin cho người già?", "reference_answer": "500 mg", "gold_contexts": [GOLD]}
    pair = await pairs.make_pair(row, _Gateway({"first": "Metformin là gì?", "follow_up": "Liều của nó cho người già?"}))
    assert pair["question"] == "Liều của nó cho người già?"
    assert pair["history"][0] == {"role": "user", "content": "Metformin là gì?"}
    assert (pair["gold_contexts"], pair["original_question"]) == ([GOLD], row["question"])
    # Nothing to refer back to, or the model only repeated the question.
    assert await pairs.make_pair(row, _Gateway({"first": "", "follow_up": ""})) is None
    assert await pairs.make_pair(row, _Gateway({"first": "x", "follow_up": row["question"]})) is None
