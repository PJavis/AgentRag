#!/usr/bin/env python
"""Ask both chat flows (AGENT_BACKEND=graph and =pipeline) the same questions.

It answers what has to be known before the pipeline becomes the default: does the
gold passage reach the answer model as often, does the pipeline refuse less or more,
how long until the first word, and how many model calls a turn costs.

    # single questions, then follow-ups (make_followup_pairs.py writes those)
    uv run python scripts/eval/compare_backends.py --eval-set data/eval/prod_corpus_evalset.jsonl
    uv run python scripts/eval/compare_backends.py --eval-set data/eval/followups.jsonl

It needs the running stack and the corpus the questions were made from. Every
question is asked twice, one turn at a time, and the flow that goes first alternates.
--judge also scores both answers (three more model calls per answer, task eval_judge).

How many questions: at 25 % of questions with a different outcome, 85 show a gain of
15 points; at 20 %, 155 show a gain of 10. The report says what the run itself needs.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import date
from math import ceil, comb, sqrt
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentrag.config import settings
from src.agentrag.eval.benchmark_datasets import EvalExample, load_local_jsonl
from src.agentrag.eval.correctness_judge import score_correctness
from src.agentrag.eval.miss_buckets import gold_overlap
from src.agentrag.eval.refusal import classify_refusal

BACKENDS = ("graph", "pipeline")
#: The limits oracle_probe and miss_buckets use.
GOLD_OVERLAP = 0.35
CORRECT = 0.5


def sign_test(a: int, b: int) -> float:
    """Exact two-sided p-value for `a` against `b` questions won by one flow only."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n) if n else 1.0


def pairs_needed(differing: float, gain: float) -> int:
    """Questions needed to show `gain` when that share of questions has a different
    outcome in the two flows (McNemar's test, 5 % two-sided, 80 % power)."""
    return ceil((1.96 * sqrt(differing) + 0.8416 * sqrt(max(differing - gain**2, 0.0))) ** 2 / gain**2)


async def run_turn(backend: str, example: EvalExample, *, judge: Any = None) -> dict[str, Any]:
    from src.agentrag.agent.factory import get_agent_service
    from src.agentrag.observability import cost
    from src.agentrag.retrieval import elasticsearch_retriever

    row: dict[str, Any] = {"backend": backend, "id": example.id, "question": example.question, "failed": False}
    configured, settings.AGENT_BACKEND = settings.AGENT_BACKEND, backend
    # The second flow must not be served the searches of the first one.
    elasticsearch_retriever._RESULT_CACHE.clear()
    last_call = cost._LEDGER[-1]["id"] if cost._LEDGER else -1
    started = time.perf_counter()
    try:
        out = await get_agent_service().chat(
            question=example.question,
            chat_history=example.history or None,
            conversation_id=f"compare-{backend}-{example.id}",
        )
    except Exception as exc:
        return {**row, "failed": True, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        settings.AGENT_BACKEND = configured
    total = time.perf_counter() - started
    answer = out.get("answer") or ""
    if out.get("timed_out") or not answer.strip():
        return {**row, "failed": True, "error": "timed out" if out.get("timed_out") else "empty answer"}

    packed = [{"content": hit.get("content") or hit.get("excerpt") or ""} for hit in out.get("context") or []]
    kind = classify_refusal(answer, out.get("citations"))
    if kind == "hallucinated" and example.gold_contexts:
        kind = "answered"  # confident is only wrong when the documents have no answer
    # The graph shows its answer when all of it is written.
    first_token = (out.get("timings_ms") or {}).get("first_token")
    row |= {
        "answer": answer,
        "gold": gold_overlap(packed, example.gold_contexts) >= GOLD_OVERLAP,
        "kind": kind,
        "refused": kind in ("abstained", "hedged_cited"),
        "searched": [(s.get("tool_input") or {}).get("query") for s in out.get("tool_trace") or []],
        "first_word_s": round(first_token / 1000 if first_token else total, 3),
        "total_s": round(total, 3),
        "calls": sum(e["id"] > last_call for e in cost._LEDGER) if settings.LLM_COST_TRACKING_ENABLED else None,
    }
    if judge is not None:
        try:
            score = await score_correctness(
                example.original_question or example.question, answer,
                example.reference_answer, "\n".join(example.gold_contexts), judge,
            )
            row["correct"] = score.mean >= CORRECT
        except Exception as exc:
            row |= {"correct": None, "judge_error": f"{type(exc).__name__}: {exc}"}
    return row


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Numbers over the questions that both flows finished."""
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_id.setdefault(row["id"], {})[row["backend"]] = row
    pairs = [p for p in by_id.values() if len(p) == 2 and not any(r["failed"] for r in p.values())]
    out: dict[str, Any] = {
        "n": len(pairs),
        "failed": {b: sum(r["failed"] for r in rows if r["backend"] == b) for b in BACKENDS},
        "refused": {b: sum(p[b]["refused"] for p in pairs) for b in BACKENDS},
    }
    for measure in ("gold", "correct"):
        both = [p for p in pairs if all(p[b].get(measure) is not None for b in BACKENDS)]
        if not both:
            continue
        only = {b: sum(p[b][measure] and not p[other][measure] for p in both)
                for b, other in zip(BACKENDS, reversed(BACKENDS))}
        out[measure] = {
            "n": len(both),
            **{b: sum(p[b][measure] for p in both) for b in BACKENDS},
            **{f"only_{b}": only[b] for b in BACKENDS},
            "p": round(sign_test(*only.values()), 4),
        }
    for measure in ("first_word_s", "total_s", "calls"):
        values = {b: [p[b][measure] for p in pairs if p[b][measure] is not None] for b in BACKENDS}
        out[measure] = {b: round(median(v), 2) if v else None for b, v in values.items()}
    return out


def render(summary: dict[str, Any], about: dict[str, Any], unanswerable: dict[str, dict[str, int]] | None = None) -> str:
    def line(name: str, value) -> str:
        return f"| {name} | " + " | ".join(str(value(b)) for b in BACKENDS) + " |"

    labels = {"gold": "Gold passage reached the answer model", "correct": "Answer judged correct"}
    judged = [m for m in labels if m in summary]
    n = summary["n"]
    out = ["# Graph flow and pipeline flow on the same questions", ""]
    out += [f"- {name}: {value}" for name, value in about.items()]
    out += ["", f"{n} questions finished by both flows.", "", "| | graph | pipeline |", "|---|---|---|"]
    out += [line(labels[m], lambda b, m=m: f"{summary[m][b]} of {summary[m]['n']}") for m in judged]
    out += [
        line("Refused to answer", lambda b: f"{summary['refused'][b]} of {n}"),
        line("Seconds to the first word, median", lambda b: summary["first_word_s"][b]),
        line("Seconds to the whole answer, median", lambda b: summary["total_s"][b]),
        line("Model calls per turn, median",
             lambda b: "not counted" if summary["calls"][b] is None else summary["calls"][b]),
        line("Turns that failed", lambda b: summary["failed"][b]),
        "",
    ]
    for m in judged:
        s = summary[m]
        differing = (s["only_graph"] + s["only_pipeline"]) / s["n"]
        out.append(f"{labels[m]}: graph only {s['only_graph']}, pipeline only {s['only_pipeline']}, "
                   f"p = {s['p']} (exact sign test).")
        if differing:
            # Fewer differing questions than the gain itself cannot happen.
            out.append(f"With {differing:.0%} of questions differing, about "
                       f"{pairs_needed(max(differing, 0.10), 0.10)} questions show a gain of 10 points.")
        out.append("")
    for name, counts in (unanswerable or {}).items():
        shown = ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items()))
        out.append(f"Questions the documents do not answer, {name}: {shown}.")
    return "\n".join(out).rstrip() + "\n"


async def main(args: argparse.Namespace) -> None:
    from src.agentrag.eval.corpus_fingerprint import (
        check_fingerprint,
        compute_corpus_fingerprint,
        read_evalset_fingerprint,
    )
    from src.agentrag.services.llm_gateway import LLMGateway

    if settings.ANSWER_CACHE_ENABLED:
        raise SystemExit("ANSWER_CACHE_ENABLED=true: the graph would answer from its cache. Turn it off first.")
    ok, message = check_fingerprint(
        evalset_fp=read_evalset_fingerprint(args.eval_set), live_fp=await compute_corpus_fingerprint(),
        allow_mismatch=args.allow_corpus_mismatch,
    )
    if message:
        print(f"[compare] {message}", flush=True)
    if not ok:
        raise SystemExit(2)
    if not settings.LLM_COST_TRACKING_ENABLED:
        print("[compare] LLM_COST_TRACKING_ENABLED=false: model calls are not counted", flush=True)

    judge = LLMGateway() if args.judge else None
    rows: list[dict[str, Any]] = []
    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.parent.mkdir(parents=True, exist_ok=True)

    async def ask(examples: list[EvalExample], judge: Any) -> list[dict[str, Any]]:
        asked = []
        for i, example in enumerate(examples):
            for backend in BACKENDS if i % 2 == 0 else reversed(BACKENDS):
                row = await run_turn(backend, example, judge=judge)
                asked.append(row)
                # Written at once: a run that breaks off keeps what it paid for.
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                seen = row.get("error") or f"gold={row['gold']} {row['kind']} first={row['first_word_s']}s"
                print(f"  [{i + 1}/{len(examples)}] {backend}: {seen}", flush=True)
        return asked

    rows_path.write_text("", encoding="utf-8")
    rows = await ask(load_local_jsonl(args.eval_set, n=args.n), judge)
    unanswerable = None
    if args.unanswerable:
        questions = json.loads(Path(args.unanswerable).read_text(encoding="utf-8"))
        asked = await ask([EvalExample(id=q["id"], question=q["question"], reference_answer="") for q in questions], None)
        unanswerable = {b: {} for b in BACKENDS}
        for row in asked:
            kind = "failed" if row["failed"] else row["kind"]
            unanswerable[row["backend"]][kind] = unanswerable[row["backend"]].get(kind, 0) + 1

    about = {
        "date": date.today().isoformat(),
        "question set": args.eval_set,
        "models per task": settings.LLM_TASK_MODEL_MAP if settings.LLM_ROUTING_ENABLED else settings.AGENT_MODEL,
        "reranker": settings.RETRIEVAL_RERANK_BACKEND if settings.RETRIEVAL_RERANK_ENABLED else "off",
        "temperature": settings.AGENT_TEMPERATURE,
    }
    report = render(summarise(rows), about, unanswerable)
    Path(args.out).write_text(report, encoding="utf-8")
    print(f"\n{report}\n[compare] wrote {args.out} and {rows_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-set", required=True, help="JSONL as build_prod_evalset.py writes it, plus optional `history`")
    p.add_argument("--n", type=int, default=None, help="ask only the first N questions")
    p.add_argument("--judge", action="store_true", help="also score both answers")
    p.add_argument("--unanswerable", nargs="?", const="data/eval/refusal_set.json", default=None,
                   help="also ask questions the documents do not answer (default: %(const)s)")
    p.add_argument("--out", default=f"docs/eval/compare_backends_{date.today().isoformat()}.md")
    p.add_argument("--allow-corpus-mismatch", action="store_true",
                   help="run even when the questions were made from another corpus (the numbers may be garbage)")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
