#!/usr/bin/env python
"""Turn single questions into follow-ups that leave the subject out.

"Liều metformin cho người cao tuổi?" becomes "Metformin là thuốc gì?" and then
"Liều của nó cho người cao tuổi?", with the same gold passage. Whether a flow still
finds that passage shows if it understands follow-ups; compare_backends.py asks both.

    uv run python scripts/eval/make_followup_pairs.py \
        --in data/eval/prod_corpus_evalset.jsonl --out data/eval/followups.jsonl

READ THE OUTPUT BEFORE USING IT and delete bad lines: a model writes the pairs, and a
follow-up that asks for something else, or still names its subject, measures nothing.
`original_question` is there to compare with. The history holds only the earlier
question, so no invented reply can give the answer away.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SYSTEM = """You turn one question about medical documents into two questions, typed one after \
the other by the same person.
first: a natural opening question that names the subject (the drug, disease, procedure or document).
follow_up: the given question, asked next. Leave its subject out or replace it with a pronoun \
("nó", "thuốc này", "bệnh này", "it"). Keep everything else it asks for: same meaning, same answer.
Write both in the language of the given question. If it has no subject that can be left out, \
return two empty strings.
Return JSON: {"first": "...", "follow_up": "..."}"""


async def make_pair(row: dict[str, Any], gateway: Any) -> dict[str, Any] | None:
    """The row as a follow-up, or None when it cannot be one."""
    question = str(row.get("question") or "").strip()
    # The task name build_prod_evalset.py writes its questions with.
    reply, _ = await gateway.json_response(system_prompt=_SYSTEM, user_prompt=question, task="schema_discovery")
    first = str(reply.get("first") or "").strip()
    follow_up = str(reply.get("follow_up") or "").strip()
    if not first or not follow_up or follow_up.casefold() == question.casefold():
        return None
    return {
        **row,
        "id": f"{row.get('id', 'row')}-followup",
        "question": follow_up,
        "history": [{"role": "user", "content": first}],
        "original_question": question,
    }


async def main(args: argparse.Namespace) -> None:
    from src.agentrag.services.llm_gateway import LLMGateway

    rows = [json.loads(line) for line in Path(args.source).read_text(encoding="utf-8").splitlines() if line.strip()]
    gateway, at_once = LLMGateway(), asyncio.Semaphore(4)

    async def one(row: dict[str, Any]) -> dict[str, Any] | None:
        async with at_once:
            try:
                return await make_pair(row, gateway)
            except Exception as exc:
                print(f"  {row.get('id')}: {type(exc).__name__}: {exc}", flush=True)
                return None

    pairs = [p for p in await asyncio.gather(*map(one, rows[: args.n])) if p]
    Path(args.out).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    for pair in pairs:
        print(f"- {pair['original_question']}\n    {pair['history'][0]['content']}\n    {pair['question']}")
    print(f"\n{len(pairs)} of {len(rows[: args.n])} questions became a follow-up: {args.out}\nRead them before you use them.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="source", required=True, help="JSONL question set")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=None, help="use only the first N questions")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
