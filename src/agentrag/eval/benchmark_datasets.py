"""HF benchmark dataset loaders → normalized eval examples.

Two sources, one shape:
  - VN  : sailor2/Vietnamese_RAG   configs BKAI_RAG, LegalRAG  (question/answer/context)
  - EN  : galileo-ai/ragbench      configs covidqa, pubmedqa   (question/documents/response)

All normalize to `EvalExample`. `gold_contexts` are the dataset's reference
passages — ingested into our index so our retrieval has something to find, and
fed to DeepEval as the recall/precision reference.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterator

logger = logging.getLogger(__name__)


@dataclass
class EvalExample:
    id: str
    question: str
    reference_answer: str
    gold_contexts: list[str] = field(default_factory=list)
    lang: str = "en"
    source: str = ""
    #: Provenance for locally authored eval sets. Gold that must be matched on
    #: (document, page) rather than on chunk text — as in the table probe, where
    #: the two arms produce different chunk text for the same table — is
    #: unusable if the loader drops these on the way in. HF datasets leave them
    #: unset.
    source_doc: str = ""
    source_page: int | None = None
    #: Earlier messages ({"role", "content"}) when the question is a follow-up, and
    #: the same question with its subject, which a judge can read on its own.
    history: list[dict[str, Any]] = field(default_factory=list)
    original_question: str = ""


# Registry: name → (hf_path, config, lang, field-mapping kind)
DATASETS: dict[str, dict[str, Any]] = {
    "vn_bkai":    {"path": "sailor2/Vietnamese_RAG", "config": "BKAI_RAG",  "lang": "vi", "kind": "qac"},
    "vn_legal":   {"path": "sailor2/Vietnamese_RAG", "config": "LegalRAG",  "lang": "vi", "kind": "qac"},
    "en_covidqa": {"path": "galileo-ai/ragbench",    "config": "covidqa",   "lang": "en", "kind": "ragbench"},
    "en_pubmedqa":{"path": "galileo-ai/ragbench",    "config": "pubmedqa",  "lang": "en", "kind": "ragbench"},
}

# Default suites per the medical-focused, small-scale plan.
SUITES: dict[str, list[str]] = {
    "vn": ["vn_bkai", "vn_legal"],
    "en": ["en_covidqa", "en_pubmedqa"],
    "both": ["vn_bkai", "vn_legal", "en_covidqa", "en_pubmedqa"],
}


def _as_context_list(value: Any) -> list[str]:
    """Coerce a `context`/`documents` field into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for v in value:
            if isinstance(v, str) and v.strip():
                out.append(v)
            elif isinstance(v, dict):
                t = v.get("text") or v.get("content") or ""
                if t.strip():
                    out.append(t)
        return out
    return []


def normalize_row(row: dict[str, Any], *, kind: str, lang: str, source: str, idx: int) -> EvalExample:
    """Map one raw dataset row → EvalExample. Pure; unit-tested."""
    if kind == "qac":  # sailor2 BKAI_RAG / LegalRAG
        return EvalExample(
            id=f"{source}-{idx}",
            question=str(row.get("question", "")).strip(),
            reference_answer=str(row.get("answer", "")).strip(),
            gold_contexts=_as_context_list(row.get("context")),
            lang=lang,
            source=source,
        )
    if kind == "ragbench":  # galileo-ai/ragbench
        return EvalExample(
            id=str(row.get("id") or f"{source}-{idx}"),
            question=str(row.get("question", "")).strip(),
            reference_answer=str(row.get("response", "")).strip(),
            gold_contexts=_as_context_list(row.get("documents")),
            lang=lang,
            source=source,
        )
    raise ValueError(f"unknown dataset kind: {kind}")


def load_eval_examples(name: str, n: int = 30) -> list[EvalExample]:
    """Stream the first `n` valid rows of a registered dataset → EvalExamples.

    Streaming avoids downloading the (large) full dataset. Rows missing a
    question or all contexts are skipped (they can't be scored).
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choices: {sorted(DATASETS)}")
    spec = DATASETS[name]
    from datasets import load_dataset

    stream: Iterator[dict[str, Any]] = load_dataset(
        spec["path"], spec["config"], split="train", streaming=True
    )
    out: list[EvalExample] = []
    for idx, row in enumerate(stream):
        ex = normalize_row(row, kind=spec["kind"], lang=spec["lang"], source=name, idx=idx)
        if not ex.question or not ex.gold_contexts:
            continue
        out.append(ex)
        if len(out) >= n:
            break
    return out


def load_suite(suite: str, n: int = 30) -> list[EvalExample]:
    """Load `n` examples from each dataset in a named suite (vn|en|both)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choices: {sorted(SUITES)}")
    examples: list[EvalExample] = []
    for name in SUITES[suite]:
        examples.extend(load_eval_examples(name, n=n))
    return examples


def load_local_jsonl(path: str, n: int | None = None) -> list[EvalExample]:
    """Load EvalExamples from a local JSONL file (prod-corpus eval set).

    Each line is a JSON object with at least `question` and `gold_contexts`.
    Rows missing either are skipped (they can't be scored). `n` caps the count.

    `source_doc` / `source_page` are carried through when present so callers can
    match gold on provenance instead of chunk text.

    Skipped rows are logged with their line number. Silently shrinking an eval
    set is how a run reports a confident result over fewer questions than the
    author wrote, and n is usually the binding constraint on these sets.
    """
    import json as _json

    out: list[EvalExample] = []
    skipped: list[str] = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                row = _json.loads(line)
            except _json.JSONDecodeError:
                skipped.append(f"line {idx + 1}: invalid JSON")
                continue
            question = str(row.get("question", "")).strip()
            contexts = _as_context_list(row.get("gold_contexts"))
            if not question or not contexts:
                missing = "question" if not question else "gold_contexts"
                skipped.append(f"line {idx + 1}: empty {missing}")
                continue
            page = row.get("source_page")
            if page is not None and (isinstance(page, bool) or not isinstance(page, int)):
                # Silently coercing this to None loses provenance the caller may
                # be matching gold on, and the row still scores — so it fails as
                # a mismatch later rather than as a bad row here.
                skipped.append(
                    f"line {idx + 1}: source_page {page!r} is not an int — dropped"
                )
                page = None
            out.append(EvalExample(
                id=str(row.get("id") or f"local-{idx}"),
                question=question,
                reference_answer=str(row.get("reference_answer", "")).strip(),
                gold_contexts=contexts,
                lang=str(row.get("lang", "en")),
                source=str(row.get("source", "local")),
                source_doc=str(row.get("source_doc", "")),
                source_page=page if isinstance(page, int) and not isinstance(page, bool) else None,
                history=row.get("history") or [],
                original_question=str(row.get("original_question") or ""),
            ))
            if n is not None and len(out) >= n:
                break
    if skipped:
        logger.warning(
            "load_local_jsonl(%s): skipped %d unscoreable row(s): %s",
            path, len(skipped), "; ".join(skipped[:10]),
        )
    return out
