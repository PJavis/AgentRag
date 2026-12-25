"""The models in use, for the chat's model picker and the settings page.

They are chosen in `.env`; nothing here changes them.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from src.agentrag.agent.llm import AgentLLM, provider_of_model
from src.agentrag.config import settings

router = APIRouter()


def _model_row(
    *, model_id: str, name: str, provider: str, mtype: str, default: bool = False
) -> dict[str, Any]:
    return {
        "id": model_id,
        "name": name,
        "provider": provider,
        "type": mtype,
        "is_default": default,
    }


def _agent_model() -> dict[str, Any]:
    # "Default" must reflect the model that actually answers a no-override chat:
    # the LLM_TASK_MODEL_MAP 'answer' entry when routing is on, else AGENT_MODEL.
    # (AGENT_MODEL is only the fallback for unmapped internal tasks.)
    import json

    name = settings.AGENT_MODEL or settings.EXTRACTION_MODEL
    provider = settings.AGENT_PROVIDER or settings.EXTRACTION_PROVIDER
    if settings.LLM_ROUTING_ENABLED:
        try:
            answer = json.loads(settings.LLM_TASK_MODEL_MAP or "{}").get("answer")
            if answer:
                name = str(answer)
                provider = _provider_for_model(name)
        except (json.JSONDecodeError, TypeError):
            pass
    return _model_row(
        model_id=f"agent::{provider}::{name}",
        name=name,
        provider=provider,
        mtype="language",
        default=True,
    )


def _embedding_model() -> dict[str, Any]:
    return _model_row(
        model_id=f"embed::{settings.EMBEDDING_PROVIDER}::{settings.EMBEDDING_MODEL}",
        name=settings.EMBEDDING_MODEL,
        provider=settings.EMBEDDING_PROVIDER,
        mtype="embedding",
        default=True,
    )


def _vision_model() -> dict[str, Any] | None:
    if not settings.VISION_PROVIDER or not settings.VISION_MODEL:
        return None
    return _model_row(
        model_id=f"vision::{settings.VISION_PROVIDER}::{settings.VISION_MODEL}",
        name=settings.VISION_MODEL,
        provider=settings.VISION_PROVIDER,
        mtype="vision",
    )


def _provider_for_model(name: str) -> str:
    return provider_of_model(name) or settings.AGENT_PROVIDER or settings.EXTRACTION_PROVIDER or "ollama"


def _can_be_called(provider: str) -> bool:
    try:
        AgentLLM._resolve_backend_for(provider, None)
    except ValueError:  # there is no key for it
        return False
    return True


def _task_map_models() -> list[dict[str, Any]]:
    """Surface every distinct model in LLM_TASK_MODEL_MAP (e.g. deepseek-v4-pro)
    so the chat picker can select them — not just AGENT/EXTRACTION."""
    import json

    try:
        task_map = json.loads(settings.LLM_TASK_MODEL_MAP or "{}")
    except (json.JSONDecodeError, TypeError):
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for model in (str(v) for v in task_map.values() if v):
        if model in seen:
            continue
        seen.add(model)
        provider = _provider_for_model(model)
        rows.append(
            _model_row(
                model_id=f"task::{provider}::{model}",
                name=model,
                provider=provider,
                mtype="language",
            )
        )
    return rows


def _all_models() -> list[dict[str, Any]]:
    # End-user picker: Default (the real answer model) + cloud answer-grade chat
    # models from the task map (deepseek/openai/gemini) that have a key: the map
    # names some as shipped, and routing may be off. Internal routing models
    # (llama3.2:3b) and the extraction/coder model are hidden — they confuse users
    # and aren't meaningful chat choices.
    out = [_agent_model()]
    for m in _task_map_models():
        if m["provider"] in ("deepseek", "openai", "gemini") and _can_be_called(m["provider"]):
            out.append(m)
    out.append(_embedding_model())
    v = _vision_model()
    if v:
        out.append(v)
    # Dedupe by (type, name) so the same model from agent + task-map shows once.
    seen = set()
    deduped = []
    for m in out:
        key = (m["type"], m["name"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(m)
    return deduped


def offered_pick(model_id: str | None) -> str | None:
    """`model_id`, a pick of the chat (`prefix::provider::model`), or None when the picker
    does not offer that model (any more). Chats keep their pick."""
    names = {m["name"] for m in _all_models() if m["type"] == "language"}
    return model_id if model_id and model_id.split("::")[-1] in names else None


# ── Routes ────────────────────────────────────────────────────────────────────


@router.get("/models")
async def list_models(type: str | None = None):
    rows = _all_models()
    if type:
        rows = [r for r in rows if r["type"] == type]
    return rows


@router.get("/models/defaults")
async def get_default_models():
    agent = _agent_model()
    embed = _embedding_model()
    return {
        "default_language_model": agent["id"],
        "default_embedding_model": embed["id"],
        "default_chat_model": agent["id"],
    }
