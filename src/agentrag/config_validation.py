from __future__ import annotations

import json
import os
from pathlib import Path

from src.agentrag.config import Settings


def validate_settings(settings: Settings) -> None:
    _validate_embedding_settings(settings)
    _validate_extraction_settings(settings)
    _validate_agent_settings(settings)
    _validate_retrieval_reranker_settings(settings)
    _validate_relevance_scale_settings(settings)
    _validate_vision_settings(settings)
    _validate_general_settings(settings)
    _validate_no_leftover_model_choice(settings)


def _validate_embedding_settings(settings: Settings) -> None:
    provider = settings.EMBEDDING_PROVIDER
    if not settings.EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL is required")

    if provider == "openai" and not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
    if (
        provider == "openai"
        and not settings.EMBEDDING_BASE_URL
        and not settings.EMBEDDING_MODEL.startswith("text-embedding-")
    ):
        # Every chunk of every document would be sent to api.openai.com, which does
        # not have the model.
        raise ValueError(
            f"EMBEDDING_MODEL={settings.EMBEDDING_MODEL!r} is not an OpenAI model and "
            "EMBEDDING_BASE_URL is empty. Set the address of your embedding server; for the "
            "containers of docker-compose.yml that is EMBEDDING_BASE_URL_DOCKER, for example "
            "http://host.docker.internal:8080/v1/."
        )
    if provider == "gemini" and not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
    if provider == "hf_inference" and not settings.HF_TOKEN:
        raise ValueError("HF_TOKEN is required when EMBEDDING_PROVIDER=hf_inference")
    if provider == "ollama" and not (settings.EMBEDDING_BASE_URL or settings.OLLAMA_BASE_URL):
        raise ValueError(
            "EMBEDDING_BASE_URL or OLLAMA_BASE_URL is required when EMBEDDING_PROVIDER=ollama"
        )


def _validate_extraction_settings(settings: Settings) -> None:
    provider = settings.EXTRACTION_PROVIDER
    if not settings.EXTRACTION_MODEL:
        raise ValueError("EXTRACTION_MODEL is required")

    if provider == "openai" and not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when EXTRACTION_PROVIDER=openai")
    if provider == "gemini" and not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when EXTRACTION_PROVIDER=gemini")
    if provider == "hf_inference":
        if not settings.HF_TOKEN:
            raise ValueError("HF_TOKEN is required when EXTRACTION_PROVIDER=hf_inference")
        if not (settings.EXTRACTION_BASE_URL or settings.HF_OPENAI_BASE_URL):
            raise ValueError(
                "EXTRACTION_BASE_URL or HF_OPENAI_BASE_URL is required when EXTRACTION_PROVIDER=hf_inference"
            )
    if provider == "ollama" and not (settings.EXTRACTION_BASE_URL or settings.OLLAMA_BASE_URL):
        raise ValueError(
            "EXTRACTION_BASE_URL or OLLAMA_BASE_URL is required when EXTRACTION_PROVIDER=ollama"
        )


def _validate_agent_settings(settings: Settings) -> None:
    if settings.AGENT_BACKEND not in ("graph", "pipeline"):
        raise ValueError(f"AGENT_BACKEND must be graph or pipeline, not {settings.AGENT_BACKEND!r}")

    provider = settings.AGENT_PROVIDER or settings.EXTRACTION_PROVIDER
    model = settings.AGENT_MODEL or settings.EXTRACTION_MODEL

    if settings.AGENT_PROVIDER and not settings.AGENT_MODEL:
        raise ValueError("AGENT_MODEL is required when AGENT_PROVIDER is set")
    if not model:
        raise ValueError("AGENT_MODEL or EXTRACTION_MODEL is required for agent runtime")

    if provider == "openai" and not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when AGENT provider resolves to openai")
    if provider == "gemini" and not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when AGENT provider resolves to gemini")
    if provider == "hf_inference":
        if not settings.HF_TOKEN:
            raise ValueError("HF_TOKEN is required when AGENT provider resolves to hf_inference")
        if not (settings.AGENT_BASE_URL or settings.EXTRACTION_BASE_URL or settings.HF_OPENAI_BASE_URL):
            raise ValueError(
                "AGENT_BASE_URL or EXTRACTION_BASE_URL or HF_OPENAI_BASE_URL is required "
                "when AGENT provider resolves to hf_inference"
            )
    if provider == "ollama" and not (
        settings.AGENT_BASE_URL or settings.EXTRACTION_BASE_URL or settings.OLLAMA_BASE_URL
    ):
        raise ValueError(
            "AGENT_BASE_URL or EXTRACTION_BASE_URL or OLLAMA_BASE_URL is required "
            "when AGENT provider resolves to ollama"
        )


_API_MODEL_MARKERS = (
    "gemini", "gpt-", "gpt4", "gpt-4", "claude", "deepseek", "o1-", "o3-", "o4-",
    "text-embedding", "flash", "turbo",
)


def _looks_like_api_model(model: str) -> bool:
    """True when the model name looks like a hosted API/chat model rather than a
    HuggingFace cross-encoder repo id (which is always 'org/name')."""
    m = (model or "").lower()
    return any(marker in m for marker in _API_MODEL_MARKERS)


def _logit(p: float) -> float:
    import math

    return math.log(p / (1.0 - p))


def _validate_relevance_scale_settings(settings: Settings) -> None:
    """rerank_score became a plain probability on 2026-10-04 (it was
    sigmoid(probability), range 0.5–0.731). The thresholds were renamed so an old
    .env value can't silently keep its number with a new meaning — fail with the
    exact converted value instead."""
    old_floor = settings.RETRIEVAL_RELEVANCE_FLOOR
    old_margin = settings.ANSWERABILITY_GRAY_MARGIN
    problems = []
    if old_floor is not None:
        problems.append(
            f"RETRIEVAL_RELEVANCE_FLOOR={old_floor} → RETRIEVAL_RELEVANCE_MIN_PROB="
            f"{_logit(old_floor):.4f}" if 0.5 < old_floor < 1.0 else
            f"RETRIEVAL_RELEVANCE_FLOOR={old_floor} (old scale only spanned 0.5–0.731; "
            "choose RETRIEVAL_RELEVANCE_MIN_PROB as a probability)"
        )
    if old_margin is not None:
        base = old_floor if old_floor is not None else 0.55
        if 0.5 < base + old_margin < 1.0 and 0.5 < base < 1.0:
            problems.append(
                f"ANSWERABILITY_GRAY_MARGIN={old_margin} → ANSWERABILITY_GRAY_MARGIN_PROB="
                f"{_logit(base + old_margin) - _logit(base):.4f}"
            )
        else:
            problems.append(f"ANSWERABILITY_GRAY_MARGIN={old_margin} → set ANSWERABILITY_GRAY_MARGIN_PROB")
    if problems:
        raise ValueError(
            "Relevance thresholds moved to a probability scale (2026-10-04). Replace: "
            + "; ".join(problems)
        )


def _validate_retrieval_reranker_settings(settings: Settings) -> None:
    if not settings.RETRIEVAL_RERANK_ENABLED:
        return

    if settings.RETRIEVAL_RERANK_BACKEND == "local_cross_encoder":
        # Model optional — LLMReranker defaults to dengcao/bge-reranker-v2-m3.
        # Guard the silent trap: an API/chat model name here makes CrossEncoder
        # try to load it from HuggingFace → OSError → swallowed → rerank inert.
        model = settings.RETRIEVAL_RERANK_MODEL
        if model and _looks_like_api_model(model):
            raise ValueError(
                f"RETRIEVAL_RERANK_MODEL={model!r} looks like an API/chat model, but "
                "RETRIEVAL_RERANK_BACKEND=local_cross_encoder loads a HuggingFace "
                "cross-encoder (e.g. dengcao/bge-reranker-v2-m3). Set a cross-encoder "
                "repo id, or leave RETRIEVAL_RERANK_MODEL empty for the default."
            )
        return

    if settings.RETRIEVAL_RERANK_BACKEND == "tei":
        if not settings.RETRIEVAL_RERANK_TEI_URL:
            raise ValueError(
                "RETRIEVAL_RERANK_BACKEND=tei needs RETRIEVAL_RERANK_TEI_URL pointing at the "
                "TEI reranker (e.g. http://tei-rerank:80 in compose, http://127.0.0.1:8081 on the host)."
            )
        return

    provider = (
        settings.RETRIEVAL_RERANK_PROVIDER
        or settings.AGENT_PROVIDER
        or settings.EXTRACTION_PROVIDER
    )
    model = (
        settings.RETRIEVAL_RERANK_MODEL
        or settings.AGENT_MODEL
        or settings.EXTRACTION_MODEL
    )
    if not model:
        raise ValueError(
            "RETRIEVAL_RERANK_MODEL or AGENT_MODEL or EXTRACTION_MODEL is required when RETRIEVAL_RERANK_ENABLED=true"
        )

    if provider == "openai" and not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when reranker provider resolves to openai")
    if provider == "gemini" and not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when reranker provider resolves to gemini")
    if provider == "hf_inference" and not settings.HF_TOKEN:
        raise ValueError("HF_TOKEN is required when reranker provider resolves to hf_inference")
    if provider == "ollama" and not (
        settings.RETRIEVAL_RERANK_BASE_URL
        or settings.AGENT_BASE_URL
        or settings.EXTRACTION_BASE_URL
        or settings.OLLAMA_BASE_URL
    ):
        raise ValueError(
            "RETRIEVAL_RERANK_BASE_URL or AGENT_BASE_URL or EXTRACTION_BASE_URL or OLLAMA_BASE_URL "
            "is required when reranker provider resolves to ollama"
        )


def _same_server(a: str, b: str) -> bool:
    from urllib.parse import urlparse

    pa, pb = urlparse(a), urlparse(b)
    return (pa.hostname or "").lower() == (pb.hostname or "").lower() and pa.port == pb.port


def _looks_like_ollama_url(url: str, ollama_base_url: str | None = None) -> bool:
    """True for the configured OLLAMA_BASE_URL server (exact host+port — catches a
    remapped port or proxy), else the default port / an 'ollama' hostname."""
    from urllib.parse import urlparse

    if ollama_base_url and _same_server(url, ollama_base_url):
        return True
    parsed = urlparse(url)
    return parsed.port == 11434 or "ollama" in (parsed.hostname or "").lower()


def _validate_vision_settings(settings: Settings) -> None:
    """Vision failures are silent: ingest reports success while scanned pages are
    "described" by the wrong model, come out as ~40 chars and get filtered away
    (seen 2026-09-07). Fail at startup instead."""
    provider = settings.VISION_PROVIDER
    if not provider:
        return

    if not settings.VISION_MODEL:
        # llm_gateway._get_vision_client falls back to EXTRACTION_MODEL — a text model.
        raise ValueError(
            f"VISION_PROVIDER={provider} needs VISION_MODEL; without it vision calls fall "
            f"back to EXTRACTION_MODEL={settings.EXTRACTION_MODEL!r}, which is a text model."
        )

    base_url = settings.VISION_BASE_URL
    # "openai" here means any OpenAI-compatible server, so openai + Ollama + llava is
    # legitimate; it is only wrong when the model is a hosted-API name Ollama lacks.
    wrong_server = provider == "gemini" or (
        provider == "openai" and _looks_like_api_model(settings.VISION_MODEL)
    )
    on_ollama = bool(base_url) and _looks_like_ollama_url(base_url, settings.OLLAMA_BASE_URL)
    if wrong_server and on_ollama:
        raise ValueError(
            f"VISION_PROVIDER={provider} but VISION_BASE_URL={base_url!r} points at Ollama, "
            f"which serves its own models instead of {settings.VISION_MODEL!r}. Use the "
            f"{provider} endpoint (or unset VISION_BASE_URL), or set VISION_PROVIDER=ollama "
            "with an Ollama vision model."
        )

    if provider == "ollama":
        # The mirror image: Ollama provider left pointing at a hosted endpoint, or
        # asked for a hosted model name it does not serve — both 404 per page and
        # the vision fallback returns "" (pages vanish).
        if base_url and not on_ollama:
            raise ValueError(
                f"VISION_PROVIDER=ollama but VISION_BASE_URL={base_url!r} is not an Ollama "
                "server. Point it at Ollama (or unset it to use OLLAMA_BASE_URL)."
            )
        if _looks_like_api_model(settings.VISION_MODEL):
            raise ValueError(
                f"VISION_PROVIDER=ollama but VISION_MODEL={settings.VISION_MODEL!r} is a "
                "hosted-API model name; use an Ollama vision model (e.g. llava, qwen2.5vl)."
            )

    if provider == "gemini" and not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when VISION_PROVIDER=gemini")
    if provider == "openai" and not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when VISION_PROVIDER=openai")


def _validate_general_settings(settings: Settings) -> None:
    if settings.EMBEDDING_BATCH_SIZE <= 0:
        raise ValueError("EMBEDDING_BATCH_SIZE must be > 0")
    if settings.SEARCH_CHUNK_MAX_TOKENS <= 0:
        raise ValueError("SEARCH_CHUNK_MAX_TOKENS must be > 0")
    if settings.STRUCTMEM_CHUNK_MAX_TOKENS <= 0:
        raise ValueError("STRUCTMEM_CHUNK_MAX_TOKENS must be > 0")
    if settings.STRUCTMEM_MAX_CONCURRENCY <= 0:
        raise ValueError("STRUCTMEM_MAX_CONCURRENCY must be > 0")
    if settings.STRUCTMEM_CHUNK_TIMEOUT_SECONDS <= 0:
        raise ValueError("STRUCTMEM_CHUNK_TIMEOUT_SECONDS must be > 0")
    if settings.STRUCTMEM_CHUNK_RETRIES < 0:
        raise ValueError("STRUCTMEM_CHUNK_RETRIES must be >= 0")
    if settings.RETRIEVAL_TOP_K <= 0:
        raise ValueError("RETRIEVAL_TOP_K must be > 0")
    if settings.RETRIEVAL_NUM_CANDIDATES <= 0:
        raise ValueError("RETRIEVAL_NUM_CANDIDATES must be > 0")
    if settings.RETRIEVAL_RRF_K <= 0:
        raise ValueError("RETRIEVAL_RRF_K must be > 0")
    if settings.RETRIEVAL_RERANK_TOP_N <= 0:
        raise ValueError("RETRIEVAL_RERANK_TOP_N must be > 0")
    if settings.AGENT_MAX_STEPS <= 0:
        raise ValueError("AGENT_MAX_STEPS must be > 0")
    if settings.AGENT_TOOL_TOP_K <= 0:
        raise ValueError("AGENT_TOOL_TOP_K must be > 0")
    if settings.AGENT_MAX_CONTEXT_CHUNKS <= 0:
        raise ValueError("AGENT_MAX_CONTEXT_CHUNKS must be > 0")
    if settings.CHAT_HISTORY_WINDOW <= 0:
        raise ValueError("CHAT_HISTORY_WINDOW must be > 0")
    if settings.CHAT_REDIS_TTL_SECONDS <= 0:
        raise ValueError("CHAT_REDIS_TTL_SECONDS must be > 0")


def _validate_no_leftover_model_choice(settings: Settings) -> None:
    """The Models page saved its choice in a file that won over `.env`. Nothing
    reads it any more, and dropping it silently could switch the embedding model
    under an existing index."""
    path = Path(os.environ.get("AGENTRAG_OVERRIDES_FILE", "data/model_overrides.json"))
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # no file, or one that was ignored before as well
        return
    differs = [f"{k}={v}" for k, v in saved.items() if v and getattr(settings, k, v) != v]
    if differs:
        raise ValueError(
            f"{path} is no longer read, and it differs from .env. Put what should run "
            f"into .env, then delete the file. It says: {', '.join(differs)}"
        )
