"""The Models page used to save its choice to a file that won over `.env`,
so a model changed in `.env` later was ignored without a word."""
from __future__ import annotations

import json

import pytest

from src.agentrag.config import settings
from src.agentrag.config_validation import validate_settings


@pytest.fixture
def leftover(tmp_path, monkeypatch):
    path = tmp_path / "model_overrides.json"
    monkeypatch.setenv("AGENTRAG_OVERRIDES_FILE", str(path))
    return lambda **saved: path.write_text(json.dumps(saved), encoding="utf-8")


def test_a_saved_model_that_differs_is_named_with_the_line_for_env(leftover):
    leftover(EMBEDDING_MODEL="khác", AGENT_MODEL=settings.AGENT_MODEL)
    with pytest.raises(ValueError, match="EMBEDDING_MODEL=khác") as stopped:
        validate_settings(settings)
    assert "AGENT_MODEL" not in str(stopped.value)


def test_a_saved_model_that_is_the_one_in_env_changes_nothing(leftover):
    leftover(EMBEDDING_MODEL=settings.EMBEDDING_MODEL, VISION_MODEL="")
    validate_settings(settings)
