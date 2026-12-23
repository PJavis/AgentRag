"""The setup steps the guides describe must lead to an app that starts."""
from __future__ import annotations

import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from dotenv import dotenv_values

from src.agentrag.config import Settings
from src.agentrag.config_validation import validate_settings

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = dotenv_values(ROOT / ".env.example")
TIERS = sorted(p.stem.removeprefix("tier-") for p in (ROOT / "presets").glob("tier-*.env"))


def _start(values: dict[str, str | None]) -> Settings:
    # Keys a person has to fill in: the guides say so next to each block.
    keys = {"OPENAI_API_KEY": "k", "GEMINI_API_KEY": "k", "DEEPSEEK_API_KEY": "k", "HF_TOKEN": "k"}
    given = {k: v for k, v in values.items() if v}  # an empty value means "use the default"
    settings = Settings(_env_file=None, **{**keys, **given})
    validate_settings(settings)
    return settings


@pytest.mark.parametrize("tier", TIERS)
def test_a_preset_changes_its_own_keys_and_nothing_else(tier, tmp_path):
    for name in ("Makefile", ".env.example"):
        shutil.copy(ROOT / name, tmp_path)
    shutil.copytree(ROOT / "presets", tmp_path / "presets")
    env = tmp_path / ".env"
    env.write_text((ROOT / ".env.example").read_text(encoding="utf-8") + "\nJWT_SECRET=mine\nOPENAI_API_KEY=my-key\n",
                   encoding="utf-8")
    run = subprocess.run(["make", "use-preset", f"TIER={tier}"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    preset, merged = dotenv_values(tmp_path / f"presets/tier-{tier}.env"), dotenv_values(env)
    assert {k: merged[k] for k in preset} == preset
    assert (merged["JWT_SECRET"], merged["OPENAI_API_KEY"]) == ("mine", "my-key")
    assert merged["POSTGRES_USER"] == EXAMPLE["POSTGRES_USER"]
    lines = env.read_text(encoding="utf-8")
    assert all(len(re.findall(rf"^{key}=", lines, flags=re.M)) == 1 for key in preset)
    assert set(preset) <= {name.upper() for name in Settings.model_fields}
    # A model without its provider and address would be asked from whatever .env had before.
    for part in ("EMBEDDING", "EXTRACTION", "AGENT"):
        assert {f"{part}_PROVIDER", f"{part}_MODEL", f"{part}_BASE_URL"} <= set(preset)
    if preset["RETRIEVAL_RERANK_ENABLED"] == "true":
        assert {"RETRIEVAL_RERANK_BACKEND", "RETRIEVAL_RERANK_MODEL"} <= set(preset)
    _start(merged)


def test_documents_are_not_sent_to_openai_by_mistake():
    local = {**EXAMPLE, "EMBEDDING_PROVIDER": "openai", "EMBEDDING_MODEL": "agentrag-embed-v1"}
    with pytest.raises(ValueError, match="EMBEDDING_BASE_URL_DOCKER"):
        _start(local)
    _start({**local, "EMBEDDING_BASE_URL": "http://127.0.0.1:8080/v1/"})
    _start({**local, "EMBEDDING_MODEL": "text-embedding-3-small"})


def _blocks() -> list[tuple[int, dict[str, str | None]]]:
    text = (ROOT / "docs/README-full.md").read_text(encoding="utf-8")
    return [(text.count("\n", 0, m.start()) + 1, dotenv_values(stream=io.StringIO(m.group(1))))
            for m in re.finditer(r"^```env\n(.*?)^```", text, flags=re.S | re.M)]


@pytest.mark.parametrize("line, block", _blocks(), ids=lambda v: str(v) if isinstance(v, int) else "")
def test_settings_shown_in_the_manual_start_the_app(line, block):
    _start({**EXAMPLE, **block})


def test_nginx_leaves_the_pages_to_the_web_app():
    conf = (ROOT / "deploy/nginx.conf").read_text(encoding="utf-8")
    to_api = []
    for match in re.finditer(r"location (=|~|) ?(\S+) \{\s*proxy_pass http://agentrag_api", conf):
        kind, rule = match.groups()
        to_api.append(re.compile(rule if kind == "~" else f"^{re.escape(rule)}{'$' if kind == '=' else ''}"))
    assert to_api
    app = ROOT / "frontend/src/app"
    pages = ["/" + "/".join(part for part in f.parent.relative_to(app).parts if not part.startswith("("))
             for pattern in ("page.tsx", "route.ts") for f in app.rglob(pattern)]
    assert "/search" in pages and "/config" in pages
    assert [p for p in pages if any(rule.search(p) for rule in to_api)] == []
