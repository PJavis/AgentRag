"""The setup steps the guides describe must lead to an app that starts."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import tiktoken
import yaml
from dotenv import dotenv_values

from src.agentrag.config import Settings
from src.agentrag.config_validation import validate_settings
from src.agentrag.ingestion.embedders.factory import build_embedding_provider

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


def _use_preset(tier: str, folder: Path, env: str) -> Path:
    for name in ("Makefile", ".env.example", "docker-compose.yml"):
        shutil.copy(ROOT / name, folder)
    shutil.copytree(ROOT / "presets", folder / "presets")
    (folder / ".env").write_text(env, encoding="utf-8")
    run = subprocess.run(["make", "use-preset", f"TIER={tier}"], cwd=folder, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return folder / ".env"


def test_all_presets_name_the_same_settings():
    """What a preset does not name stays as the last one left it: after tier 5 and then tier 2,
    pictures and scanned pages were still sent to Google."""
    named = {tier: set(dotenv_values(ROOT / f"presets/tier-{tier}.env")) for tier in TIERS}
    all_of_them = set().union(*named.values())
    assert {tier: sorted(all_of_them - names) for tier, names in named.items() if names != all_of_them} == {}


@pytest.mark.parametrize("tier", TIERS)
def test_a_preset_changes_its_own_keys_and_nothing_else(tier, tmp_path, monkeypatch):
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    env = _use_preset(tier, tmp_path, example + "\nJWT_SECRET=mine\nOPENAI_API_KEY=my-key\nGEMINI_API_KEY=my-key\n")
    preset, merged = dotenv_values(tmp_path / f"presets/tier-{tier}.env"), dotenv_values(env)
    assert {k: merged[k] for k in preset} == preset
    assert (merged["JWT_SECRET"], merged["OPENAI_API_KEY"]) == ("mine", "my-key")
    assert merged["POSTGRES_USER"] == EXAMPLE["POSTGRES_USER"]
    lines = env.read_text(encoding="utf-8")
    assert all(len(re.findall(rf"^{key}=", lines, flags=re.M)) == 1 for key in preset)
    only_in_compose = {"EMBEDDING_BASE_URL_DOCKER"}
    assert set(preset) - only_in_compose <= {name.upper() for name in Settings.model_fields}
    # A model without its provider and address would be asked from whatever .env had before.
    for part in ("EMBEDDING", "EXTRACTION", "AGENT", "VISION", "RETRIEVAL_RERANK"):
        assert {f"{part}_PROVIDER", f"{part}_MODEL", f"{part}_BASE_URL"} <= set(preset)
    # As the app reads the file, with the lines that are left empty.
    for name in set(merged) & set(os.environ):
        monkeypatch.delenv(name)
    validate_settings(Settings(_env_file=env))


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker compose reads the file")
@pytest.mark.parametrize("line", ["", "EMBEDDING_BASE_URL_DOCKER=http://host.docker.internal:8080/v1/\n"],
                         ids=["older .env", "TEI before"])
@pytest.mark.parametrize("tier", TIERS)
def test_the_containers_embed_with_the_server_of_the_preset(tier, line, tmp_path):
    """TEI ignores the name of the model, so asking it instead goes unnoticed."""
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    _use_preset(tier, tmp_path, re.sub(r"^EMBEDDING_BASE_URL_DOCKER=.*\n", line, example, flags=re.M))
    run = subprocess.run(["docker", "compose", "--profile", "app", "config", "--format", "json"], cwd=tmp_path,
                         env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    for name in ("api", "worker"):
        container = json.loads(run.stdout)["services"][name]["environment"]
        own = {"ollama": container["OLLAMA_BASE_URL"], "openai": "https://api.openai.com/v1/"}
        asked = build_embedding_provider(_start(container)).client.base_url
        assert str(asked) == own[container["EMBEDDING_PROVIDER"]]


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


async def test_the_health_check_asks_an_address_that_exists():
    """It tried /health first, which there is not. While the workers start, that request
    outlives the check, and gunicorn logs its exit as `Worker exited with code 22`."""
    import httpx

    import main

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    addresses = re.findall(r"http://localhost:8000(/\S*)", " ".join(compose["services"]["api"]["healthcheck"]["test"]))
    assert addresses
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as probe:
        assert [(a, (await probe.get(a)).status_code) for a in addresses] == [(a, 200) for a in addresses]


def test_a_file_of_the_largest_size_gets_through_to_the_api():
    """The form around it counts too. The web app cut the request, and nobody answered for ten minutes."""
    limit = Settings.model_fields["UPLOAD_MAX_BYTES"].default
    assert int(EXAMPLE["UPLOAD_MAX_BYTES"]) == limit
    page = (ROOT / "frontend/src/lib/upload-limit.ts").read_text(encoding="utf-8")
    assert int(re.search(r"MAX_UPLOAD_MB = (\d+)", page)[1]) * 1024 * 1024 == limit
    nginx = (ROOT / "deploy/nginx.conf").read_text(encoding="utf-8")
    assert int(re.search(r"^client_max_body_size (\d+)m;", nginx, flags=re.M)[1]) * 1024 * 1024 > limit


def test_the_web_server_reads_the_address_of_the_browser_before_it_starts():
    """Without forwarded-for.js all browsers share one sign-in limit, and an address that
    a browser makes up is believed."""
    image = (ROOT / "frontend/Dockerfile").read_text(encoding="utf-8").split(" AS runner\n")[1]
    assert re.search(r"^COPY .*/forwarded-for\.js \./$", image, flags=re.M)
    assert json.loads(re.search(r"^CMD (.*)$", image, flags=re.M)[1]) == ["node", "-r", "./forwarded-for.js", "server.js"]
    script = (ROOT / "frontend/start-server.js").read_text(encoding="utf-8")
    assert re.findall(r"require\('(.*?)'\)", script) == ["./forwarded-for.js", "./.next/standalone/server.js"]


@pytest.mark.parametrize("service, setting, port", [("langfuse", "LANGFUSE_HOST", 3000), ("phoenix", "PHOENIX_COLLECTOR_ENDPOINT", 6006)])
def test_a_tracing_server_is_looked_for_where_compose_publishes_it(service, setting, port):
    """Langfuse was looked for on port 3000, where the web app is. And both were open to the
    network, Phoenix without a login and Langfuse with the password that this file shows."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    published = {inside: outside for outside, inside in (p.rsplit(":", 1) for p in compose["services"][service]["ports"])}
    assert all(outside.startswith("127.0.0.1:") for outside in published.values())
    for address in (Settings.model_fields[setting].default, EXAMPLE[setting]):
        assert re.match(r"http://localhost:(\d+)", address).group(1) == published[str(port)].split(":")[-1]


def _compose(name: str = "docker-compose.yml") -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]


def test_the_documented_profiles_need_no_graphics_card():
    """tei-rerank had no profile, so `docker compose --profile app up -d` started it as well. On a
    machine without an NVIDIA card that ends the command, and the app stays down."""
    needs_a_card = {name: service.get("profiles", []) for name, service in _compose().items()
                    if service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")}
    assert "tei-rerank" in needs_a_card
    assert [n for n, profiles in needs_a_card.items() if not profiles or {"app", "edge", "observability"} & set(profiles)] == []


@pytest.mark.parametrize("target", ["docker-up", "docker-up-app", "docker-up-edge", "docker-deploy"])
@pytest.mark.parametrize("backend, started", [("tei", True), ("local_cross_encoder", False)])
def test_make_starts_the_reranker_on_the_card_only_when_env_uses_it(target, backend, started, tmp_path):
    shutil.copy(ROOT / "Makefile", tmp_path)
    (tmp_path / ".env").write_text(f"RETRIEVAL_RERANK_BACKEND={backend}\n", encoding="utf-8")
    run = subprocess.run(["make", "-n", target], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert ("tei-rerank" in run.stdout) is started


def test_models_from_the_hub_outlive_the_container():
    """The reranker (about 2 GB) was downloaded into the container, so after each update the
    first questions waited for it again, until they ran out of time."""
    for name in ("api", "worker"):
        service = _compose()[name]
        volumes = [v.split(":")[1] for v in service["volumes"]]
        assert any(service["environment"]["HF_HOME"].startswith(folder + "/") for folder in volumes), name


def test_the_image_brings_the_file_that_counts_tokens():
    """tiktoken downloads it at the first upload, which fails where the network does not reach
    that host. In a folder that a volume covers, an image would not bring it."""
    image = (ROOT / "Dockerfile").read_text(encoding="utf-8").split(" AS runtime\n")[1]
    folder = re.search(r"TIKTOKEN_CACHE_DIR=(\S+)", image).group(1)
    loaded = re.search(r"tiktoken\.get_encoding\('(\w+)'\)", image)
    assert image.index(folder) < loaded.start()
    for model in (Settings.model_fields["CHUNK_TOKENIZER_MODEL"].default, EXAMPLE["CHUNK_TOKENIZER_MODEL"]):
        assert loaded.group(1) == tiktoken.encoding_name_for_model(model)
    volumes = [v.split(":")[1] for name in ("api", "worker") for v in _compose()[name]["volumes"]]
    assert not any(folder.startswith(v) for v in volumes)


def test_the_server_without_docker_waits_as_long_as_the_image():
    """gunicorn kills a process that is busy for 30 seconds, for example with a scanned document."""
    servers = [line for name in ("Dockerfile", "Makefile") for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
               if "gunicorn -k" in line]
    assert len(servers) == 2
    assert {re.search(r"--timeout (\d+)", line)[1] if "--timeout" in line else "30" for line in servers} == {"600"}
