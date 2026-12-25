"""`make test` says the same on every machine, whatever its .env turns on or off."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_the_env_of_a_developer_names_the_database_and_nothing_else(tmp_path):
    """18 tests failed next to the settings of a running app. Most of them through the environment:
    a library that markitdown brings along copies .env into it, and so into what the tests start."""
    (tmp_path / ".env").write_text("POSTGRES_HOST=my-server\nPOSTGRES_USER=me\nPOSTGRES_PASSWORD=mine\nPOSTGRES_DB=rag\n"
                                   "UPLOAD_DEDUPE_BY_HASH=false\nOLLAMA_BASE_URL=http://my-server:11434/v1/\n", encoding="utf-8")
    code = ("import os, dotenv, tests.conftest; dotenv.load_dotenv('.env'); from src.agentrag.config import settings;"
            "print(settings.POSTGRES_HOST, settings.POSTGRES_USER, settings.POSTGRES_DB, settings.UPLOAD_DEDUPE_BY_HASH,"
            "os.environ.get('UPLOAD_DEDUPE_BY_HASH'), settings.OLLAMA_BASE_URL)")
    seen = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                          env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[2])})
    assert seen.stdout.split() == ["my-server", "me", "rag_test", "True", "None", "http://127.0.0.1:1/v1/"]
