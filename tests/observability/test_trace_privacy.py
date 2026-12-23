"""With OBSERVABILITY_CAPTURE_CONTENT off, trace stores get no patient text.

The old switch cleared the outer trace only: every LLM call still sent the whole
prompt, passages included. A local server plays the LLM, Langfuse and Phoenix, so
these tests look at the bytes that would leave the machine. Each case runs in its
own process because Langfuse patches the openai package globally.
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("langfuse")

ROOT = Path(__file__).resolve().parents[2]
# case -> (which process it plays, OBSERVABILITY_CAPTURE_CONTENT)
CASES = {
    "api": ("api", False),
    "api, capture on": ("api", True),
    "worker": ("worker", False),
    "unmasked client exists": ("unmasked client exists", False),
}
TEXTS = ("QUESTION_TEXT", "PASSAGE_TEXT", "ANSWER_TEXT")

_APP = """
import asyncio, sys
from src.agentrag.common import langfuse_client as L
from src.agentrag.common.phoenix_client import init_phoenix
base, process = sys.argv[1:]

async def ask(question):
    client = L.make_async_openai(api_key="k", base_url=base + "/v1")
    reply = await client.chat.completions.create(model="m", messages=[
        {"role": "system", "content": "PASSAGE_TEXT"}, {"role": "user", "content": question}])
    return reply.choices[0].message.content

if process == "api":
    L.init_langfuse()
    init_phoenix()
    ask = L.observe_chat_turn(ask)
elif process == "unmasked client exists":
    from langfuse.utils.langfuse_singleton import LangfuseSingleton
    LangfuseSingleton().get(public_key="pk-lf-test", secret_key="sk-lf-test", host=base)
assert asyncio.run(ask("QUESTION_TEXT")) == "ANSWER_TEXT"
L.langfuse_flush()
"""


def _run(case: str) -> dict[str, str]:
    """Run one case and return what each trace store received, as text."""
    process, capture = CASES[case]
    received = {"langfuse": "", "phoenix": ""}

    class _Fake(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self._reply({})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            if self.path.endswith("/chat/completions"):
                return self._reply({
                    "id": "c", "object": "chat.completion", "created": 1, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "ANSWER_TEXT"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
            store = "langfuse" if "ingestion" in self.path else "phoenix"
            received[store] += body.decode("utf-8", "replace")
            self._reply({"successes": [], "errors": []}, 207 if store == "langfuse" else 200)

        def _reply(self, payload, status=200):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    env = {
        **os.environ, "PYTHONPATH": str(ROOT),
        "OBSERVABILITY_CAPTURE_CONTENT": str(capture),
        "LANGFUSE_ENABLED": "true", "LANGFUSE_HOST": base,
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test",
        "PHOENIX_ENABLED": "true", "PHOENIX_COLLECTOR_ENDPOINT": f"{base}/v1/traces",
    }
    try:
        done = subprocess.run([sys.executable, "-c", _APP, base, process], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=90)
    finally:
        server.shutdown()
    assert done.returncode == 0, done.stderr[-2000:]
    return received


@pytest.fixture(scope="module")
def sent():
    with ThreadPoolExecutor() as pool:
        return dict(zip(CASES, pool.map(_run, CASES)))


def _leaked(sent: str) -> list[str]:
    return [text for text in TEXTS if text in sent]


@pytest.mark.parametrize("case", ["api", "worker"])  # the worker never calls init_langfuse()
def test_langfuse_gets_the_trace_without_the_text(sent, case):
    assert "generation-create" in sent[case]["langfuse"]
    assert _leaked(sent[case]["langfuse"]) == []


def test_phoenix_gets_the_trace_without_the_text(sent):
    pytest.importorskip("phoenix")
    assert "ChatCompletion" in sent["api"]["phoenix"]
    assert _leaked(sent["api"]["phoenix"]) == []
    assert _leaked(sent["api, capture on"]["phoenix"]) == list(TEXTS)


def test_capture_on_sends_the_text(sent):
    """The control: these checks can see a leak."""
    assert _leaked(sent["api, capture on"]["langfuse"]) == list(TEXTS)


def test_llm_calls_are_not_traced_when_redaction_is_impossible(sent):
    assert _leaked(sent["unmasked client exists"]["langfuse"]) == []
