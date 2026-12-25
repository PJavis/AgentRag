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
import struct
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
    "streamed turns": ("streamed turns", False),
}
TEXTS = ("QUESTION_TEXT", "PASSAGE_TEXT", "ANSWER_TEXT")
# What an embedding call carries: the text, and a number whose eight bytes can be read.
EMBEDDED = ("EMBEDDED_TEXT", "A_VECTOR")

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
    from src.agentrag.config import settings
    from src.agentrag.ingestion.embedders.factory import build_embedding_provider
    L.init_langfuse()
    init_phoenix()
    ask = L.observe_chat_turn(ask)
    asyncio.run(build_embedding_provider(settings).embed(["EMBEDDED_TEXT"]))
elif process == "unmasked client exists":
    from langfuse.utils.langfuse_singleton import LangfuseSingleton
    LangfuseSingleton().get(public_key="pk-lf-test", secret_key="sk-lf-test", host=base)
elif process == "streamed turns":
    import json
    from src.agentrag.agent import graph_service, pipeline
    L.init_langfuse()

    class Graph:
        async def ainvoke(self, initial):
            return {"answer": await ask(initial["question"])}

    class Pipeline(pipeline.PipelineAgentService):
        async def _find(self, *_a):
            return pipeline.SearchPlan("q"), [{"tool_name": "t", "tool_input": {}, "tool_output": {}}], []
        async def _write(self, *_a):
            return await ask("QUESTION_TEXT")

    async def one(*_a):
        return [{"content_hash": "h", "excerpt": "PASSAGE_TEXT"}]

    async def no_database(_citations):
        pass

    async def last_frame(service):
        return [f async for f in service.chat_stream(question="QUESTION_TEXT")][-1]

    graph_service._GRAPH = Graph()
    straight = Pipeline()
    straight._assembler.select = one
    pipeline._attach_source_ids = no_database
    for service in (graph_service.GraphAgentService(), straight):
        done = json.loads(asyncio.run(last_frame(service)).split("data: ", 1)[1])
        print("TRACE", done["langfuse_trace_id"])
assert asyncio.run(ask("QUESTION_TEXT")) == "ANSWER_TEXT"
L.langfuse_flush()
"""


def _run(case: str) -> dict[str, str]:
    """Run one case and return what each trace store received, as text."""
    process, capture = CASES[case]
    received = {"langfuse": "", "phoenix": "", "printed": ""}

    class _Fake(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self._reply({})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            if self.path.endswith("/embeddings"):
                return self._reply({
                    "object": "list", "model": "m", "usage": {"prompt_tokens": 5, "total_tokens": 5},
                    "data": [{"object": "embedding", "index": 0,
                              "embedding": list(struct.unpack("<d", b"A_VECTOR"))}]})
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
        "EMBEDDING_PROVIDER": "openai", "EMBEDDING_BASE_URL": f"{base}/v1", "OPENAI_API_KEY": "k",
    }
    try:
        done = subprocess.run([sys.executable, "-c", _APP, base, process], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=90)
    finally:
        server.shutdown()
    assert done.returncode == 0, done.stderr[-2000:]
    received["printed"] = done.stdout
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


def test_phoenix_gets_neither_the_embedded_text_nor_its_vector(sent):
    """The question, and every passage that is indexed in the API process."""
    pytest.importorskip("phoenix")
    hidden, shown = sent["api"]["phoenix"], sent["api, capture on"]["phoenix"]
    assert "CreateEmbeddings" in hidden
    assert [part for part in EMBEDDED if part in hidden] == []
    assert [part for part in EMBEDDED if part in shown] == list(EMBEDDED)


def test_capture_on_sends_the_text(sent):
    """The control: these checks can see a leak."""
    assert _leaked(sent["api, capture on"]["langfuse"]) == list(TEXTS)


def test_llm_calls_are_not_traced_when_redaction_is_impossible(sent):
    assert _leaked(sent["unmasked client exists"]["langfuse"]) == []


def test_a_streamed_turn_has_a_trace_that_a_rating_can_find(sent):
    """The web chat streams every turn; without this no thumbs rating has a target."""
    ids = [line.split()[1] for line in sent["streamed turns"]["printed"].splitlines() if line.startswith("TRACE")]
    assert len(ids) == len(set(ids)) == 2  # the graph and the pipeline
    wire = sent["streamed turns"]["langfuse"]
    for trace_id in ids:
        # The trace itself, and the model call inside it.
        assert wire.count(trace_id) >= 2, trace_id
    assert _leaked(wire) == []
