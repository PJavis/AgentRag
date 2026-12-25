"""A tracing server that is slow or gone must not hold up the answers.

Every span was sent by itself, in the event loop. With Phoenix stopped a chat turn
took 16 seconds instead of 2, and nobody else was served meanwhile. That traces
arrive at all is checked in test_trace_privacy.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("phoenix")

_APP = """
import asyncio, os, sys, time
from src.agentrag.common.langfuse_client import make_async_openai
from src.agentrag.common.phoenix_client import init_phoenix

async def ask():
    client = make_async_openai(api_key="k", base_url=sys.argv[1] + "/v1")
    for _ in range(2):
        await client.chat.completions.create(model="m", messages=[{"role": "user", "content": "q"}])

init_phoenix()
start = time.monotonic()
asyncio.run(ask())
print("SECONDS", time.monotonic() - start, flush=True)
os._exit(0)  # without the last attempt to send, which waits for the server
"""


def test_a_model_call_does_not_wait_for_the_collector():
    released = threading.Event()

    class _Server(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.endswith("/traces"):
                released.wait(30)  # the collector never answers
                return
            body = json.dumps({"id": "c", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "a"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    env = {**os.environ, "PYTHONPATH": ".", "LANGFUSE_ENABLED": "false", "PHOENIX_ENABLED": "true",
           "PHOENIX_COLLECTOR_ENDPOINT": f"{base}/v1/traces"}
    try:
        done = subprocess.run([sys.executable, "-c", _APP, base], cwd=Path(__file__).resolve().parents[2],
                              env=env, capture_output=True, text=True, timeout=90)
    finally:
        released.set()
        server.shutdown()
    assert done.returncode == 0, done.stderr[-2000:]
    # It takes about a second, up to four on a busy machine, and twenty when the app waits for Phoenix.
    assert float(done.stdout.split("SECONDS ")[1].split()[0]) < 10
