import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.eval import run_ablation
from scripts.eval.run_ablation import ABLATIONS, build_env, build_cmd
from src.agentrag.config import settings


def test_ablations_matrix_has_expected_configs():
    assert set(ABLATIONS) >= {"baseline", "cr", "cr_raptor", "full"}
    # baseline = no flags on
    assert ABLATIONS["baseline"] == {}
    # full turns on every workstream
    full = ABLATIONS["full"]
    for k in ("CONTEXTUAL_RETRIEVAL_ENABLED", "RAPTOR_ENABLED", "CRAG_ENABLED"):
        assert full.get(k) == "true"


def test_no_two_configurations_are_the_same():
    """Each is asked every question, and the judge is paid for every answer."""
    runs = [build_env({}, flags) for flags in ABLATIONS.values()]
    assert [name for name, run in zip(ABLATIONS, runs) if runs.count(run) > 1] == []


def test_build_env_merges_overrides_onto_base():
    base = {"PATH": "/usr/bin", "FOO": "bar"}
    env = build_env(base, {"CONTEXTUAL_RETRIEVAL_ENABLED": "true"})
    assert env["PATH"] == "/usr/bin"            # base preserved
    assert env["FOO"] == "bar"
    assert env["CONTEXTUAL_RETRIEVAL_ENABLED"] == "true"
    # ingest must be synchronous so the index is fully built before scoring
    assert env["STRUCTMEM_INGEST_MODE"] == "sync"
    # must not mutate the input base dict
    assert "CONTEXTUAL_RETRIEVAL_ENABLED" not in base


def test_build_cmd_targets_run_benchmark_with_args():
    cmd = build_cmd(suite="both", n=20, judge_provider="deepseek", out_path="data/eval/_abl_full.json")
    joined = " ".join(cmd)
    assert "run_benchmark.py" in joined
    assert "--suite" in cmd and "both" in cmd
    assert "--n" in cmd and "20" in cmd
    assert "--judge-provider" in cmd and "deepseek" in cmd
    assert "--out" in cmd and "data/eval/_abl_full.json" in cmd


INDEXES = ("ELASTICSEARCH_INDEX_NAME", "STRUCTMEM_INDEX", "ELASTICSEARCH_ENTITY_INDEX_NAME",
           "ELASTICSEARCH_RELATIONSHIP_INDEX_NAME")


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Starts the script on an installation of its own and returns what it did."""
    done: list[str] = []

    class _Search(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_DELETE(self):
            done.append(f"index {self.path[1:]}")
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Search)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(settings, "ELASTICSEARCH_URL", f"http://127.0.0.1:{server.server_port}")
    for name in INDEXES:
        monkeypatch.setattr(settings, name, f"mine_{name.lower()}")
    monkeypatch.setattr(run_ablation, "ROOT", tmp_path)
    monkeypatch.setattr(run_ablation, "wipe_corpus_db", lambda: done.append("database"))
    monkeypatch.setattr(run_ablation.subprocess, "run", lambda *_a, **_kw: done.append("benchmark"))

    def _start(*args: str) -> list[str]:
        monkeypatch.setattr(sys, "argv", ["run_ablation.py", "--only", "baseline", *args])
        run_ablation.main()
        return done

    _start.done = done
    yield _start
    server.shutdown()


def test_documents_are_not_deleted_without_being_told_to(start, tmp_path):
    """It emptied the installation on which somebody tried it."""
    with pytest.raises(SystemExit) as refused:
        start()
    assert (start.done, list(tmp_path.iterdir())) == ([], [])
    said = str(refused.value)
    assert "every document" in said and "--delete-all-documents" in said
    names = [settings.POSTGRES_DB, *(getattr(settings, name) for name in INDEXES)]
    assert [name for name in names if name not in said] == []


def test_it_deletes_the_indexes_that_the_benchmark_fills(start):
    """Names in .env were not seen: other indexes went, and these kept what was in them."""
    names = [getattr(settings, name) for name in INDEXES]
    assert start("--delete-all-documents") == [*(f"index {name}" for name in names), "database", "benchmark"]
