"""scaler.py starts and stops workers by the length of the job queue."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import scaler

ROOT = Path(__file__).resolve().parents[2]


class _Worker:
    pid, returncode = 1, None

    def __init__(self, *_args):
        self.stopped = False

    def poll(self):
        return None

    def send_signal(self, _signal):
        self.stopped = True


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(scaler.subprocess, "Popen", _Worker)
    for name, value in {"MIN_WORKERS": 1, "MAX_WORKERS": 4, "SCALE_UP_AT": 5, "COOLDOWN_SECONDS": 0}.items():
        monkeypatch.setattr(scaler, name, value)
    workers = scaler.WorkerPool()
    for _ in range(4):
        workers.adjust(15)
    assert workers.count == 4
    return workers


def test_no_worker_is_stopped_while_jobs_wait_or_run(pool):
    """The queue still counts a job that runs. A worker was stopped as soon as the queue got
    shorter, in the middle of a long document, and after two such stops it was given up."""
    for depth in (14, 6, 1):
        pool.adjust(depth)
        assert pool.count == 4


def test_the_extra_workers_go_when_nothing_is_left(pool):
    counts = []
    for _ in range(4):
        pool.adjust(0)
        counts.append(pool.count)
    assert counts == [3, 2, 1, 1]


async def test_a_queue_that_cannot_be_read_is_not_an_empty_one():
    assert await scaler.get_queue_depth("redis://127.0.0.1:1/0") is None


def _limits(folder: Path, **env) -> str:
    code = "import scaler; print(scaler.MIN_WORKERS, scaler.MAX_WORKERS, scaler.COOLDOWN_SECONDS)"
    given = {k: v for k, v in os.environ.items() if not k.startswith("SCALER_")}
    return subprocess.run([sys.executable, "-c", code], cwd=folder, env={**given, "PYTHONPATH": str(folder), **env},
                          capture_output=True, text=True, check=True).stdout.strip()


def test_its_settings_can_stand_in_env(tmp_path):
    """.env.example lists them, but only variables of the shell had an effect."""
    shutil.copy(ROOT / "scaler.py", tmp_path)
    assert _limits(tmp_path) == "1 4 30.0"
    (tmp_path / ".env").write_text("SCALER_MIN_WORKERS=2   # always there\nSCALER_MAX_WORKERS=9\n", encoding="utf-8")
    assert _limits(tmp_path) == "2 9 30.0"
    assert _limits(tmp_path, SCALER_MAX_WORKERS="3") == "2 3 30.0"
