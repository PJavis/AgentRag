"""run_ragas.py needs a golden set that nothing in this repository writes for you."""
from __future__ import annotations

import re
import sys

import pytest

from scripts.eval import run_ragas
from src.agentrag.eval.dataset import GoldenDataset


async def test_without_a_golden_set_it_says_what_to_write_and_where(tmp_path, monkeypatch, capsys):
    path = tmp_path / "golden.json"
    monkeypatch.setattr(sys, "argv", ["run_ragas.py", "Metformin", "--dataset", str(path)])
    monkeypatch.setattr(run_ragas, "validate_settings", lambda _settings: None)
    with pytest.raises(SystemExit):
        await run_ragas.main()
    said = capsys.readouterr().out
    assert str(path) in said
    assert [name for name in re.findall(r"\S+\.py", said) if not (run_ragas.ROOT / name).exists()] == []
    path.write_text(next(line for line in said.splitlines() if line.lstrip().startswith("{")), encoding="utf-8")
    golden = GoldenDataset.load(path)
    assert golden.document_title == "Metformin" and golden.questions[0].expected_answer
