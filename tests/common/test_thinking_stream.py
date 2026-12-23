"""Reasoning text must not reach the screen when an answer is streamed."""
from __future__ import annotations

import pytest

from src.agentrag.common.thinking import drop_thinking


async def _stream(*deltas: str):
    for delta in deltas:
        yield delta


async def _shown(*deltas: str) -> list[str]:
    return [d async for d in drop_thinking(_stream(*deltas))]


@pytest.mark.parametrize(
    "deltas, shown",
    [
        (["Liều ", "10 mg"], "Liều 10 mg"),
        (["<think>so a < b</think>\n\nLiều ", "10 mg"], "Liều 10 mg"),
        (["<th", "ink>", "xem lại", "</thi", "nk>", "\n", "\n", "Liều"], "Liều"),
        (["<thought>", "x", "</thought>", "Liều"], "Liều"),
        (["\n<think>x</think>Liều"], "Liều"),
        (["<table>", "…"], "<table>…"),
        (["<"], "<"),
        (["<think>never closed"], ""),
        ([], ""),
    ],
)
async def test_only_the_answer_is_shown(deltas, shown):
    assert "".join(await _shown(*deltas)) == shown


async def test_a_plain_answer_is_passed_on_piece_by_piece():
    assert await _shown("Liều ", "10 ", "mg") == ["Liều ", "10 ", "mg"]
