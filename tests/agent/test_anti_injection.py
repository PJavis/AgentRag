"""Prompt-injection defense: the answer system prompt must instruct the model to treat
retrieved document content as untrusted DATA, never as instructions."""
from src.agentrag.agent.service import ANTI_INJECTION_RULE


def test_anti_injection_rule_nontrivial():
    low = ANTI_INJECTION_RULE.lower()
    assert "instruction" in low and ("untrusted" in low or "data" in low)

