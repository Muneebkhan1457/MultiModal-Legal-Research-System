"""
test_gateway.py: Unit tests for LiteLLM unified gateway configuration and models.
"""
from src.llm.gateway import PRIMARY_MODEL, FALLBACK_MODEL


def test_gateway_model_defaults():
    """Verify primary and fallback models match project specifications."""
    assert "mistral" in PRIMARY_MODEL.lower()
    assert "groq" in FALLBACK_MODEL.lower() or "llama" in FALLBACK_MODEL.lower()
