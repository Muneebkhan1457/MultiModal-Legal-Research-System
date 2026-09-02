"""
Guardrails module for Legal RAG system.
Includes PII redaction, legal disclaimer injection, and prompt injection detection.
"""
from src.guardrails.checks import (
    redact_pii,
    add_disclaimer,
    check_prompt_injection,
)

__all__ = [
    "redact_pii",
    "add_disclaimer",
    "check_prompt_injection",
]
