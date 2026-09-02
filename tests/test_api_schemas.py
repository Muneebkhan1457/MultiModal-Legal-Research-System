"""
test_api_schemas.py: Unit tests for API schemas and ID generation.
"""
from src.api.schemas import (
    ChatRequest,
    generate_conversation_id,
    generate_message_id,
)


def test_id_generation_format():
    """Verify generated conversation and message IDs follow standard prefix format."""
    conv_id = generate_conversation_id()
    msg_id = generate_message_id()

    assert conv_id.startswith("conv_")
    assert len(conv_id) > 5
    assert msg_id.startswith("msg_")
    assert len(msg_id) > 5


def test_chat_request_schema():
    """Verify ChatRequest schema validates message content properly."""
    req = ChatRequest(message="What is the statute of limitations?", conversation_id="conv_123456")
    assert req.message == "What is the statute of limitations?"
    assert req.conversation_id == "conv_123456"
