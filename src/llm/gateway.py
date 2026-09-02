"""
gateway.py - Unified LLM Gateway using LiteLLM.

Provides a standardized interface for all text generation calls across
the Multimodal Legal RAG system with automatic retry, Groq fallback,
and token/cost tracking.
"""

import os
import time
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

try:
    import litellm
    # Suppress verbose litellm debug logs by default
    litellm.suppress_debug_info = True
    litellm.drop_params = True

    # Enable Langfuse tracing callback if credentials exist
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        if "LANGFUSE_HOST" not in os.environ and "LANGFUSE_BASE_URL" in os.environ:
            os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]
        if "langfuse" not in litellm.success_callback:
            litellm.success_callback.append("langfuse")
        if "langfuse" not in litellm.failure_callback:
            litellm.failure_callback.append("langfuse")
except ImportError:
    litellm = None

PRIMARY_MODEL = os.getenv("LITELLM_PRIMARY_MODEL", "mistral/mistral-small-latest")
FALLBACK_MODEL = os.getenv("LITELLM_FALLBACK_MODEL", "groq/llama-3.3-70b-versatile")


def chat_completion(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    num_retries: int = 2,
    **kwargs: Any
) -> Any:
    """
    Execute a chat completion through LiteLLM with automatic retry,
    fallback to Groq, and token/cost tracking.

    Args:
        messages: List of message dicts with 'role' and 'content'.
        model: Optional model override. Defaults to PRIMARY_MODEL.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in response.
        num_retries: Number of retries on transient errors.
        **kwargs: Additional parameters forwarded to litellm.completion.

    Returns:
        LiteLLM completion response object with standard OpenAI-compatible shape.
    """
    if litellm is None:
        raise ImportError("litellm is not installed. Please run: pip install litellm")

    target_model = model or PRIMARY_MODEL
    mistral_key = os.getenv("MISTRAL_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    # Set up fallbacks if alternative provider key is configured
    fallbacks = []
    if groq_key and target_model != FALLBACK_MODEL:
        fallbacks.append({
            "model": FALLBACK_MODEL,
            "api_key": groq_key
        })

    # Determine api_key for the primary target model
    api_key = kwargs.pop("api_key", None)
    if not api_key:
        if target_model.startswith("mistral/"):
            api_key = mistral_key
        elif target_model.startswith("groq/"):
            api_key = groq_key

    last_error = None
    response = None

    try:
        call_params = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "num_retries": num_retries,
            **kwargs
        }
        if api_key:
            call_params["api_key"] = api_key
        if fallbacks:
            call_params["fallbacks"] = fallbacks

        response = litellm.completion(**call_params)

    except Exception as primary_err:
        last_error = primary_err
        # If litellm fallbacks parameter did not automatically catch it,
        # execute an explicit manual fallback to Groq if key is available
        if groq_key and target_model != FALLBACK_MODEL:
            print(f"[LLM Gateway] Primary ({target_model}) failed: {primary_err}. Falling back to {FALLBACK_MODEL}...")
            try:
                response = litellm.completion(
                    model=FALLBACK_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    api_key=groq_key,
                    num_retries=num_retries,
                    **kwargs
                )
            except Exception as fallback_err:
                print(f"[LLM Gateway] Fallback ({FALLBACK_MODEL}) also failed: {fallback_err}")
                raise fallback_err from primary_err
        else:
            raise primary_err

    # Log usage and cost metrics
    if response:
        _log_metrics(response)

    return response


def _log_metrics(response: Any) -> None:
    """Log token usage and estimated cost to stdout."""
    try:
        model_used = getattr(response, "model", "unknown")
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        total_tokens = getattr(usage, "total_tokens", 0) if usage else 0

        cost = 0.0
        try:
            cost = litellm.completion_cost(completion_response=response) or 0.0
        except Exception:
            pass

        print(
            f"[LLM Gateway] Model: {model_used} | "
            f"Tokens: {total_tokens} (in: {prompt_tokens}, out: {completion_tokens}) | "
            f"Cost: ${cost:.6f}"
        )
    except Exception as e:
        # Metrics logging should never break the request flow
        pass
