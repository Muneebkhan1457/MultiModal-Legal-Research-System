"""
Real embed.py — Mistral Embed API integration for multilingual semantic vectors.

Uses Mistral's `mistral-embed` model (1024-dim) for Urdu + English legal text.
Requires MISTRAL_API_KEY in .env.
"""

import os
from typing import List, Dict, Any
from mistralai.client import Mistral
from dotenv import load_dotenv
load_dotenv()


class EmbedException(Exception):
    """Custom exception for embedding-related errors."""
    pass


_mistral_client = None

def _get_mistral_client() -> Mistral:
    """Initialize and return Mistral client with API key from environment."""
    global _mistral_client
    if _mistral_client is None:
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise EmbedException("MISTRAL_API_KEY not found in environment. Add it to .env file.")
        _mistral_client = Mistral(api_key=api_key)
    return _mistral_client


def embed_text(text: str, retry_count: int = 3) -> List[float]:
    """Generate embedding for a single text chunk using Mistral Embed API.

    Args:
        text: The text to embed (supports Urdu and English).
        retry_count: Number of retry attempts on transient failures.

    Returns:
        1024-dimensional embedding vector as list of floats.

    Raises:
        EmbedException: If API call fails after retries or returns invalid data.
    """
    client = _get_mistral_client()

    for attempt in range(retry_count):
        try:
            response = client.embeddings.create(
                model="mistral-embed",
                inputs=[text],
            )
            embedding = response.data[0].embedding

            if not embedding or len(embedding) != 1024:
                raise EmbedException(f"Invalid embedding dimension: got {len(embedding) if embedding else 0}, expected 1024")

            return embedding

        except Exception as e:
            if attempt == retry_count - 1:
                raise EmbedException(f"Mistral Embed API failed after {retry_count} attempts: {e}")
            continue

    raise EmbedException("Unexpected error in embed_text")


def embed_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate embeddings for multiple text chunks.

    Args:
        chunks: List of chunk dicts with at least 'text' key.

    Returns:
        List of chunk dicts with added 'embedding' field (1024-dim vectors).

    Raises:
        EmbedException: If any embedding generation fails.
    """
    embedded_chunks = []
    for chunk in chunks:
        embedding = embed_text(chunk["text"])
        chunk_with_embedding = chunk.copy()
        chunk_with_embedding["embedding"] = embedding
        embedded_chunks.append(chunk_with_embedding)
    return embedded_chunks


def verify_embedding_vector(embedding: List[float]) -> bool:
    """Verify that an embedding vector is valid.

    Args:
        embedding: The embedding vector to verify.

    Returns:
        True if valid (1024 dimensions, all floats, no NaN/inf), False otherwise.
    """
    if not embedding:
        return False
    if len(embedding) != 1024:
        return False
    if not all(isinstance(x, (int, float)) for x in embedding):
        return False
    if any(x is None or abs(x) == float('inf') or abs(x) == float('nan') for x in embedding):
        return False
    return True


if __name__ == "__main__":
    print("=" * 70)
    print("REAL MISTRAL EMBED API TEST")
    print("=" * 70)

    test_texts = [
        "This is an English legal judgment document.",
        "یہ ایک اردو قانونی دستاویز ہے۔",
        "Mixed Urdu and English legal content with فریق اول clause."
    ]

    for i, text in enumerate(test_texts):
        try:
            embedding = embed_text(text)
            is_valid = verify_embedding_vector(embedding)
            lang = "English" if i == 0 else "Urdu" if i == 1 else "Mixed"
            print(f"Text {i+1} ({lang}):")
            print(f"  Valid: {is_valid}")
            print(f"  Dimensions: {len(embedding)}")
            print(f"  First 5 values: {embedding[:5]}")
            print()
        except EmbedException as e:
            print(f"Text {i+1} FAILED: {e}")
            print()

    print("=" * 70)
    print("REAL MISTRAL EMBED API TEST COMPLETE")
    print("=" * 70)