"""
Real qdrant_store.py — Qdrant Cloud integration for multilingual legal document storage.

Connects to Qdrant Cloud using QDRANT_URL and QDRANT_API_KEY from .env.
Manages 3 collections: case_law, statutes, client_documents with language-aware metadata.
Requires qdrant-client package and valid Qdrant Cloud credentials.
"""

import os
from typing import List, Dict, Any, Optional
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
)


class QdrantException(Exception):
    """Custom exception for Qdrant-related errors."""
    pass


_COLLECTIONS = ["case_law", "statutes", "client_documents"]
_VECTOR_SIZE = 1024  # mistral-embed dimension


_qdrant_client = None

def _get_qdrant_client(timeout: int = 60) -> QdrantClient:
    """Initialize and return Qdrant Cloud client with a timeout."""
    global _qdrant_client
    if _qdrant_client is None:
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if not url or not api_key:
            raise QdrantException("QDRANT_URL and QDRANT_API_KEY must be set in .env file.")
        _qdrant_client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
    return _qdrant_client


def _ensure_collections_exist(client: QdrantClient = None) -> None:
    """Create the three required collections if they don't exist, and ensure indexes exist."""
    if client is None:
        client = _get_qdrant_client()

    existing = {c.name for c in client.get_collections().collections}

    for name in _COLLECTIONS:
        if name not in existing:
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=_VECTOR_SIZE, distance=Distance.COSINE),
            )
            print(f"Created collection: {name}")
        else:
            print(f"Collection already exists: {name}")
    
    # Ensure language index exists for filtering
    _ensure_language_index(client)


def _ensure_language_index(client: QdrantClient) -> None:
    """Create payload indexes for filtering (language, user_id)."""
    for name in _COLLECTIONS:
        for field in ("language", "user_id"):
            try:
                client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema="keyword"
                )
                print(f"Created {field} index for {name}")
            except Exception as e:
                if "already exists" in str(e).lower() or "already exist" in str(e).lower():
                    pass  # Index already exists
                else:
                    print(f"Note: Could not create {field} index for {name}: {e}")


def _create_point_with_metadata(chunk: Dict[str, Any], collection: str, user_id: str = None) -> PointStruct:
    """Convert a chunk dict into a Qdrant PointStruct with proper metadata."""
    point_id = str(uuid4())

    payload = {
        "chunk_index": chunk.get("chunk_index"),
        "source_file": chunk.get("source_file", ""),
        "page_number": chunk.get("page_number", 1),
        "language": chunk.get("language", "english"),
        "word_count": chunk.get("word_count", 0),
        "text": chunk["text"],
        "collection": collection,
    }
    # Statute metadata (if present)
    if chunk.get("act_name"):
        payload["act_name"] = chunk["act_name"]
    if chunk.get("act_year"):
        payload["act_year"] = chunk["act_year"]
    if chunk.get("act_number"):
        payload["act_number"] = chunk["act_number"]
    # Judgment metadata (if present)
    if chunk.get("court_name"):
        payload["court_name"] = chunk["court_name"]
    if chunk.get("court_name_confidence") is not None:
        payload["court_name_confidence"] = chunk["court_name_confidence"]
    if chunk.get("judgment_year"):
        payload["judgment_year"] = chunk["judgment_year"]
    if chunk.get("judgment_year_confidence") is not None:
        payload["judgment_year_confidence"] = chunk["judgment_year_confidence"]
    if chunk.get("judgment_year_source"):
        payload["judgment_year_source"] = chunk["judgment_year_source"]
    if user_id:
        payload["user_id"] = user_id

    return PointStruct(
        id=point_id,
        vector=chunk["embedding"],
        payload=payload,
    )


def upsert_chunks(
    chunks: List[Dict[str, Any]],
    collection: str,
    user_id: str = None,
    client: QdrantClient = None
) -> int:
    """Store embedded chunks into a Qdrant collection.

    Args:
        chunks: List of chunk dicts with 'embedding' field (from embed_chunks).
        collection: Target collection name (case_law, statutes, client_documents).
        user_id: Optional user/firm identifier for access scoping.
        client: Optional pre-initialized QdrantClient.

    Returns:
        Number of points upserted.

    Raises:
        QdrantException: If collection invalid or upsert fails.
    """
    if collection not in _COLLECTIONS:
        raise QdrantException(f"Invalid collection: {collection}. Must be one of {_COLLECTIONS}")

    if client is None:
        client = _get_qdrant_client()

    ensure_collections_exist(client)

    points = [_create_point_with_metadata(chunk, collection, user_id) for chunk in chunks]

    client.upsert(collection_name=collection, points=points)
    return len(points)


def search_similar_vectors(
    query_vector: List[float],
    collection: str,
    limit: int = 10,
    language: str = None,
    user_id: str = None,
    client: QdrantClient = None
) -> List[Dict[str, Any]]:
    """Find similar vectors in a collection with optional filters.

    Args:
        query_vector: 1024-dim query embedding.
        collection: Collection to search (case_law, statutes, client_documents).
        limit: Maximum number of results.
        language: Optional language filter ("urdu", "english", "mixed").
        user_id: Optional user/firm filter for access scoping.
        client: Optional pre-initialized QdrantClient.

    Returns:
        List of result dicts with 'score', 'payload', 'id'.
    """
    if collection not in _COLLECTIONS:
        raise QdrantException(f"Invalid collection: {collection}. Must be one of {_COLLECTIONS}")

    if client is None:
        client = _get_qdrant_client()

    must_conditions = []
    should_conditions = []
    if language:
        if language in ("english", "urdu"):
            # Include both the specific language and mixed-language documents
            should_conditions = [
                FieldCondition(key="language", match=MatchValue(value=language)),
                FieldCondition(key="language", match=MatchValue(value="mixed")),
            ]
        else:
            must_conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))
    if user_id:
        must_conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))

    query_filter = None
    if should_conditions:
        query_filter = Filter(must=must_conditions or None, should=should_conditions)
    elif must_conditions:
        query_filter = Filter(must=must_conditions)

    results = client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=limit,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {"score": hit.score, "payload": hit.payload, "id": hit.id}
        for hit in results.points
    ]


def get_collection_info(collection: str, client: QdrantClient = None) -> Dict[str, Any]:
    """Get collection statistics."""
    if client is None:
        client = _get_qdrant_client()
    info = client.get_collection(collection_name=collection)
    return {
        "name": collection,
        "points_count": info.points_count,
        "vector_size": info.config.params.vectors.size,
        "distance": info.config.params.vectors.distance.value,
    }


def delete_document_points(document_id: str, source_file: str, collection: str, client: QdrantClient = None) -> int:
    """Delete all Qdrant points belonging to a specific document.

    Args:
        document_id: The document ID (e.g., doc_abc123). Used as prefix to find matching points.
        source_file: The source file path stored in chunk payload (fallback).
        collection: Qdrant collection name (case_law, statutes, client_documents).
        client: Optional pre-initialized QdrantClient.

    Returns:
        Number of points deleted.
    """
    if client is None:
        client = _get_qdrant_client()
    if collection not in _COLLECTIONS:
        raise QdrantException(f"Invalid collection: {collection}")

    # Scroll all points in the collection and match by document_id prefix in source_file.
    # This is robust to the physical file being already deleted from disk.
    from qdrant_client.http import models
    all_points, _ = client.scroll(
        collection_name=collection,
        limit=500,
        with_payload=True,
    )
    point_ids = [
        p.id for p in all_points
        if document_id in p.payload.get("source_file", "")
    ]
    if not point_ids:
        return 0
    client.delete(collection_name=collection, points_selector=models.PointIdsList(points=point_ids))
    return len(point_ids)


def delete_collection(collection: str, client: QdrantClient = None) -> bool:
    """Delete a collection (use with caution)."""
    if client is None:
        client = _get_qdrant_client()
    client.delete_collection(collection_name=collection)
    return True


if __name__ == "__main__":
    print("=" * 70)
    print("REAL QDRANT CLOUD INTEGRATION TEST")
    print("=" * 70)

    try:
        client = _get_qdrant_client()
        print(f"Connected to Qdrant Cloud: {os.getenv('QDRANT_URL')}")

        _ensure_collections_exist(client)

        for name in _COLLECTIONS:
            info = get_collection_info(name, client)
            print(f"Collection '{name}': {info['points_count']} points, {info['vector_size']} dims, {info['distance']}")

        print("\nQdrant Cloud connection test PASSED")

    except QdrantException as e:
        print(f"Qdrant connection FAILED: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

    print("=" * 70)
    print("QDRANT CLOUD TEST COMPLETE")
    print("=" * 70)


# --- Backward compatibility wrappers for existing tests ---
def get_qdrant_client():
    """Get Qdrant client (backward compatible)."""
    return _get_qdrant_client()


def store_chunks(chunks: List[Dict[str, Any]], collection: str, user_id: str = None) -> int:
    """Backward compatible wrapper."""
    return upsert_chunks(chunks, collection, user_id)


def search_similar(chunk: Dict[str, Any], collection: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Backward compatible wrapper."""
    client = _get_qdrant_client()
    return search_similar_vectors(chunk["embedding"], collection, limit)


def get_collection_stats(collection: str) -> Dict[str, Any]:
    """Backward compatible wrapper."""
    return get_collection_info(collection)


def verify_embedding_vector(embedding: List[float]) -> bool:
    """Verify embedding vector (same as in embed.py)."""
    if not embedding or len(embedding) != 1024:
        return False
    if not all(isinstance(x, (int, float)) for x in embedding):
        return False
    if any(x is None or abs(x) == float('inf') or abs(x) == float('nan') for x in embedding):
        return False
    return True


def ensure_collections_exist(qdrant):
    """Backward compatible wrapper."""
    _ensure_collections_exist(qdrant)