"""
long_term.py — Long-term user memory using Qdrant Cloud.

Stores persistent user preferences, legal interests, and learned patterns across sessions.
Uses a dedicated Qdrant collection `user_memories` with user_id scoping for privacy.

Memory types:
- user_preferences: Language preference, response style, jurisdiction focus
- legal_interests: Practice areas, frequently queried topics
- interaction_patterns: Common query types, successful search patterns
- rejected_answers: Explicitly rejected answers to avoid repetition
"""

import os
from dotenv import load_dotenv
load_dotenv()

import json
from typing import List, Dict, Any, Optional
from uuid import uuid4
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
)


class LongTermMemory:
    """
    Manages long-term user memory in Qdrant Cloud.
    
    Each user gets isolated memory storage via user_id filtering.
    Embeddings are generated from memory content for semantic retrieval.
    """
    
    COLLECTION_NAME = "user_memories"
    VECTOR_SIZE = 1024  # mistral-embed dimension
    
    MEMORY_TYPES = [
        "user_preference",
        "legal_interest", 
        "interaction_pattern",
        "rejected_answer"
    ]
    
    def __init__(self, client: QdrantClient = None):
        """
        Initialize long-term memory with Qdrant client.
        
        Args:
            client: Optional pre-configured QdrantClient. Creates new one if not provided.
        """
        if client is None:
            url = os.getenv("QDRANT_URL")
            api_key = os.getenv("QDRANT_API_KEY")
            if not url or not api_key:
                raise ValueError("QDRANT_URL and QDRANT_API_KEY must be set in .env")
            client = QdrantClient(url=url, api_key=api_key)
        
        self.client = client
        self._ensure_collection_exists()
        self._ensure_user_id_index()
    
    def _ensure_collection_exists(self):
        """Create user_memories collection if it doesn't exist."""
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.COLLECTION_NAME not in collections:
                self.client.create_collection(
                    collection_name=self.COLLECTION_NAME,
                    vectors_config=VectorParams(size=self.VECTOR_SIZE, distance=Distance.COSINE)
                )
                print(f"[LongTermMemory] Created collection: {self.COLLECTION_NAME}")
            else:
                print(f"[LongTermMemory] Collection exists: {self.COLLECTION_NAME}")
            
            # Ensure user_id index exists for filtering
            self._ensure_user_id_index()
                
        except Exception as e:
            print(f"[LongTermMemory] Error ensuring collection: {e}")
            raise
    
    def _ensure_user_id_index(self):
        """Create payload indexes for efficient filtering."""
        indexes = [
            ("user_id", "keyword"),
            ("memory_type", "keyword"),
        ]
        
        for field_name, field_schema in indexes:
            try:
                self.client.create_payload_index(
                    collection_name=self.COLLECTION_NAME,
                    field_name=field_name,
                    field_schema=field_schema
                )
                print(f"[LongTermMemory] Created {field_name} index")
            except Exception as e:
                # Index might already exist, ignore if so
                if "already exists" not in str(e).lower():
                    print(f"[LongTermMemory] Index creation note ({field_name}): {e}")
    
    def _create_memory_embedding(self, text: str) -> List[float]:
        """
        Create embedding for memory text using Mistral Embed API.
        
        Args:
            text: Memory content to embed
            
        Returns:
            1024-dim embedding vector
        """
        try:
            from mistralai.client import Mistral
            
            api_key = os.getenv("MISTRAL_API_KEY")
            if not api_key:
                raise ValueError("MISTRAL_API_KEY not set")
            
            client = Mistral(api_key=api_key)
            response = client.embeddings.create(
                model="mistral-embed",
                inputs=[text]
            )
            return response.data[0].embedding
            
        except Exception as e:
            print(f"[LongTermMemory] Embedding error: {e}")
            # Return zero vector as fallback (will match nothing)
            return [0.0] * self.VECTOR_SIZE
    
    def store_memory(
        self,
        user_id: str,
        memory_type: str,
        content: str,
        metadata: Dict[str, Any] = None
    ) -> str:
        """
        Store a memory for a user.
        
        Args:
            user_id: User identifier (required for scoping)
            memory_type: One of MEMORY_TYPES
            content: Natural language description of the memory
            metadata: Optional additional metadata
            
        Returns:
            Memory ID (UUID)
        """
        if memory_type not in self.MEMORY_TYPES:
            raise ValueError(f"Invalid memory_type: {memory_type}. Must be one of {self.MEMORY_TYPES}")
        
        if not user_id:
            raise ValueError("user_id is required")
        
        memory_id = str(uuid4())
        embedding = self._create_memory_embedding(content)
        
        payload = {
            "memory_id": memory_id,
            "user_id": user_id,
            "memory_type": memory_type,
            "content": content,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
        
        if metadata:
            payload.update(metadata)
        
        point = PointStruct(
            id=memory_id,
            vector=embedding,
            payload=payload
        )
        
        try:
            self.client.upsert(
                collection_name=self.COLLECTION_NAME,
                points=[point]
            )
            print(f"[LongTermMemory] Stored {memory_type} for user {user_id}: {memory_id}")
            return memory_id
        except Exception as e:
            print(f"[LongTermMemory] Error storing memory: {e}")
            raise
    
    def retrieve_memories(
        self,
        user_id: str,
        query: str = None,
        memory_type: str = None,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories for a user.
        
        Args:
            user_id: User identifier (required for scoping)
            query: Optional natural language query to find semantically similar memories
            memory_type: Optional filter by memory type
            limit: Maximum number of memories to return
            
        Returns:
            List of memory dicts with content, type, and metadata
        """
        if not user_id:
            raise ValueError("user_id is required")
        
        must_conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        
        if memory_type:
            if memory_type not in self.MEMORY_TYPES:
                raise ValueError(f"Invalid memory_type: {memory_type}")
            must_conditions.append(FieldCondition(key="memory_type", match=MatchValue(value=memory_type)))
        
        query_filter = Filter(must=must_conditions)
        
        if query:
            # Semantic search with embedding
            query_embedding = self._create_memory_embedding(query)
            results = self.client.search(
                collection_name=self.COLLECTION_NAME,
                query_vector=query_embedding,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
        else:
            # Retrieve most recent by type (scroll with filter)
            results = self.client.scroll(
                collection_name=self.COLLECTION_NAME,
                scroll_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )[0]
        
        memories = []
        for hit in results:
            payload = hit.payload if hasattr(hit, 'payload') else hit
            score = hit.score if hasattr(hit, 'score') else 1.0
            
            memories.append({
                "memory_id": payload.get("memory_id"),
                "memory_type": payload.get("memory_type"),
                "content": payload.get("content"),
                "created_at": payload.get("created_at"),
                "updated_at": payload.get("updated_at"),
                "score": score,
                **{k: v for k, v in payload.items() 
                   if k not in ["memory_id", "user_id", "memory_type", "content", "created_at", "updated_at"]}
            })
        
        return memories
    
    def get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        """Get all preferences for a user as a structured dict."""
        prefs = self.retrieve_memories(user_id, memory_type="user_preference", limit=20)
        return {p["content"]: p for p in prefs}
    
    def get_legal_interests(self, user_id: str) -> List[Dict[str, Any]]:
        """Get user's legal interest areas."""
        return self.retrieve_memories(user_id, memory_type="legal_interest", limit=20)
    
    def get_rejected_answers(self, user_id: str) -> List[Dict[str, Any]]:
        """Get answers user has explicitly rejected (to avoid repeating)."""
        return self.retrieve_memories(user_id, memory_type="rejected_answer", limit=20)
    
    def record_rejected_answer(
        self,
        user_id: str,
        query: str,
        answer: str,
        reason: str = None
    ) -> str:
        """Record an answer the user rejected (for HITL feedback loop)."""
        content = f"Query: {query}\nRejected Answer: {answer}"
        if reason:
            content += f"\nReason: {reason}"
        
        return self.store_memory(
            user_id=user_id,
            memory_type="rejected_answer",
            content=content,
            metadata={"original_query": query, "rejected_answer": answer, "reason": reason}
        )
    
    def record_successful_interaction(
        self,
        user_id: str,
        query: str,
        answer: str,
        confidence: float
    ) -> str:
        """Record a successful query-answer pair as an interaction pattern."""
        content = f"Query: {query}\nAnswer: {answer[:200]}...\nConfidence: {confidence}"
        return self.store_memory(
            user_id=user_id,
            memory_type="interaction_pattern",
            content=content,
            metadata={"query": query, "confidence": confidence, "success": True}
        )
    
    def update_preference(self, user_id: str, key: str, value: str) -> str:
        """Set or update a user preference."""
        content = f"Preference: {key} = {value}"
        return self.store_memory(
            user_id=user_id,
            memory_type="user_preference",
            content=content,
            metadata={"preference_key": key, "preference_value": value}
        )
    
    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """Delete a specific memory."""
        try:
            self.client.delete(
                collection_name=self.COLLECTION_NAME,
                points_selector=[memory_id]
            )
            return True
        except Exception as e:
            print(f"[LongTermMemory] Error deleting memory: {e}")
            return False


# Singleton instance
_long_term_memory = None


def get_long_term_memory() -> LongTermMemory:
    """Get or create the global LongTermMemory instance."""
    global _long_term_memory
    if _long_term_memory is None:
        _long_term_memory = LongTermMemory()
    return _long_term_memory


if __name__ == "__main__":
    print("=" * 70)
    print("LONG-TERM MEMORY MODULE TEST")
    print("=" * 70)
    
    try:
        memory = LongTermMemory()
        print("✓ Connected to Qdrant Cloud")
        
        # Test storing a preference
        mem_id = memory.store_memory(
            user_id="test_user_123",
            memory_type="user_preference",
            content="Prefers Urdu responses with English citations",
            metadata={"preference_key": "response_language", "preference_value": "urdu_with_english_citations"}
        )
        print(f"✓ Stored preference: {mem_id}")
        
        # Test retrieving
        prefs = memory.retrieve_memories("test_user_123", memory_type="user_preference")
        print(f"✓ Retrieved {len(prefs)} preferences")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
    
    print("=" * 70)
    print("LONG-TERM MEMORY TEST COMPLETE")
    print("=" * 70)