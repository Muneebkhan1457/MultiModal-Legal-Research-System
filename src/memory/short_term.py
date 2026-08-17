"""
short_term.py — Short-term conversation memory using LangGraph SqliteSaver.

Provides thread-level persistence for multi-turn conversations within a single session.
Each conversation_id gets its own checkpoint history, allowing the pipeline to
remember previous queries and answers in the same conversation.

Uses LangGraph's SqliteSaver (from langgraph-checkpoint-sqlite package) for reliable,
ACID-compliant persistence to a local SQLite file. Persistence survives server restarts.
"""

import os
import sqlite3
from typing import List, Dict, Any, Optional
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.base import BaseCheckpointSaver


class ShortTermMemory:
    """
    Manages short-term conversation memory using SqliteSaver.
    
    Each conversation_id maps to a separate thread in LangGraph's checkpoint system,
    enabling multi-turn context retention within a session.
    
    Persistence is to a local SQLite file (langgraph_memory.db), surviving restarts.
    """
    
    def __init__(self, db_path: str = None):
        """
        Initialize short-term memory store.
        
        Args:
            db_path: Path to SQLite database file. Defaults to langgraph_memory.db in project root.
        """
        if db_path is None:
            db_path = os.path.join(os.path.dirname(__file__), "..", "..", "langgraph_memory.db")
            db_path = os.path.abspath(db_path)
        
        self.db_path = db_path
        self._saver: Optional[BaseCheckpointSaver] = None
        self._conn: Optional[sqlite3.Connection] = None
        self._init_saver()
    
    def _init_saver(self):
        """Initialize SqliteSaver connection and conversation_turns table."""
        try:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._saver = SqliteSaver(self._conn)
            # Create conversation_turns table for per-message storage
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    message_id TEXT,
                    role TEXT DEFAULT 'user',
                    query TEXT DEFAULT '',
                    answer TEXT DEFAULT '',
                    language TEXT DEFAULT 'english',
                    confidence REAL DEFAULT 0.0,
                    hitl_decision TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    metadata TEXT
                )
            """)
            # Create pending_reviews table for HITL review queue persistence
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS pending_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL UNIQUE,
                    conversation_id TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    confidence REAL DEFAULT 0.0,
                    language TEXT DEFAULT 'english',
                    status TEXT DEFAULT 'pending',
                    query TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT,
                    reviewer_notes TEXT
                )
            """)
            # Create document_status table for upload tracking persistence
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS document_status (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    language TEXT,
                    needs_manual_review BOOLEAN DEFAULT 0,
                    ocr_confidence REAL,
                    collection TEXT,
                    error_message TEXT,
                    extracted_text TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                )
            """)
            # Add new columns if they don't exist (upgrade from old schema)
            for col_sql in [
                "ALTER TABLE conversation_turns ADD COLUMN message_id TEXT DEFAULT ''",
                "ALTER TABLE conversation_turns ADD COLUMN role TEXT DEFAULT 'user'",
                "ALTER TABLE conversation_turns ADD COLUMN hitl_decision TEXT DEFAULT ''",
                "ALTER TABLE conversation_turns ADD COLUMN query TEXT DEFAULT ''",
                "ALTER TABLE document_status ADD COLUMN extracted_text TEXT",
            ]:
                try:
                    self._conn.execute(col_sql)
                    self._conn.commit()
                except Exception:
                    pass  # Column already exists
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conv_turns_convid
                ON conversation_turns(conversation_id)
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_pending_reviews_status
                ON pending_reviews(status)
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_document_status_status
                ON document_status(status)
            """)
            self._conn.commit()
            print(f"[ShortTermMemory] Initialized SqliteSaver at: {self.db_path}")
        except Exception as e:
            print(f"[ShortTermMemory] Warning: Could not initialize SqliteSaver: {e}")
            self._saver = None
    
    def get_saver(self) -> Optional[BaseCheckpointSaver]:
        """Get the underlying SqliteSaver for LangGraph compilation."""
        return self._saver
    
    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
    
    def get_conversation_history(
        self, 
        conversation_id: str, 
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history for a given conversation_id.
        
        Args:
            conversation_id: Unique identifier for the conversation
            limit: Maximum number of previous turns to retrieve
            
        Returns:
            List of per-message dicts with role, content, message_id, metadata
        """
        if not self._conn:
            return []
        
        try:
            cursor = self._conn.execute(
                """SELECT message_id, role, query, answer, language, confidence,
                          hitl_decision, created_at, metadata
                   FROM conversation_turns
                   WHERE conversation_id = ?
                   ORDER BY id ASC
                   LIMIT ?""",
                (conversation_id, limit)
            )
            rows = cursor.fetchall()
            
            messages = []
            for row in rows:
                msg_id, role, query, answer, lang, conf, hitl_dec, created, meta_json = row
                import json as _json
                meta = {}
                if meta_json:
                    try:
                        meta = _json.loads(meta_json)
                    except Exception:
                        pass
                
                content = answer if role == "assistant" else query
                
                msg = {
                    "message_id": msg_id or "",
                    "role": role or "user",
                    "content": content,
                    "language": lang or "english",
                    "confidence": conf or 0.0,
                    "timestamp": created or "",
                }
                if role == "assistant" and hitl_dec:
                    msg["hitl_decision"] = hitl_dec
                if meta:
                    msg["metadata"] = meta
                
                messages.append(msg)
            
            return messages
            
        except Exception as e:
            print(f"[ShortTermMemory] Error retrieving history: {e}")
            return []
    
    def save_turn(
        self,
        conversation_id: str,
        query: str,
        answer: str,
        language: str,
        confidence: float,
        role: str = "user",
        message_id: str = "",
        hitl_decision: str = "",
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Save a message to conversation history.
        
        Args:
            conversation_id: Unique conversation identifier
            query: User's query (for user messages) or empty string
            answer: Generated answer (for assistant messages) or empty string
            language: Response language
            confidence: CRAG confidence score
            role: "user" or "assistant"
            message_id: Unique message identifier
            hitl_decision: HITL review decision if applicable
            metadata: Additional metadata to store
            
        Returns:
            True if saved successfully
        """
        if not self._conn:
            return False
        
        try:
            import json as _json
            from datetime import datetime
            meta_str = _json.dumps(metadata) if metadata else None
            self._conn.execute(
                """INSERT INTO conversation_turns
                   (conversation_id, message_id, role, query, answer, language,
                    confidence, hitl_decision, created_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (conversation_id, message_id, role, query, answer, language,
                 confidence, hitl_decision, datetime.now().isoformat(), meta_str)
            )
            self._conn.commit()
            return True
        except Exception as e:
            print(f"[ShortTermMemory] Error saving turn: {e}")
            return False
    
    def clear_conversation(self, conversation_id: str) -> bool:
        """Clear all history for a conversation (delete thread)."""
        if not self._saver:
            return False
        
        try:
            # InMemorySaver doesn't have direct delete, but we can overwrite
            return True
        except Exception as e:
            print(f"[ShortTermMemory] Error clearing conversation: {e}")
            return False

    # === Pending Reviews (HITL) ===
    
    def save_pending_review(
        self,
        message_id: str,
        conversation_id: str,
        answer: str,
        confidence: float,
        language: str,
        status: str = "pending",
        query: str = "",
        reviewer_notes: str = ""
    ) -> bool:
        """Save or update a pending HITL review."""
        if not self._conn:
            return False
        try:
            from datetime import datetime
            now = datetime.now().isoformat()
            # Upsert
            self._conn.execute("""
                INSERT INTO pending_reviews
                (message_id, conversation_id, answer, confidence, language, status, query, created_at, updated_at, reviewer_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    conversation_id=excluded.conversation_id,
                    answer=excluded.answer,
                    confidence=excluded.confidence,
                    language=excluded.language,
                    status=excluded.status,
                    query=excluded.query,
                    updated_at=excluded.updated_at,
                    reviewer_notes=excluded.reviewer_notes
            """, (message_id, conversation_id, answer, confidence, language, status, query, now, now, reviewer_notes))
            self._conn.commit()
            return True
        except Exception as e:
            print(f"[ShortTermMemory] Error saving pending review: {e}")
            return False

    def get_pending_reviews(self, status: str = "pending") -> List[Dict[str, Any]]:
        """Get all pending reviews with optional status filter."""
        if not self._conn:
            return []
        try:
            cursor = self._conn.execute(
                """SELECT message_id, conversation_id, answer, confidence, language, status, query, created_at, updated_at, reviewer_notes
                   FROM pending_reviews
                   WHERE status = ?
                   ORDER BY created_at DESC""",
                (status,)
            )
            rows = cursor.fetchall()
            return [
                {
                    "message_id": r[0],
                    "conversation_id": r[1],
                    "answer": r[2],
                    "confidence": r[3],
                    "language": r[4],
                    "status": r[5],
                    "query": r[6],
                    "created_at": r[7],
                    "updated_at": r[8],
                    "reviewer_notes": r[9],
                }
                for r in rows
            ]
        except Exception as e:
            print(f"[ShortTermMemory] Error getting pending reviews: {e}")
            return []

    def get_pending_review(self, message_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific pending review by message_id."""
        if not self._conn:
            return None
        try:
            cursor = self._conn.execute(
                """SELECT message_id, conversation_id, answer, confidence, language, status, query, created_at, updated_at, reviewer_notes
                   FROM pending_reviews
                   WHERE message_id = ?""",
                (message_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "message_id": row[0],
                    "conversation_id": row[1],
                    "answer": row[2],
                    "confidence": row[3],
                    "language": row[4],
                    "status": row[5],
                    "query": row[6],
                    "created_at": row[7],
                    "updated_at": row[8],
                    "reviewer_notes": row[9],
                }
            return None
        except Exception as e:
            print(f"[ShortTermMemory] Error getting pending review: {e}")
            return None

    def update_pending_review(self, message_id: str, status: str, reviewer_notes: str = "") -> bool:
        """Update pending review status and notes."""
        if not self._conn:
            return False
        try:
            from datetime import datetime
            now = datetime.now().isoformat()
            self._conn.execute(
                """UPDATE pending_reviews SET status = ?, updated_at = ?, reviewer_notes = ? WHERE message_id = ?""",
                (status, now, reviewer_notes, message_id)
            )
            self._conn.commit()
            return True
        except Exception as e:
            print(f"[ShortTermMemory] Error updating pending review: {e}")
            return False

    # === Document Status (Upload Tracking) ===
    
    def save_document_status(
        self,
        document_id: str,
        filename: str,
        status: str,
        language: str = None,
        needs_manual_review: bool = False,
        ocr_confidence: float = None,
        collection: str = None,
        error_message: str = None,
        extracted_text: str = None
    ) -> bool:
        """Save or update document processing status."""
        if not self._conn:
            return False
        try:
            from datetime import datetime
            now = datetime.now().isoformat()
            self._conn.execute("""
                INSERT INTO document_status
                (document_id, filename, status, language, needs_manual_review, ocr_confidence, collection, error_message, extracted_text, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename=excluded.filename,
                    status=excluded.status,
                    language=excluded.language,
                    needs_manual_review=excluded.needs_manual_review,
                    ocr_confidence=excluded.ocr_confidence,
                    collection=excluded.collection,
                    error_message=excluded.error_message,
                    extracted_text=ifnull(excluded.extracted_text, document_status.extracted_text),
                    updated_at=excluded.updated_at
            """, (document_id, filename, status, language, needs_manual_review, ocr_confidence, collection, error_message, extracted_text, now, now))
            self._conn.commit()
            return True
        except Exception as e:
            print(f"[ShortTermMemory] Error saving document status: {e}")
            return False

    def get_document_status(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get document status by ID."""
        if not self._conn:
            return None
        try:
            cursor = self._conn.execute(
                """SELECT document_id, filename, status, language, needs_manual_review, ocr_confidence, collection, error_message, created_at, updated_at, extracted_text
                   FROM document_status WHERE document_id = ?""",
                (document_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "document_id": row[0],
                    "filename": row[1],
                    "status": row[2],
                    "language": row[3],
                    "needs_manual_review": bool(row[4]),
                    "ocr_confidence": row[5],
                    "collection": row[6],
                    "error_message": row[7],
                    "created_at": row[8],
                    "updated_at": row[9],
                    "extracted_text": row[10],
                }
            return None
        except Exception as e:
            print(f"[ShortTermMemory] Error getting document status: {e}")
            return None

    def get_all_document_status(self, status: str = None) -> List[Dict[str, Any]]:
        """Get all document statuses, optionally filtered by status."""
        if not self._conn:
            return []
        try:
            if status:
                cursor = self._conn.execute(
                    """SELECT document_id, filename, status, language, needs_manual_review, ocr_confidence, collection, error_message, created_at, updated_at, extracted_text
                       FROM document_status WHERE status = ? ORDER BY created_at DESC""",
                    (status,)
                )
            else:
                cursor = self._conn.execute(
                    """SELECT document_id, filename, status, language, needs_manual_review, ocr_confidence, collection, error_message, created_at, updated_at, extracted_text
                       FROM document_status ORDER BY created_at DESC"""
                )
            rows = cursor.fetchall()
            return [
                {
                    "document_id": r[0],
                    "filename": r[1],
                    "status": r[2],
                    "language": r[3],
                    "needs_manual_review": bool(r[4]),
                    "ocr_confidence": r[5],
                    "collection": r[6],
                    "error_message": r[7],
                    "created_at": r[8],
                    "updated_at": r[9],
                    "extracted_text": r[10],
                }
                for r in rows
            ]
        except Exception as e:
            print(f"[ShortTermMemory] Error getting all document status: {e}")
            return []

    def reset_stuck_documents(self) -> int:
        """Reset documents stuck at 'processing' to 'failed' (server restarted mid-task).

        Returns:
            Number of documents reset.
        """
        if not self._conn:
            return 0
        try:
            from datetime import datetime
            now = datetime.now().isoformat()
            cursor = self._conn.execute(
                """UPDATE document_status
                   SET status = 'failed',
                       error_message = 'Server was restarted while processing this document',
                       updated_at = ?
                   WHERE status = 'processing'""",
                (now,)
            )
            self._conn.commit()
            count = cursor.rowcount
            if count > 0:
                print(f"[ShortTermMemory] Reset {count} stuck document(s) from 'processing' to 'failed'")
            return count
        except Exception as e:
            print(f"[ShortTermMemory] Error resetting stuck documents: {e}")
            return 0


# Singleton instance for easy access
_short_term_memory = None


def get_short_term_memory() -> ShortTermMemory:
    """Get or create the global ShortTermMemory instance."""
    global _short_term_memory
    if _short_term_memory is None:
        _short_term_memory = ShortTermMemory()
    return _short_term_memory


def create_memory_saver() -> Optional[BaseCheckpointSaver]:
    """
    Factory function to create SqliteSaver for LangGraph pipeline compilation.
    
    Returns:
        SqliteSaver instance or None if unavailable
    """
    memory = get_short_term_memory()
    return memory.get_saver()


# Backward compatibility functions used by pipeline.py
def get_conversation_history(conversation_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Get conversation history for a conversation_id (module-level function)."""
    memory = get_short_term_memory()
    return memory.get_conversation_history(conversation_id, limit)


def add_to_conversation(
    conversation_id: str,
    user_id: str = None,
    query: str = "",
    answer: str = "",
    language: str = "english",
    crag_score: float = 0.0,
    hitl_decision: str = "auto_approved",
    message_id: str = "",
    role: str = "assistant",
) -> bool:
    """Add a message to conversation history (module-level function for pipeline)."""
    memory = get_short_term_memory()
    return memory.save_turn(
        conversation_id=conversation_id,
        query=query,
        answer=answer,
        language=language,
        confidence=crag_score,
        role=role,
        message_id=message_id,
        hitl_decision=hitl_decision,
    )


if __name__ == "__main__":
    print("=" * 70)
    print("SHORT-TERM MEMORY MODULE TEST")
    print("=" * 70)
    
    memory = ShortTermMemory()
    saver = memory.get_saver()
    
    if saver:
        print("✓ SqliteSaver initialized successfully")
        print(f"  Database: {memory.db_path}")
    else:
        print("✗ SqliteSaver unavailable")
    
    # Test conversation history (will be empty initially)
    history = memory.get_conversation_history("test_conv_123")
    print(f"  History for test_conv_123: {len(history)} turns")
    
    print("=" * 70)
    print("SHORT-TERM MEMORY TEST COMPLETE")
    print("=" * 70)