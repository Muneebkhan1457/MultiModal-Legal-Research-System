"""
state.py — TypedDict state schema for the LangGraph query pipeline.

This module defines the core state structure that flows through every node
in the LangGraph pipeline. The state schema captures all information needed
for legal research in Pakistan, supporting both Urdu and English throughout
the entire query lifecycle.

The state is passed between nodes, accumulating evidence, results, and
context as the query progresses through the pipeline.
"""

from typing import TypedDict, List, Dict, Optional, Any
from dataclasses import dataclass
from src.ingestion.language_detect import detect_language


class LangGraphState(TypedDict):
    """
    The complete state schema for the LangGraph query pipeline.

    This TypedDict defines all fields that can exist in the pipeline state,
    from input query to final answer. It supports the full legal research
    lifecycle with proper typing for both Urdu and English processing.
    """

    # === Input Fields ===
    query: str  # The original lawyer query (Urdu or English)
    conversation_id: Optional[str] = None
    message_id: Optional[str] = None  # For correlating response messages
    language: str  # Detected language of the query ("urdu", "english", "mixed")

    # === Processing Fields ===
    # Node 1-3 state
    rewritten_query: Optional[str] = None  # After language preservation rewrite
    multi_queries: Optional[List[str]] = None  # 3-4 rephrasings including cross-language variants

    # Node 4-6 state
    collection_filter: Optional[Dict[str, Any]] = None  # Which collections to search
    hybrid_results: Optional[List[Dict[str, Any]]] = None  # Results from hybrid search
    filtered_results: Optional[List[Dict[str, Any]]] = None  # After temporal filtering

    # Node 7-8 state
    reranked_chunks: Optional[List[Dict[str, Any]]] = None  # Top 5 chunks after reranking
    crag_score: Optional[float] = None  # CRAG relevance score
    should_abstain: Optional[bool] = None  # True if score < 0.7

    # Node 9-10 state
    citations_verified: Optional[bool] = None  # Whether citations match retrieved chunks
    cross_references: Optional[Dict[str, Any]] = None  # Contract vs. statute conflicts

    # Node 11 state
    compressed_context: Optional[Dict[str, Any]] = None  # Stripped-down context
    generated_answer: Optional[str] = None  # Final grounded answer
    answer_language: Optional[str] = None  # Language of the generated answer

    # === Multi-language Support ===
    urdu_query_variants: Optional[List[str]] = None  # Urdu rephrasings
    english_query_variants: Optional[List[str]] = None  # English rephrasings

    # === Memory Integration ===
    user_id: Optional[str] = None  # For user/firm access scoping
    user_memory: Optional[List[Dict[str, Any]]] = None  # Retrieved from long-term memory
    long_term_memories: Optional[List[Dict[str, Any]]] = None  # Retrieved long-term memory patterns

    # === HITL Integration ===
    needs_manual_review: Optional[bool] = None  # For HITL audit node
    manual_review_notes: Optional[Dict[str, Any]] = None  # Feedback for rejected answers
    hitl_decision: Optional[str] = None  # 'approve', 'edit', 'reject', 'auto_approved'
    answer_confidence: Optional[str] = None  # 'high', 'medium', 'low'

    # === Memory Save Results ===
    memory_saved: Optional[bool] = None  # Whether short-term memory was saved
    memory_save_reason: Optional[str] = None  # 'success' or error message

    # === Citation Metadata ===
    citation_metadata: Optional[Dict[str, Any]] = None  # Verification metadata from Node 9

    # === Tracking Fields ===
    node_executed: Optional[str] = None  # Track which node was last executed
    step_count: int = 0  # Number of nodes executed
    processing_time: Optional[float] = None  # Total time spent processing
    processing_error: Optional[str] = None  # Error message if a node failed

    # === Verification ===
    verification_timestamp: Optional[str] = None  # ISO timestamp for debugging


# === Helper Constants ===

# Query language detection thresholds
LANGUAGE_CONFIDENCE_THRESHOLD = 0.7  # For CRAG grader
ABSTAIN_THRESHOLD = 0.7  # If CRAG score < this, abstain and return raw citations
LANGUAGE_RATIO_THRESHOLD = 0.6  # For language classification

# Collection names (must match Qdrant collections from Phase 3)
CASE_LAW_COLLECTION = "case_law"
STATUTES_COLLECTION = "statutes"
CLIENT_DOCUMENTS_COLLECTION = "client_documents"

# Time filters for statutes
CURRENT_STATUTES_YEARS = list(range(2020, 2027))  # Relevant and current statutes
SUPPRESSED_STATUTES_YEARS = list(range(1900, 1920))  # Old, repealed statutes

# Document type classifiers
DOCUMENT_TYPE_JUDGMENT = "judgment"
DOCUMENT_TYPE_STATUTE = "statute"
DOCUMENT_TYPE_CONTRACT = "contract"
DOCUMENT_TYPE_FIR = "fir"
DOCUMENT_TYPE_BAIL_ORDER = "bail_order"


# === Language Detection Specific ===

# Urdu Unicode ranges (for language detection)
URDU_ARABIC_RANGE = (0x0600, 0x06FF)
URDU_PERSIAN_RANGE = (0x0750, 0x077F)
URDU_EXTENDED_RANGE = (0x08A0, 0x08FF)
URDU_PRESENTATION_FORMS_A = (0xFB50, 0xFDFF)
URDU_PRESENTATION_FORMS_B = (0xFE70, 0xFEFF)

# English script ranges (Latin letters)
ENGLISH_LATIN_RANGE = (0x0041, 0x005A)  # A-Z uppercase
ENGLISH_LATIN_LOWER = (0x0061, 0x007A)  # a-z lowercase
ENGLISH_LATIN_ACCENTED = (0x00C0, 0x00FF)  # Latin-1 supplement


# === Error Types for LangGraph ===

class LangGraphError(Exception):
    """Base exception for LangGraph pipeline errors."""
    pass


class QueryRewriteError(LangGraphError):
    """Error during query rewrite node."""
    pass


class CollectionClassifierError(LangGraphError):
    """Error during collection classification."""
    pass


class CitationVerificationError(LangGraphError):
    """Error during citation verification."""
    pass


class CrossReferenceError(LangGraphError):
    """Error during cross-reference analysis."""
    pass


# === Utility Functions ===


def validate_language(lang: str) -> bool:
    """Validate that the language is supported."""
    return lang in ["urdu", "english", "mixed"]


def create_initial_state(query: str, conversation_id: Optional[str] = None, user_id: Optional[str] = None, message_id: Optional[str] = None) -> LangGraphState:
    """Create initial LangGraph state with language detection.

    Args:
        query: The original lawyer query (Urdu or English)
        conversation_id: Optional conversation identifier
        user_id: Optional user/firm identifier for access scoping
        message_id: Optional message identifier for correlating responses

    Returns:
        Initial LangGraphState with detected language
    """
    # Use the canonical detect_language() for consistent thresholds
    detected_lang = detect_language(query) if query else "english"

    state = LangGraphState(
        query=query,
        conversation_id=conversation_id,
        message_id=message_id,
        user_id=user_id,
        language=detected_lang,
        node_executed="node_0_initial",
        step_count=0,
        verification_timestamp=""
    )

    return state


def _is_urdu_arabic_char(ch: str) -> bool:
    """Check if a character is in the Urdu/Arabic Unicode ranges."""
    val = ord(ch)
    return (
        (URDU_ARABIC_RANGE[0] <= val <= URDU_ARABIC_RANGE[1]) or
        (URDU_PERSIAN_RANGE[0] <= val <= URDU_PERSIAN_RANGE[1]) or
        (URDU_EXTENDED_RANGE[0] <= val <= URDU_EXTENDED_RANGE[1]) or
        (URDU_PRESENTATION_FORMS_A[0] <= val <= URDU_PRESENTATION_FORMS_A[1]) or
        (URDU_PRESENTATION_FORMS_B[0] <= val <= URDU_PRESENTATION_FORMS_B[1])
    )


def create_cross_language_variants(query: str, detected_language: str) -> Dict[str, List[str]]:
    """Create cross-language query variants for better retrieval.

    Args:
        query: Original query
        detected_language: Language of the original query

    Returns:
        Dict with 'urdu' and 'english' variant lists
    """
    variants = {
        "urdu": [],
        "english": []
    }

    # For Urdu queries, also generate English variants
    if detected_language in ["urdu", "mixed"]:
        # Simple translation-style variants (in real implementation, would use translation API)
        english_variants = [
            f"legal case {query}",
            f" Pakistani law {query}",
            f" court case {query}",
        ]
        variants["english"] = english_variants

    # For English queries, also generate Urdu variants
    if detected_language in ["english", "mixed"]:
        urdu_variants = [
            f"قانونی معاملہ {query}",
            f" پاکستانی عدالتی نظام {query}",
            f" شرخی مقدمہ {query}",
        ]
        variants["urdu"] = urdu_variants

    # Add original as a variant in its own language
    if detected_language == "urdu":
        variants["urdu"].append(query)
    elif detected_language == "english":
        variants["english"].append(query)
    else:
        variants["urdu"].append(query)
        variants["english"].append(query)

    return variants


if __name__ == "__main__":
    print("=" * 70)
    print("LANGGRAPH STATE MODULE TEST")
    print("=" * 70)

    # Test initial state creation
    test_queries = [
        "This is an English legal judgment",
        "یہ ایک اردو قانونی دستاویز ہے",
        "Mixed query with فریق اول clause"
    ]

    for query in test_queries:
        state = create_initial_state(query)
        print(f"\nQuery: {query[:50]}...")
        print(f"  Detected Language: {state['language']}")
        print(f"  Node Executed: {state['node_executed']}")
        print(f"  Step Count: {state['step_count']}")
        print(f"  Valid State: {validate_language(state['language'])}")

    # Test cross-language variants
    print("\n" + "=" * 70)
    print("Cross-Language Variant Generation")
    print("=" * 70)

    variants = create_cross_language_variants("Case law for 2015 FIR", "english")
    print(f"English query variants: {len(variants['english'])}")
    for v in variants['english']:
        print(f"  - {v}")

    variants2 = create_cross_language_variants("قانونی مقدمہ", "urdu")
    print(f"\nUrdu query variants: {len(variants2['urdu'])}")
    for v in variants2['urdu']:
        print(f"  - {v}")

    print("=" * 70)
    print("LANGGRAPH STATE MODULE TEST COMPLETE")
    print("=" * 70)
