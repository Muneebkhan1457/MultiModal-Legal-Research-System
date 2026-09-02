"""
LangGraph Query Pipeline — End-to-End Legal Research System

This module implements the complete LangGraph pipeline for Pakistani legal research,
processing lawyer queries through 14 stages to deliver citation-grounded answers
in the correct language.

The pipeline handles:
- Bilingual query processing (Urdu/English)
- Cross-language expansion for comprehensive retrieval
- Temporal law filtering to exclude repealed statutes
- Confidence-based response generation with optional abstention
- Citation verification and conflict detection
- Context compression for concise, accurate answers
- HITL (Human-in-the-Loop) integration for audit trails
- Short-term and long-term memory integration

The implementation uses LangGraph's compiler to create a robust, maintainable
pipeline with clear error handling and logging for debugging.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.base import BaseCheckpointSaver
from typing import Dict, Any, List, Optional
from datetime import datetime
import time
import sys

from src.graph.state import (
    LangGraphState,
    CASE_LAW_COLLECTION,
    STATUTES_COLLECTION,
    CLIENT_DOCUMENTS_COLLECTION,
    LANGUAGE_CONFIDENCE_THRESHOLD,
    ABSTAIN_THRESHOLD,
    CURRENT_STATUTES_YEARS,
    SUPPRESSED_STATUTES_YEARS,
    DOCUMENT_TYPE_JUDGMENT,
    DOCUMENT_TYPE_STATUTE,
    DOCUMENT_TYPE_CONTRACT,
    DOCUMENT_TYPE_FIR,
    DOCUMENT_TYPE_BAIL_ORDER,
    create_cross_language_variants,
    validate_language,
    QueryRewriteError,
    CollectionClassifierError,
    CitationVerificationError,
    CrossReferenceError,
)

from src.indexing.qdrant_store import search_similar, get_collection_stats

from src.ingestion.language_detect import detect_language
from src.memory.short_term import get_conversation_history, add_to_conversation
from src.memory.long_term import get_long_term_memory, LongTermMemory

from dotenv import load_dotenv
import os
load_dotenv()

from src.llm.gateway import chat_completion

MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")

def _get_mistral_client():
    """Lazy-init Mistral client for answer generation."""
    if not MISTRAL_API_KEY:
        return None
    try:
        from mistralai.client import Mistral
        return Mistral(api_key=MISTRAL_API_KEY)
    except ImportError:
        return None


def _get_memory_saver():
    """Get LangGraph memory saver for persistence (SqliteSaver)."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3

        memory_file = "langgraph_memory.db"
        conn = sqlite3.connect(memory_file, check_same_thread=False)
        return SqliteSaver(conn)
    except ImportError:
        _safe_print("Warning: SqliteSaver not available, using no checkpointer")
        return None


class LangGraphPipelineError(Exception):
    """Custom exception for LangGraph pipeline errors."""
    pass


def _safe_print(*args, **kwargs) -> None:
    """Print text safely, handling Unicode characters on Windows."""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                safe_args.append(arg.encode(sys.stdout.encoding or 'utf-8', errors='replace').decode(sys.stdout.encoding or 'utf-8'))
            else:
                safe_args.append(arg)
        print(*safe_args, **kwargs)


def _log_node_execution(state: LangGraphState, node_name: str) -> LangGraphState:
    """Update execution tracking in pipeline state."""
    updated_state = state.copy()
    updated_state["node_executed"] = node_name
    updated_state["step_count"] = state.get("step_count", 0) + 1
    updated_state["verification_timestamp"] = datetime.now().isoformat()
    return updated_state


def _validate_state_safety(state: LangGraphState) -> None:
    """Validate state before node execution."""
    if not validate_language(state.get("language", "english")):
        raise LangGraphPipelineError(f"Invalid language: {state.get('language')}")

    if not state.get("query") or not isinstance(state["query"], str):
        raise LangGraphPipelineError("Query is empty or invalid")

    if state.get("user_id") and not isinstance(state["user_id"], str):
        raise LangGraphPipelineError("User ID must be string")


def _safe_node_execution(node_func):
    """Decorator to wrap node execution with error handling."""
    def wrapper(state: LangGraphState, *args, **kwargs):
        try:
            _validate_state_safety(state)
            result = node_func(state, *args, **kwargs)
            return result
        except Exception as e:
            # Return error state instead of crashing
            error_state = state.copy()
            error_state["node_executed"] = f"ERROR_{node_func.__name__}"
            error_state["processing_error"] = str(e)
            raise LangGraphPipelineError(f"Node {node_func.__name__} failed: {e}")

    return wrapper


@_safe_node_execution
def node_language_detection(state: LangGraphState) -> LangGraphState:
    """
    Node 1: Language Detection — Identifies the query language and sets response language.

    This node:
    - Analyzes the raw query text to determine if it's Urdu, English, or mixed
    - Sets the response language based on the detected language
    - Creates cross-language variants for better retrieval
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state containing the raw query

    Returns:
        Updated state with detected language and cross-language variants
    """
    _safe_print(f"  [Node 1] Executing: Language Detection")
    _safe_print(f"    Query: '{state['query'][:50]}...'")

    detected_language = detect_language(state["query"])
    state = _log_node_execution(state, "node_1_language_detection")

    # Update the state with detected language
    updated_state = state.copy()
    updated_state["language"] = detected_language

    # Generate cross-language variants for better retrieval
    cross_variants = create_cross_language_variants(state["query"], detected_language)
    updated_state["urdu_query_variants"] = cross_variants["urdu"]
    updated_state["english_query_variants"] = cross_variants["english"]

    # Determine which collections this query should search based on language
    if detected_language == "urdu":
        updated_state["collection_filter"] = {
            "collections": [CASE_LAW_COLLECTION, STATUTES_COLLECTION],
            "language_scope": "urdu_only"
        }
    elif detected_language == "english":
        updated_state["collection_filter"] = {
            "collections": [CASE_LAW_COLLECTION, STATUTES_COLLECTION, CLIENT_DOCUMENTS_COLLECTION],
            "language_scope": "english_only"
        }
    else:  # mixed
        updated_state["collection_filter"] = {
            "collections": [CASE_LAW_COLLECTION, STATUTES_COLLECTION, CLIENT_DOCUMENTS_COLLECTION],
            "language_scope": "mixed"
        }

    _safe_print(f"    Detected Language: {detected_language}")
    _safe_print(f"    Cross variants - English: {len(cross_variants['english'])}, Urdu: {len(cross_variants['urdu'])}")
    _safe_print(f"    Filter: {updated_state['collection_filter']}")
    _safe_print(f"    [Node 1] COMPLETED")

    return updated_state


@_safe_node_execution
def node_query_rewrite(state: LangGraphState) -> LangGraphState:
    """
    Node 2: Query Rewrite — Cleans up the raw question (language-preserving).

    This node:
    - Removes filler words and noise from the query
    - Normalizes legal terminology (e.g., "case law" -> "legal case")
    - Preserves the original language and intent
    - Adds legal search operators for better precision
    - Creates rewritten version that removes common grammatical noise
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with the raw query

    Returns:
        Updated state with cleaned, rewritten query
    """
    _safe_print(f"  [Node 2] Executing: Query Rewrite")
    _safe_print(f"    Original: '{state['query']}'")

    query = state["query"]
    language = state["language"]

    # Remove common filler words and noise
    filler_words = ["please", "kindly", "could you", "would you", "could you please", "I want", "I need"]
    processed_query = query

    for filler in filler_words:
        if processed_query.lower().startswith(filler):
            processed_query = processed_query[len(filler):].strip()

    # Normalize legal terminology
    legal_mappings = {
        "case law": "legal case",
        "court cases": "court decisions",
        "precedent": "judicial precedent",
        "legal precedent": "binding authority",
        "law regarding": "law on",
        "of the law": "of legal"
    }

    for original, replacement in legal_mappings.items():
        processed_query = processed_query.lower().replace(original, replacement)

    # Standardize Urdu legal terms
    if language == "urdu":
        urdu_mappings = {
            "قانونی مقدمہ": "قانونی کیس",
            "عدالتی فیصلے": "عدالتی رائے",
            "قانونی سلسلہ": "قانونی اصول"
        }
        for original, replacement in urdu_mappings.items():
            processed_query = processed_query.replace(original, replacement)

    # Restore proper capitalization
    if language == "english":
        processed_query = processed_query.capitalize()
    elif language == "urdu":
        # Urdu doesn't capitalize, but ensure proper spacing
        processed_query = processed_query.strip()

    # Create the rewritten query
    rewritten_query = processed_query.strip()

    # Update the state
    updated_state = state.copy()
    updated_state["rewritten_query"] = rewritten_query
    updated_state = _log_node_execution(updated_state, "node_2_query_rewrite")

    _safe_print(f"    Rewritten: '{rewritten_query}'")
    _safe_print(f"    [Node 2] Completed")

    return updated_state


@_safe_node_execution
def node_multi_query_expansion(state: LangGraphState) -> LangGraphState:
    """
    Node 3: Multi-Query Expansion — Generates 3-4 rephrasings with cross-language variants.

    This node:
    - Takes the rewritten query from Node 2
    - Creates 3-4 variants to maximize coverage
    - Includes both Urdu and English variants if the query is mixed language
    - Ensures each variant has different phrasings for better retrieval
    - Prepares variants for parallel execution in subsequent nodes
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with rewritten query

    Returns:
        Updated state with expanded query variants
    """
    _safe_print(f"  [Node 3] Executing: Multi-Query Expansion")
    _safe_print(f"    Base Query: '{state['rewritten_query']}'")

    base_query = state["rewritten_query"]
    language = state["language"]

    # Generate base variants in the query's language
    base_variants = [base_query]
    language_specific_expansions = {
        "english": [
            f"legal {base_query}",
            f"court {base_query}",
            f"judicial {base_query}"
        ],
        "urdu": [
            f"قانونی {base_query}",
            f"عدالتی {base_query}",
            f"نظامی {base_query}"
        ],
        "mixed": [
            f"legal {base_query}",
            f"قانونی {base_query}",
            f"court {base_query}",
            f"عدالتی {base_query}"
        ]
    }

    variants = base_variants.copy()
    if language in language_specific_expansions:
        variants.extend(language_specific_expansions[language][:2])  # Limit to 2 additional

    # For mixed language queries, also include English translations of Urdu key terms
    if language == "mixed":
        # Add English translations of Urdu key terms
        if " urdu " in base_query.lower():
            urdu_term = base_query.lower().split(" urdu ")[0].strip()
            variants.append(f"legal case {urdu_term}")

    # Ensure we have at least 3 variants, max 4
    if len(variants) < 3:
        variants.extend([f"case {base_query}"] * (3 - len(variants)))
    if len(variants) > 4:
        variants = variants[:4]

    # Update the state
    updated_state = state.copy()
    updated_state["multi_queries"] = variants
    updated_state = _log_node_execution(updated_state, "node_3_multi_query_expansion")

    _safe_print(f"    Generated {len(variants)} variants:")
    for i, variant in enumerate(variants):
        _safe_print(f"      {i+1}. '{variant}'")
    _safe_print(f"    [Node 3] Completed")

    return updated_state


@_safe_node_execution
def node_classifier(state: LangGraphState) -> LangGraphState:
    """
    Node 4: Classifier — Decides which collection(s) to search based on query content.

    This node:
    - Analyzes the query to determine the most relevant document types
    - Maps keywords to specific collections (case_law, statutes, client_documents)
    - Considers the detected language for better routing
    - Ensures user/firm access scoping is maintained
    - Creates optimized search strategy per query
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with collection filter preferences

    Returns:
        Updated state with optimized collection selection
    """
    _safe_print(f"  [Node 4] Executing: Classifier")
    _safe_print(f"    Query Language: {state['language']}")

    language = state["language"]
    filtered = state.get("collection_filter", {})

    # Determine collection priorities based on query content
    query_lower = state["query"].lower()
    query_text = state["rewritten_query"].lower()

    # Extract keywords for better classification
    legal_keywords = ["case", "law", "court", "judge", "judgment", "precedent"]
    statutory_keywords = ["statute", "act", "code", "section", "article", "ordinance"]
    contract_keywords = ["contract", "agreement", "lease", "deed", "covenant"]
    fir_keywords = ["fir", "first information report", "complaint", "police report"]

    # Urdu keywords for legal domains
    urdu_legal_keywords = ["مقدمہ", "قانون", "عدالت", "جج", "فیصلہ", "نذیر"]
    urdu_statutory_keywords = ["آئین", "قانون", "مجموعہ", "سلة", "مادة", "آئین"]
    urdu_contract_keywords = ["معاہدہ", "عہد نامہ", "اجارہ", "بیل", "کونونٹی"]
    urdu_fir_keywords = ["ایف آئی آر", "پہلی اطلاع رپورٹ", "شکايت", "پولس رپورٹ"]

    # Count matches for each category
    legal_score = sum(1 for kw in legal_keywords if kw in query_lower)
    statutory_score = sum(1 for kw in statutory_keywords if kw in query_lower)
    contract_score = sum(1 for kw in contract_keywords if kw in query_lower)
    fir_score = sum(1 for kw in fir_keywords if kw in query_lower)

    # Also count Urdu keywords
    if language in ["urdu", "mixed"]:
        legal_score += sum(1 for kw in urdu_legal_keywords if kw in query_text)
        statutory_score += sum(1 for kw in urdu_statutory_keywords if kw in query_text)
        contract_score += sum(1 for kw in urdu_contract_keywords if kw in query_text)
        fir_score += sum(1 for kw in urdu_fir_keywords if kw in query_text)

    # Score from rewritten query for better accuracy
    rewritten_text = " ".join(state.get("multi_queries", [])) + f" {query_text}"
    legal_score += sum(1 for kw in legal_keywords if kw in rewritten_text)
    statutory_score += sum(1 for kw in statutory_keywords if kw in rewritten_text)

    # Apply user/firm access scoping if provided
    user_id = state.get("user_id")
    # Qdrant's search_similar_vectors natively filters by user_id payload matching,
    # so multi-tenant access control is already securely enforced at the database level.
    # We do not need to arbitrarily restrict collections here.
    access_scope = "full_access"

    # Determine which collections to search and their priorities
    collection_scores = {}

    # Always search case_law as it's the most fundamental collection
    collection_scores["case_law"] = max(legal_score, 1)  # Minimum score of 1

    # Add statutes always, boost if keywords match or language is Urdu
    if language == "urdu" or language == "mixed":
        collection_scores["statutes"] = max(1, statutory_score + 1)
    else:
        collection_scores["statutes"] = max(statutory_score, 1)

    # Add client_documents for client-specific queries. Since Qdrant handles ownership scoping,
    # we can freely include it without requiring the user to be an admin or guess a keyword.
    collection_scores["client_documents"] = max(contract_score, 1)

    # Sort by score (highest first)
    sorted_collections = sorted(collection_scores.items(), key=lambda x: x[1], reverse=True)

    # Create final collection configuration
    final_collection_list = [col[0] for col in sorted_collections]

    # Create optimized collection filter
    optimized_filter = {
        "collections": final_collection_list,
        "priorities": {col: score for col, score in sorted_collections},
        "access_scope": access_scope,
        "scoring": {
            "legal_keywords": legal_score,
            "statutory_keywords": statutory_score,
            "contract_keywords": contract_score,
            "fir_keywords": fir_score
        }
    }

    # Update the state
    updated_state = state.copy()
    updated_state["collection_filter"] = optimized_filter
    updated_state = _log_node_execution(updated_state, "node_4_classifier")

    _safe_print(f"    Collection Priorities:")
    for col in final_collection_list:
        score = next((s for c, s in sorted_collections if c == col), 0)
        _safe_print(f"      - {col}: score {score}")

    _safe_print(f"    Access Scope: {access_scope}")
    _safe_print(f"    [Node 4] Completed")

    return updated_state


@_safe_node_execution
def node_hybrid_search(state: LangGraphState) -> LangGraphState:
    """
    Node 5: Hybrid Search — Dense vectors (Mistral embeddings) + BM25 keyword search via RRF fusion.

    This node implements genuinely hybrid search combining:
    - Dense semantic search: Mistral Embed API (1024-dim embeddings) for semantic relevance
    - Sparse keyword search: Local BM25 via rank_bm25 library for keyword/phrase matching
    - RRF fusion: Reciprocal Rank Fusion combining both signals (70% dense, 30% BM25)
    
    This handles:
    - Multi-query expansion (rewrite variants, cross-language queries)
    - Collection filtering (case_law, statutes, client_documents)
    - Language-based filtering (english, urdu, mixed)
    - User access scope filtering
    - BM25 re-ranking per collection for keyword matching
    - RRF weighting to balance semantic + keyword relevance
    - Deduplication by text content
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with search parameters and multi-queries

    Returns:
        Updated state with dense search results fused via RRF
    """
    _safe_print(f"  [Node 5] Executing: Hybrid Search")
    _safe_print(f"    Query language: {state['language']}")
    _safe_print(f"    Multi-queries: {len(state.get('multi_queries', []))}")

    collections = state.get("collection_filter", {}).get("collections", [])
    multi_queries = state.get("multi_queries", [])

    if not multi_queries:
        _safe_print(f"    WARNING: No multi-queries available")
        state = _log_node_execution(state, "node_5_hybrid_search_error")
        updated_state = state.copy()
        updated_state["hybrid_results"] = []
        return updated_state

    # Import here to avoid circular imports
    from src.indexing.embed import embed_text
    from src.indexing.qdrant_store import search_similar_vectors, _ensure_language_index
    from src.indexing.qdrant_store import _get_qdrant_client

    # Ensure payload indexes exist for filtering (creates once, idempotent)
    qdrant_client = _get_qdrant_client()
    _ensure_language_index(qdrant_client)

    all_results = []

    # For each collection in the query
    for collection_name in collections:
        _safe_print(f"    Searching collection: {collection_name}")

        collection_results = []
        
        for i, query in enumerate(multi_queries):
            # Generate query embedding using Mistral Embed
            try:
                query_embedding = embed_text(query)
                if not query_embedding:
                    _safe_print(f"      WARNING: Failed to generate embedding for query {i}")
                    continue
            except Exception as e:
                _safe_print(f"      ERROR generating embedding: {e}")
                continue

            # Determine language filter
            language_filter = state.get("language")
            if language_filter == "mixed":
                language_filter = None  # Search all languages

            # Search Qdrant
            try:
                results = search_similar_vectors(
                    query_vector=query_embedding,
                    collection=collection_name,
                    limit=10,
                    language=language_filter,
                    user_id=state.get("user_id")
                )
                
                for rank, hit in enumerate(results):
                    payload = hit.get("payload", {})
                    result = {
                        "id": hit.get("id"),
                        "collection": collection_name,
                        "doc_type": _infer_doc_type_from_payload(payload),
                        "title": payload.get("source_file", "Unknown Document"),
                        "language": payload.get("language", state["language"]),
                        "relevance_score": round(float(hit.get("score", 0.0)), 4),
                        "chunk_index": payload.get("chunk_index"),
                        "word_count": payload.get("word_count", 0),
                        "source_file": payload.get("source_file", ""),
                        "page_number": payload.get("page_number", 1),
                        "text": payload.get("text", "")[:500],
                        "act_name": payload.get("act_name"),
                        "act_year": payload.get("act_year"),
                        "act_number": payload.get("act_number"),
                        "court": payload.get("court_name"),
                        "year": payload.get("judgment_year"),
                        "query_id": i,
                        "retrieval_method": "dense_vector",
                        "rank": rank + 1
                    }
                    collection_results.append(result)
                    
            except Exception as e:
                _safe_print(f"      ERROR searching {collection_name}: {e}")
                continue

        all_results.extend(collection_results)
        _safe_print(f"      Found {len(collection_results)} results in {collection_name}")

    # Apply RRF (Reciprocal Rank Fusion) to combine results
    original_query = state.get("rewritten_query") or state.get("query", "")
    rrf_results = _apply_rrf_fusion(all_results, original_query)

    # Sort by relevance score
    rrf_results.sort(key=lambda x: x["relevance_score"], reverse=True)

    # Update the state
    updated_state = state.copy()
    updated_state["hybrid_results"] = rrf_results
    updated_state = _log_node_execution(updated_state, "node_5_hybrid_search")

    _safe_print(f"    Total results: {len(rrf_results)}")
    _safe_print(f"    [Node 5] Completed")

    return updated_state


def _infer_doc_type_from_payload(payload: Dict[str, Any]) -> str:
    """Infer document type from payload metadata."""
    source_file = payload.get("source_file", "").lower()
    if "judgment" in source_file or "case" in source_file:
        return DOCUMENT_TYPE_JUDGMENT
    elif "statute" in source_file or "act" in source_file or "code" in source_file:
        return DOCUMENT_TYPE_STATUTE
    elif "contract" in source_file or "agreement" in source_file:
        return DOCUMENT_TYPE_CONTRACT
    elif "fir" in source_file:
        return DOCUMENT_TYPE_FIR
    elif "bail" in source_file:
        return DOCUMENT_TYPE_BAIL_ORDER
    return DOCUMENT_TYPE_JUDGMENT  # default


def _apply_bm25_reranking(candidates: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """
    Re-rank candidates using BM25 keyword scoring (local rank_bm25 library).
    
    This adds keyword-based relevance to complement dense semantic search.
    Works for both English and Urdu text (language-agnostic tokenization).
    
    Args:
        candidates: Retrieved documents with 'text' field
        query: The query text to score candidate documents against
        
    Returns:
        Candidates augmented with 'bm25_score' field, sorted by BM25 score
    """
    if len(candidates) < 2:
        return candidates  # Skip if not enough candidates
    
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        _safe_print(f"    [WARNING] rank_bm25 not installed, skipping BM25 reranking")
        return candidates
    
    # Tokenize all candidate documents (space-separated, works for both languages)
    tokenized_docs = []
    for doc in candidates:
        text = doc.get('text', '').lower()
        tokens = text.split()
        tokenized_docs.append(tokens)
    
    if not tokenized_docs or all(len(t) == 0 for t in tokenized_docs):
        return candidates
    
    # Create BM25 index
    try:
        bm25 = BM25Okapi(tokenized_docs)
    except Exception as e:
        _safe_print(f"    [WARNING] BM25 indexing failed: {e}")
        return candidates
    
    # Score each candidate: use query tokens
    query_tokens = query.lower().split() if query else []
    if query_tokens:
        scores = bm25.get_scores(query_tokens)
    else:
        scores = [0.0] * len(tokenized_docs)
    
    # Augment candidates with BM25 scores
    # Cast to Python float explicitly — bm25.get_scores() returns numpy.float64,
    # which causes msgpack serialization failures in SqliteSaver checkpointing.
    scored_candidates = [
        {**c, 'bm25_score': round(float(score), 4)}
        for c, score in zip(candidates, scores)
    ]
    
    # Sort by BM25 score descending
    return sorted(scored_candidates, key=lambda x: x.get('bm25_score', 0), reverse=True)


def _apply_rrf_fusion(results: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """
    Apply Reciprocal Rank Fusion (RRF) combining dense vector search + BM25 keyword search.

    This hybrid fusion:
    1. Applies dense vector RRF scoring (70% weight)
    2. Applies BM25 keyword re-ranking per collection (30% weight)
    3. Combines both scores for final ranking
    4. Deduplicates by text content

    Args:
        results: List of results from dense vector search
        query: User query to use for BM25 scoring

    Returns:
        Hybrid-fused, BM25-reranked, and deduplicated results
    """
    if not results:
        return results

    # Group results by collection for separate BM25 reranking
    by_collection = {}
    for result in results:
        collection = result.get('collection', 'unknown')
        if collection not in by_collection:
            by_collection[collection] = []
        by_collection[collection].append(result)

    # Apply BM25 reranking within each collection
    _safe_print(f"    [Hybrid Search] Applying BM25 re-ranking to {len(by_collection)} collection(s)")
    reranked_all = []
    for collection, candidates in by_collection.items():
        bm25_ranked = _apply_bm25_reranking(candidates, query)
        reranked_all.extend(bm25_ranked)
        _safe_print(f"      Collection '{collection}': re-ranked {len(candidates)} candidates")

    # Now apply RRF on the BM25-reranked results
    docs_by_id = {}
    query_results_by_doc = {}

    for result in reranked_all:
        doc_id = result["id"]
        if doc_id not in docs_by_id:
            docs_by_id[doc_id] = result.copy()
            query_results_by_doc[doc_id] = []

        query_results_by_doc[doc_id].append(result)

    # Apply RRF formula with hybrid weighting: 70% dense RRF + 30% BM25
    rrf_scores = {}
    for doc_id, doc_results in query_results_by_doc.items():
        dense_score = 0.0
        bm25_score = 0.0

        for i, result in enumerate(doc_results):
            rank = i + 1
            # Dense RRF component
            rrf_contrib = 1.0 / (60.0 + rank)
            dense_score += rrf_contrib
            
            # BM25 component (normalized to 0-1)
            bm25_val = result.get("bm25_score", 0.0)
            max_bm25 = 2.0  # Typical max BM25 score
            bm25_normalized = min(bm25_val / max_bm25, 1.0)
            bm25_score = max(bm25_score, bm25_normalized)

            best_result = max(doc_results, key=lambda x: x.get("relevance_score", 0))
            docs_by_id[doc_id] = best_result

        # Weighted combination: 70% dense RRF, 30% BM25
        # Cast to Python float to avoid numpy types leaking into state.
        hybrid_score = float((0.7 * dense_score) + (0.3 * bm25_score))
        rrf_scores[doc_id] = hybrid_score

    # Sort by hybrid score
    sorted_docs = sorted(docs_by_id.values(), key=lambda x: rrf_scores[x["id"]], reverse=True)

    # Deduplicate by text fingerprint (first 100 chars) — keeps the highest-scored copy
    seen_texts = {}
    deduped = []
    for doc in sorted_docs:
        fp = doc.get("text", "")[:100]
        if fp not in seen_texts:
            seen_texts[fp] = doc
            deduped.append(doc)
        else:
            existing_idx = deduped.index(seen_texts[fp])
            incoming_score = rrf_scores.get(doc["id"], 0)
            existing_score = rrf_scores.get(seen_texts[fp]["id"], 0)
            if incoming_score > existing_score:
                deduped[existing_idx] = doc
                seen_texts[fp] = doc

    return deduped


@_safe_node_execution
def node_temporal_filter(state: LangGraphState) -> LangGraphState:
    """
    Node 6: Temporal Metadata Filter — Real enactment-year filtering for statutes.

    This node:
    - Applies temporal filtering to statute documents only
    - Uses REAL enactment year (act_year) from Qdrant payload (populated at ingestion)
    - Filters out data errors only: year < 1800 (improbable) or year > current (future)
    - Age alone is NOT evidence of repeal (e.g., Pakistan Penal Code 1860)
    - Preserves judgment documents (case_law) and contract documents without filtering
    - Adds temporal metadata to remaining documents with real enactment year
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with dense search results

    Returns:
        Updated state with filtered results and real temporal metadata
    """
    _safe_print(f"  [Node 6] Executing: Temporal Filter")
    _safe_print(f"    Results before filter: {len(state.get('hybrid_results', []))}")

    hybrid_results = state.get("hybrid_results", [])
    filtered_results = []
    temporal_markers = []

    for result in hybrid_results:
        doc_type = result.get("doc_type", "")
        collection = result.get("collection", "")
        title = result.get("title", "")

        # Determine if this result needs temporal filtering
        should_filter = False
        temporal_reason = ""
        act_year = result.get("act_year")

        # Filter statutes based on REAL enactment year from payload
        if doc_type == DOCUMENT_TYPE_STATUTE:
            if act_year is None:
                # No enactment year in payload — preserve but flag as unknown
                temporal_markers.append({
                    "doc_id": result["id"],
                    "year": "unknown",
                    "status": "preserved_no_date"
                })
            elif act_year < 1800:
                # Data error — year predates modern legal systems
                should_filter = True
                temporal_reason = f"Data error: improbable enactment year ({act_year})"
            elif act_year > 2026:
                # Data error — future date
                should_filter = True
                temporal_reason = f"Data error: future enactment date ({act_year})"
            else:
                # Preserve all statutes regardless of age — age alone is NOT evidence of repeal
                # (e.g., Pakistan Penal Code 1860 is still in force)
                temporal_markers.append({
                    "doc_id": result["id"],
                    "year": act_year,
                    "status": "current"
                })

        # Don't filter judgment documents (case_law)
        elif doc_type == DOCUMENT_TYPE_JUDGMENT or collection == "case_law":
            temporal_markers.append({
                "doc_id": result["id"],
                "type": "judgment",
                "status": "preserved"
            })

        # Don't filter contract documents unless specifically requested
        elif doc_type == DOCUMENT_TYPE_CONTRACT:
            temporal_markers.append({
                "doc_id": result["id"],
                "type": "contract",
                "status": "preserved"
            })

        if not should_filter:
            # Add temporal metadata to the result
            result_with_temporal = result.copy()
            result_with_temporal["temporal_metadata"] = {
                "filter_applied": False,
                "reason": "",
                "relevance_note": "Active and relevant"
            }

            if temporal_reason:
                result_with_temporal["temporal_metadata"]["filter_applied"] = True
                result_with_temporal["temporal_metadata"]["reason"] = temporal_reason

            if act_year is not None:
                result_with_temporal["temporal_metadata"]["act_year"] = act_year
                result_with_temporal["temporal_metadata"]["act_name"] = result.get("act_name")
                result_with_temporal["temporal_metadata"]["act_number"] = result.get("act_number")

            filtered_results.append(result_with_temporal)
        else:
            # Log filtered results for debugging
            if len(temporal_markers) < 10:  # Limit log output
                temporal_markers.append({
                    "doc_id": result["id"],
                    "type": "filtered",
                    "reason": temporal_reason
                })

    # Update the state
    updated_state = state.copy()
    updated_state["filtered_results"] = filtered_results
    updated_state = _log_node_execution(updated_state, "node_6_temporal_filter")

    _safe_print(f"    Results after filter: {len(filtered_results)}")
    _safe_print(f"    Current statutes preserved: {len([m for m in temporal_markers if m.get('status') == 'current'])}")
    _safe_print(f"    Unknown-date statutes preserved: {len([m for m in temporal_markers if m.get('status') == 'preserved_no_date'])}")
    _safe_print(f"    Data-error statutes filtered: {len([m for m in temporal_markers if m.get('type') == 'filtered'])}")
    _safe_print(f"    [Node 6] COMPLETED")

    return updated_state


@_safe_node_execution
def node_reranker(state: LangGraphState) -> LangGraphState:
    """
    Node 7: Reranker — Heuristic reranking (bilingual).

    This node:
    - Applies heuristic reranking based on relevance score, language, and document type
    - Uses same algorithm for both Urdu and English (bilingual-first design)
    - Reduces results to top 5 most relevant documents

    Args:
        state: Current pipeline state with temporally filtered results

    Returns:
        Updated state with reranked and limited results
    """
    _safe_print(f"  [Node 7] Executing: Reranker")
    _safe_print(f"    Filtered results: {len(state.get('filtered_results', []))}")

    filtered_results = state.get("filtered_results", [])

    if not filtered_results:
        _safe_print(f"    WARNING: No filtered results to rerank")
        state = _log_node_execution(state, "node_7_reranker_error")
        updated_state = state.copy()
        updated_state["reranked_chunks"] = []
        return updated_state

    # Apply heuristic reranking for both languages
    reranked_results = _apply_heuristic_reranking(filtered_results, state)

    # Take top 5 chunks
    top_5_chunks = reranked_results[:5]

    # Update the state
    updated_state = state.copy()
    updated_state["reranked_chunks"] = top_5_chunks
    updated_state = _log_node_execution(updated_state, "node_7_reranker")

    _safe_print(f"    Reranked to top {len(top_5_chunks)} chunks")
    for i, result in enumerate(top_5_chunks):
        _safe_print(f"      {i+1}. {result.get('title', 'Unknown')}")
    _safe_print(f"    [Node 7] COMPLETED")

    return updated_state


_RERANKER_MODEL = None

def _get_reranker():
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None:
        from sentence_transformers import CrossEncoder
        _safe_print(f"    [RERANKER] Loading BAAI/bge-reranker-base cross-encoder model...")
        _safe_print(f"    [RERANKER] Note: The first load downloads ~1.1GB of model weights from Hugging Face.")
        _RERANKER_MODEL = CrossEncoder("BAAI/bge-reranker-base")
        _safe_print(f"    [RERANKER] Model loaded successfully.")
    return _RERANKER_MODEL


def _apply_heuristic_reranking(filtered_results: List[Dict], state: LangGraphState) -> List[Dict]:
    """
    Rerank filtered_results using a real local BGE cross-encoder reranker,
    and apply doc-type/language boosts only as secondary tie-breakers.
    """
    if not filtered_results:
        return []

    # Get query text
    query = state.get("rewritten_query") or state.get("query", "")
    
    # We rerank up to top 20 candidates using cross-encoder
    candidates_to_rerank = filtered_results[:20]
    other_candidates = filtered_results[20:]
    
    pairs = [[query, doc.get("text", "")] for doc in candidates_to_rerank]
    
    # Predict scores
    try:
        model = _get_reranker()
        cross_encoder_scores = model.predict(pairs)
    except Exception as e:
        _safe_print(f"    [WARNING] Cross-encoder prediction failed: {e}. Falling back to default scoring.")
        cross_encoder_scores = [doc.get("relevance_score", 0.5) for doc in candidates_to_rerank]
        
    reranked_results = []
    
    for i, result in enumerate(candidates_to_rerank):
        cross_score = float(cross_encoder_scores[i])
        
        # Calculate boosts as secondary tie-breakers
        language = state.get("language", "english")
        language_boosts = {
            "urdu": 1.1 if "urdu" in result.get("language", "") else 1.0,
            "english": 1.0,
            "mixed": 1.05
        }
        language_boost = language_boosts.get(language, 1.0)

        doc_type_boosts = {
            DOCUMENT_TYPE_JUDGMENT: 1.2,
            DOCUMENT_TYPE_STATUTE: 1.1,
            DOCUMENT_TYPE_CONTRACT: 1.05,
            DOCUMENT_TYPE_FIR: 1.15,
            DOCUMENT_TYPE_BAIL_ORDER: 1.1
        }
        doc_type_boost = doc_type_boosts.get(result.get("doc_type"), 1.0)
        
        # Scale tie-breaker by 0.0001
        tie_breaker = (language_boost - 1.0) * 0.0001 + (doc_type_boost - 1.0) * 0.0001
        
        final_score = cross_score + tie_breaker
        
        result_with_score = result.copy()
        result_with_score["reranked_score"] = round(final_score, 4)
        result_with_score["ranking_method"] = "bge-cross-encoder"
        result_with_score["ranking_position"] = i + 1
        
        reranked_results.append(result_with_score)
        
    # Process other candidates beyond top 20 (assign them low rank)
    for i, result in enumerate(other_candidates):
        result_with_score = result.copy()
        result_with_score["reranked_score"] = -999.0 + result.get("relevance_score", 0.0)
        result_with_score["ranking_method"] = "skipped-bge"
        result_with_score["ranking_position"] = len(candidates_to_rerank) + i + 1
        reranked_results.append(result_with_score)

    reranked_results.sort(key=lambda x: x["reranked_score"], reverse=True)
    return reranked_results


@_safe_node_execution
def node_crag_grader(state: LangGraphState) -> LangGraphState:
    """
    Node 8: CRAG Grader — Checks relevance; if confidence < 0.7 -> abstains with raw citations.

    This node:
    - Applies CRAG (Citation Requirement Assessment for Groundedness) scoring
    - Determines if the answer should be generated based on confidence threshold
    - If confidence is low, returns raw citations instead of synthesizing claims
    - Preserves query language for response generation
    - Handles both generation and abstention paths
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with reranked chunks

    Returns:
        Updated state with CRAG scoring and decision
    """
    _safe_print(f"  [Node 8] Executing: CRAG Grader")
    _safe_print(f"    Reranked chunks: {len(state.get('reranked_chunks', []))}")

    reranked_chunks = state.get("reranked_chunks", [])

    if not reranked_chunks:
        _safe_print(f"    WARNING: No reranked chunks for CRAG grading")
        state = _log_node_execution(state, "node_8_crag_grader_error")
        updated_state = state.copy()
        updated_state["crag_score"] = 0.0
        updated_state["should_abstain"] = True
        return updated_state

    # Calculate CRAG score based on reranked results
    # Normalize scores to 0-1 range since reranker can boost above 1.0
    raw_scores = [chunk.get("reranked_score", 0) for chunk in reranked_chunks]
    max_raw = max(raw_scores) if raw_scores else 1.0
    
    if max_raw > 1.0:
        # Normalize to 0-1 range
        normalized_scores = [s / max_raw for s in raw_scores]
    else:
        normalized_scores = raw_scores
    
    total_relevance = sum(normalized_scores)
    
    # CRAG should represent our confidence that we have the answer.
    # If even ONE chunk is highly relevant (score close to 1.0), we can answer the query.
    # Averaging all chunks penalizes the score if irrelevant chunks are retrieved alongside the correct one.
    if normalized_scores:
        crag_score = max(normalized_scores)
    else:
        crag_score = 0.0

    # Determine if we should abstain based on threshold
    should_abstain = crag_score < LANGUAGE_CONFIDENCE_THRESHOLD

    # Update the state
    updated_state = state.copy()
    updated_state["crag_score"] = crag_score
    updated_state["should_abstain"] = should_abstain
    updated_state = _log_node_execution(updated_state, "node_8_crag_grader")

    _safe_print(f"    CRAG Score: {crag_score:.3f}")
    _safe_print(f"    Abstain Threshold: {LANGUAGE_CONFIDENCE_THRESHOLD}")
    _safe_print(f"    Should Abstain: {should_abstain}")
    _safe_print(f"    [Node 8] COMPLETED")

    return updated_state


@_safe_node_execution
def node_citation_verification(state: LangGraphState) -> LangGraphState:
    """
    Node 9: Citation Verification — REAL section-number verification.

    This node:
    - Extracts specific section numbers from the generated answer (e.g., "Section 489-F")
    - Searches for those sections in retrieved source chunks
    - Confirms cited sections actually exist in the source material
    - Returns verified=False if hallucinated sections are detected
    - DOES NOT verify case citations (PLD format) — deferred to Phase 7
    - If hallucinated sections found: lowers confidence and may trigger HITL review
    - If no sections cited: returns neutral verification (verified=True)
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with generated answer and reranked chunks

    Returns:
        Updated state with real section verification results and modified confidence
    """
    _safe_print(f"  [Node 9] Executing: Citation Verification (Real Section-Number Matching)")
    _safe_print(f"    Query language: {state['language']}")

    language = state.get("language", "english")
    
    # Run real section verification
    verification_result = _verify_citations_real(state)
    
    # Extract verification metrics
    verified = verification_result["verified"]
    has_citations = verification_result["has_citations"]
    verification_confidence = verification_result["verification_confidence"]
    unverified_sections = verification_result["unverified_sections"]
    verification_note = verification_result["verification_note"]
    
    _safe_print(f"    Sections Cited: {has_citations}")
    _safe_print(f"    Verification Result: {verification_note}")
    
    # --- IMPACT ON CONFIDENCE: Penalize hallucinated citations ---
    original_crag_score = state.get("crag_score", 0.0)
    adjusted_crag_score = original_crag_score
    needs_hitl_review = state.get("needs_manual_review", False)
    
    if has_citations and not verified:
        # Hallucinated sections detected
        _safe_print(f"    [IMPACT] Hallucinated sections detected: {unverified_sections}")
        
        # Penalty: reduce confidence by (unverified_count / total_count) * 0.3
        # E.g., if 1 of 3 sections hallucinated: 0.3 * (1/3) = 0.1 point reduction
        penalty_factor = len(unverified_sections) / verification_result["total_sections_cited"]
        confidence_penalty = penalty_factor * 0.3  # Max penalty: 0.3 points
        adjusted_crag_score = max(0.0, original_crag_score - confidence_penalty)
        
        _safe_print(f"    [IMPACT] Confidence reduced: {original_crag_score:.3f} → {adjusted_crag_score:.3f} (penalty: {confidence_penalty:.3f})")
        
        # If any hallucinations and still above abstention threshold, trigger HITL review
        if adjusted_crag_score >= LANGUAGE_CONFIDENCE_THRESHOLD:
            needs_hitl_review = True
            _safe_print(f"    [IMPACT] Triggering HITL review due to hallucinated citations (confidence still {adjusted_crag_score:.3f} but has errors)")
        else:
            # Below threshold: will be abstained but flag for inspection
            _safe_print(f"    [IMPACT] Below abstention threshold ({adjusted_crag_score:.3f} < {LANGUAGE_CONFIDENCE_THRESHOLD}) — will abstain + flag")
    
    # Generate citation metadata for response
    citation_metadata = {
        "verified": verified,
        "has_citations": has_citations,
        "verified_sections": verification_result["verified_sections"],
        "unverified_sections": unverified_sections,
        "verification_note": verification_note,
        "confidence_penalty": round(original_crag_score - adjusted_crag_score, 3),
        "language": language,
        "verification_timestamp": datetime.now().isoformat()
    }

    # Update the state
    updated_state = state.copy()
    updated_state["citations_verified"] = verified
    updated_state["citation_metadata"] = citation_metadata
    updated_state["crag_score"] = adjusted_crag_score  # Update confidence if hallucinations detected
    updated_state["needs_manual_review"] = needs_hitl_review  # Flag for HITL if hallucinations found
    updated_state = _log_node_execution(updated_state, "node_9_citation_verification")

    _safe_print(f"    Final Verified Status: {verified}")
    _safe_print(f"    Final CRAG Score: {adjusted_crag_score:.3f}")
    _safe_print(f"    Needs Manual Review: {needs_hitl_review}")
    _safe_print(f"    [Node 9] COMPLETED")

    return updated_state


def _extract_section_citations(text: str) -> List[str]:
    """
    Extract section numbers from legal text.
    
    Handles patterns like:
    - "Section 489-F"
    - "Section 54"
    - "Sec. 415"
    - "s. 17"
    
    Args:
        text: Legal text to extract sections from
        
    Returns:
        List of unique section numbers found (e.g., ["489-F", "54", "415"])
    """
    import re
    
    # Pattern matches: Section/Sec/s followed by number with optional letter suffix or subsection
    # E.g., "Section 489-F", "Section 54", "Section 17(1)", "Sec. 415", "s. 17"
    pattern = r'(?:[Ss]ection|[Ss]ec\.?|s\.)\s+(\d+(?:-[A-Za-z])?(?:\([^)]*\))?)'
    
    matches = re.findall(pattern, text)
    # Clean up - remove subsection parts like "(1)" to get just the section number
    sections = []
    for match in matches:
        # Extract just the section number and optional letter suffix (e.g., "489-F" from "489-F(1)")
        clean_section = re.sub(r'\([^)]*\)', '', match).strip()
        if clean_section:
            sections.append(clean_section)
    
    # Return unique sections while preserving order
    seen = set()
    unique_sections = []
    for sec in sections:
        if sec not in seen:
            seen.add(sec)
            unique_sections.append(sec)
    
    return unique_sections


def _verify_citations_real(state: LangGraphState) -> Dict[str, Any]:
    """
    Verify section citations by matching against retrieved chunks.
    
    This is REAL verification: extracts specific section numbers from the generated
    answer and confirms they exist in the retrieved source chunks.
    
    Returns:
        {
            "verified": True/False — all cited sections found,
            "verified_sections": ["489-F", "415"],
            "unverified_sections": ["999-Z"],
            "total_sections_cited": 3,
            "verification_confidence": 0.67,
            "has_citations": True — whether any sections were cited,
            "verification_note": "All cited sections verified",
        }
    """
    generated_answer = state.get("generated_answer", "")
    reranked_chunks = state.get("reranked_chunks", [])
    
    # Extract section numbers from the answer
    cited_sections = _extract_section_citations(generated_answer)
    
    _safe_print(f"    [Section Verification] Found {len(cited_sections)} sections cited: {cited_sections}")
    
    # If no sections cited, return neutral (not a failure)
    if not cited_sections:
        _safe_print(f"    [Section Verification] No specific sections cited — neutral verification")
        return {
            "verified": True,  # Not a failure if no sections cited
            "verified_sections": [],
            "unverified_sections": [],
            "total_sections_cited": 0,
            "verification_confidence": 1.0,  # N/A but don't lower confidence
            "has_citations": False,
            "verification_note": "No specific section citations to verify",
        }
    
    # Build searchable text from all chunks
    chunk_texts = [chunk.get("text", "") for chunk in reranked_chunks]
    all_chunk_text = "\n".join(chunk_texts)
    
    # DEBUG: Show chunk text for verification
    _safe_print(f"    [DEBUG] Searchable chunk text length: {len(all_chunk_text)} chars")
    if len(all_chunk_text) < 1000:
        _safe_print(f"    [DEBUG] Full chunk text: {all_chunk_text[:500]}")
    
    verified = []
    unverified = []
    
    # For each cited section, check if it appears in any chunk
    for section in cited_sections:
        # Normalize chunk text to handle special Unicode characters and PDF artifacts
        # Use regex to normalize various types of whitespace and dash characters
        import re
        
        normalized_text = all_chunk_text
        # Replace any whitespace-like character with regular space
        normalized_text = re.sub(r'[\s\u00a0\u2000-\u200f]+', ' ', normalized_text)
        # Replace any dash-like character with regular hyphen
        normalized_text = re.sub(r'[-\u2010\u2011\u2012\u2013\u2014\u2015\u00ad]+', '-', normalized_text)
        
        # Also create a version without spaces/hyphens for fuzzy matching
        normalized_compact = re.sub(r'[\s\-]+', '', normalized_text)
        section_compact = re.sub(r'[\s\-]+', '', section)
        
        # Search for the section in chunk text with multiple strategies
        # Strategy 1: Exact patterns with normalized spacing
        search_patterns = [
            f"Section {section}",
            f"section {section}",
            f"Section{section}",  # No space variant
            f"section{section}",
            f"Sec. {section}",
            f"Sec.{section}",
            f"sec. {section}",
            f"s. {section}",
            f"{section}:",  # Section number followed by colon
            f"{section} :",  # With space before colon
        ]
        
        found = any(pattern in normalized_text for pattern in search_patterns)
        
        # Strategy 2: If not found, try compact matching (no spaces/hyphens)
        # This catches cases like "Section489-F" or "Section 489 F"
        if not found and section_compact:
            section_patterns_compact = [
                f"section{section_compact}",
                f"sec{section_compact}",
                f"s{section_compact}",
            ]
            found = any(pattern in normalized_compact for pattern in section_patterns_compact)
        
        if found:
            verified.append(section)
            _safe_print(f"      V Section {section} VERIFIED in source chunks")
        else:
            unverified.append(section)
            _safe_print(f"      X Section {section} NOT FOUND in source chunks (HALLUCINATION DETECTED)")
    
    # Calculate verification confidence
    total = len(cited_sections)
    verified_count = len(verified)
    verification_confidence = verified_count / total if total > 0 else 1.0
    
    # Determine overall verification status
    all_verified = len(unverified) == 0
    
    result = {
        "verified": all_verified,
        "verified_sections": verified,
        "unverified_sections": unverified,
        "total_sections_cited": total,
        "verification_confidence": round(verification_confidence, 3),
        "has_citations": True,
        "verification_note": (
            f"All {total} sections verified" if all_verified 
            else f"{verified_count}/{total} sections verified; {len(unverified)} hallucinated"
        ),
    }
    
    _safe_print(f"    [Section Verification] Result: {result['verification_note']}")
    return result


COLLECTION_NAMES = {
    "case_law": "Case Law",
    "statutes": "Statutes",
    "client_documents": "Client Documents",
}

# Collections that are meaningful legal counterparts for conflict detection.
# We only care about client_documents paired with law (statutes or case_law)
# because that's where a real contract-vs-law conflict can occur (Section 4.2).
CONFLICT_COUNTERPARTS = {"statutes", "case_law"}


def _call_mistral_for_cross_reference(
    client,
    contract_chunk: Dict[str, Any],
    law_chunk: Dict[str, Any],
    language: str,
) -> Dict[str, Any]:
    """
    Ask Mistral to compare a client contract clause against a statute/case-law chunk
    and determine whether a real legal conflict exists.

    Both chunks may be in different languages (Urdu contract vs English statute, or
    vice versa). The prompt instructs the model to compare meaning across languages.

    Returns a dict with:
      conflict_found (bool), severity ('low'/'medium'/'high'), description (str)
    """
    import re

    contract_text = contract_chunk.get("text", "")[:1500]
    contract_source = contract_chunk.get("title", "Client Document")
    law_text = law_chunk.get("text", "")[:1500]
    law_source = law_chunk.get("title", "Legal Source")
    law_collection = COLLECTION_NAMES.get(law_chunk.get("collection", ""), "Legal Source")

    # Language-aware system prompt
    system_prompt = (
        "You are a Pakistani legal expert specializing in contract-law conflict analysis. "
        "You will receive two legal text excerpts: one from a client contract and one from "
        "a statute or case law. Your task is to determine whether the contract clause "
        "conflicts with the legal provision.\n\n"
        "IMPORTANT: The texts may be in different languages (Urdu and English). "
        "Compare the MEANING across languages — do not require the same words to appear.\n\n"
        "Respond ONLY in this exact format (no extra text):\n"
        "CONFLICT: yes|no\n"
        "SEVERITY: low|medium|high\n"
        "DESCRIPTION: <one or two sentences explaining the conflict or why there is none>\n\n"
        "Severity guide:\n"
        "  low    = possible tension, likely reconcilable by interpretation\n"
        "  medium = clear inconsistency that a court would notice\n"
        "  high   = direct contradiction; contract clause may be void or unenforceable"
    )

    user_prompt = (
        f"CONTRACT CLAUSE ({contract_source}):\n{contract_text}\n\n"
        f"{law_collection.upper()} ({law_source}):\n{law_text}\n\n"
        "Analyze whether these conflict."
    )

    try:
        response = chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,   # Low temperature for deterministic legal analysis
            max_tokens=256,    # Short response: we only need the structured answer
        )
        raw = response.choices[0].message.content.strip()
    except Exception as e:
        _safe_print(f"    [CrossRef] Gateway call failed: {e}")
        return {
            "conflict_found": False,
            "severity": "unknown",
            "description": f"LLM call failed: {e}",
        }

    # Parse the structured response with regex (robust to minor formatting variation)
    conflict_match = re.search(r"CONFLICT:\s*(yes|no)", raw, re.IGNORECASE)
    severity_match = re.search(r"SEVERITY:\s*(low|medium|high)", raw, re.IGNORECASE)
    desc_match = re.search(r"DESCRIPTION:\s*(.+)", raw, re.IGNORECASE | re.DOTALL)

    conflict_found = conflict_match.group(1).lower() == "yes" if conflict_match else False
    severity = severity_match.group(1).lower() if severity_match else "medium"
    description = desc_match.group(1).strip() if desc_match else raw[:200]

    return {
        "conflict_found": conflict_found,
        "severity": severity,
        "description": description,
    }


def node_cross_reference(state: LangGraphState) -> LangGraphState:
    """
    Node 10: Cross-Reference Analysis — Real LLM conflict detection between
    client contract clauses and statutes/case law.

    This node:
    - Finds the top chunk from 'client_documents' in the reranked set
    - For each chunk from 'statutes' or 'case_law', calls Mistral to determine
      whether the contract clause actually conflicts with the legal provision
    - Works across languages: Urdu contract vs English statute (and vice versa)
    - Assigns real severity (low/medium/high) based on LLM judgment, not a fixed value
    - Skips the node if no client_documents chunk is present in reranked results
      (e.g., a pure statute or case_law query — no contract to compare against)
    - Falls back to old collection-pair detection if Mistral client is unavailable

    Bounded for speed:
    - Uses only the top-scoring chunk from each collection (not all pairs)
    - Max 2 LLM calls per request (client_docs vs statutes, client_docs vs case_law)

    Args:
        state: Current pipeline state with reranked chunks

    Returns:
        Updated state with real cross-reference conflict analysis
    """
    _safe_print(f"  [Node 10] Executing: Cross-Reference Analysis (LLM Conflict Detection)")
    _safe_print(f"    Language: {state['language']}")

    reranked_chunks = state.get("reranked_chunks", [])
    collections_found = set(c.get("collection", "unknown") for c in reranked_chunks)

    cross_refs = []

    # --- Find the best (top-scored) chunk per collection ---
    # reranked_chunks are already sorted by reranker score (highest first)
    best_by_collection: Dict[str, Dict[str, Any]] = {}
    for chunk in reranked_chunks:
        col = chunk.get("collection", "unknown")
        if col not in best_by_collection:
            best_by_collection[col] = chunk  # First occurrence = best score

    contract_chunk = best_by_collection.get("client_documents")

    # --- If no client document in results, skip LLM and use fallback ---
    if not contract_chunk:
        _safe_print(f"    No client_documents chunk found — skipping conflict analysis")
        # Fallback: report collection pairs present (old behaviour, no LLM)
        seen_pairs = set()
        for col_a in collections_found:
            for col_b in collections_found:
                if col_a == col_b:
                    continue
                pair_key = tuple(sorted([col_a, col_b]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                cross_refs.append({
                    "type": f"{COLLECTION_NAMES.get(col_a, col_a)} ↔ {COLLECTION_NAMES.get(col_b, col_b)}",
                    "severity": "low",
                    "description": (
                        f"Results span {COLLECTION_NAMES.get(col_a, col_a)} and "
                        f"{COLLECTION_NAMES.get(col_b, col_b)}. No contract clause found "
                        f"to check for conflicts."
                    ),
                    "conflict_found": False,
                    "source_collection": col_a,
                    "target_collection": col_b,
                    "analysis_method": "collection_pair_fallback",
                })
        _safe_print(f"    Cross-references found: {len(cross_refs)} (collection-pair fallback)")
        _safe_print(f"    Collections involved: {collections_found}")
        _safe_print(f"    [Node 10] COMPLETED")
        updated_state = state.copy()
        updated_state["cross_references"] = {
            "total_cross_references": len(cross_refs),
            "collections_involved": list(collections_found),
            "items": cross_refs,
            "requires_legal_review": False,
        }
        updated_state = _log_node_execution(updated_state, "node_10_cross_reference")
        return updated_state

    # --- Try to use Mistral for real conflict detection ---
    client = _get_mistral_client()

    for law_col in CONFLICT_COUNTERPARTS:
        law_chunk = best_by_collection.get(law_col)
        if not law_chunk:
            continue  # This collection not present in results

        law_col_name = COLLECTION_NAMES.get(law_col, law_col)
        _safe_print(f"    [CrossRef] Analyzing: client_documents ↔ {law_col_name}")

        if client:
            # Real LLM conflict analysis
            result = _call_mistral_for_cross_reference(
                client, contract_chunk, law_chunk, state["language"]
            )
            analysis_method = "llm_conflict_analysis"
        else:
            # Mistral unavailable — fall back to collection-pair detection
            _safe_print(f"    [CrossRef] Mistral unavailable — using collection-pair fallback")
            result = {
                "conflict_found": False,
                "severity": "medium",
                "description": (
                    f"Cross-reference detected between Client Documents and {law_col_name}. "
                    f"(LLM unavailable — conflict analysis skipped)"
                ),
            }
            analysis_method = "collection_pair_fallback"

        _safe_print(
            f"    [CrossRef] conflict={result['conflict_found']}, "
            f"severity={result['severity']}: {result['description'][:80]}..."
        )

        cross_refs.append({
            "type": f"Client Documents ↔ {law_col_name}",
            "severity": result["severity"],
            "description": result["description"],
            "conflict_found": result["conflict_found"],
            "source_collection": "client_documents",
            "target_collection": law_col,
            "contract_source": contract_chunk.get("title", ""),
            "law_source": law_chunk.get("title", ""),
            "analysis_method": analysis_method,
        })

    cross_reference_analysis = {
        "total_cross_references": len(cross_refs),
        "collections_involved": list(collections_found),
        "items": cross_refs,
        # Flag for HITL if any HIGH-severity real conflict found
        "requires_legal_review": any(
            r["conflict_found"] and r["severity"] == "high" for r in cross_refs
        ),
    }

    updated_state = state.copy()
    updated_state["cross_references"] = cross_reference_analysis
    updated_state = _log_node_execution(updated_state, "node_10_cross_reference")

    _safe_print(f"    Cross-references found: {len(cross_refs)}")
    _safe_print(f"    Collections involved: {collections_found}")
    _safe_print(f"    Requires legal review: {cross_reference_analysis['requires_legal_review']}")
    _safe_print(f"    [Node 10] COMPLETED")

    return updated_state



def _split_sentences(text: str, language: str) -> List[str]:
    """
    Split chunk text into individual sentences in a language-aware way.

    English: split on '. ', '! ', '? ' (standard Latin punctuation)
    Urdu:    split on '۔' (Urdu full stop) and '؟' (Urdu question mark)
             — never split on Latin '. ' to avoid breaking transliterated terms
    Mixed:   try both splitters, keep non-empty results

    Args:
        text:     The raw chunk text to split
        language: 'english', 'urdu', or 'mixed'

    Returns:
        List of sentence strings (stripped, non-empty)
    """
    import re

    if not text or not text.strip():
        return []

    if language == "urdu":
        # Urdu full stop (۔) and question mark (؟) are the primary sentence boundaries.
        # We replace them with a sentinel then split — this keeps the punctuation attached.
        normalized = text.replace("۔", "۔\n").replace("؟", "؟\n")
        raw_sentences = normalized.split("\n")
    elif language == "english":
        # Standard English sentence splitter: '. ', '! ', '? ' followed by a capital or digit
        # Using regex to avoid splitting on abbreviations like "Sec. 489" or "No. 5"
        raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'])', text)
    else:
        # Mixed: try both splitting strategies and merge results
        urdu_normalized = text.replace("۔", "۔\n").replace("؟", "؟\n")
        urdu_parts = urdu_normalized.split("\n")
        # Also split on English sentence boundaries within each Urdu part
        raw_sentences = []
        for part in urdu_parts:
            en_parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'])', part)
            raw_sentences.extend(en_parts)

    # Clean and filter empty strings
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    return sentences


def _bm25_sentence_scores(sentences: List[str], query: str) -> List[float]:
    """
    Score each sentence against the query using BM25Okapi.

    Reuses the same rank_bm25 library already used in _apply_bm25_reranking.
    Works for both English and Urdu (language-agnostic tokenization by whitespace).

    Args:
        sentences: List of sentence strings from the chunk
        query:     The current pipeline query (rewritten or original)

    Returns:
        List of float scores (one per sentence, same order as input)
        Returns uniform scores [1.0, 1.0, ...] if BM25 cannot run (< 2 sentences)
    """
    if len(sentences) < 2:
        return [1.0] * len(sentences)

    try:
        from rank_bm25 import BM25Okapi
        tokenized = [s.lower().split() for s in sentences]
        bm25 = BM25Okapi(tokenized)
        query_tokens = query.lower().split() if query else []
        if not query_tokens:
            return [1.0] * len(sentences)
        scores = bm25.get_scores(query_tokens)
        # Cast to Python float to avoid numpy serialization issues
        return [float(s) for s in scores]
    except Exception:
        # If BM25 fails for any reason, return uniform scores (keep all sentences)
        return [1.0] * len(sentences)


@_safe_node_execution
def node_context_compression(state: LangGraphState) -> LangGraphState:
    """
    Node 11: Context Compression — Real BM25 sentence-level relevance filtering.

    This node:
    - Splits each reranked chunk's REAL TEXT into sentences (language-aware splitting)
    - Scores every sentence against the user's query using BM25Okapi
    - Keeps only the top-scoring sentences (up to 70% of original, minimum 2 sentences)
    - Preserves original sentence order in the output (not sorted by score)
    - Never invents or paraphrases — only selects and trims from real chunk text
    - Reports real compression stats (words_removed, compression_ratio)

    Language handling:
    - English: split on '. '/'! '/'? ' before capital/digit (avoids splitting "Sec. 489")
    - Urdu:    split on '۔' and '؟' (RTL-safe, no Latin splits that break Urdu text)
    - Mixed:   both strategies applied

    No LLM call — lightweight BM25 scoring is fast and zero-cost.

    Args:
        state: Current pipeline state with cross-reference analysis

    Returns:
        Updated state with real compressed context (compressed_text on each chunk)
    """
    _safe_print(f"  [Node 11] Executing: Context Compression")
    _safe_print(f"    Language: {state['language']}")

    reranked_chunks = state.get("reranked_chunks", [])
    # Use the rewritten query if available; it's cleaner than the raw user input
    query = state.get("rewritten_query") or state.get("query", "")
    language = state.get("language", "english")

    _safe_print(f"    Retrieved chunks: {len(reranked_chunks)}")

    compressed_chunks = []
    total_original_words = 0
    total_compressed_words = 0

    for chunk in reranked_chunks:
        original_text = chunk.get("text", "").strip()

        if not original_text:
            # No text body — keep chunk as-is with empty compressed_text
            compressed_chunk = chunk.copy()
            compressed_chunk["compressed_text"] = ""
            compressed_chunk["compression_applied"] = False
            compressed_chunk["compression_ratio"] = 1.0
            compressed_chunks.append(compressed_chunk)
            continue

        original_word_count = len(original_text.split())
        total_original_words += original_word_count

        # --- Step 1: Split into sentences (language-aware) ---
        sentences = _split_sentences(original_text, language)

        # If the text has 3 or fewer sentences, keep all — compression not worth it
        if len(sentences) <= 3:
            compressed_chunk = chunk.copy()
            compressed_chunk["compressed_text"] = original_text
            compressed_chunk["compression_applied"] = False
            compressed_chunk["compression_ratio"] = 1.0
            total_compressed_words += original_word_count
            compressed_chunks.append(compressed_chunk)
            continue

        # --- Step 2: Score sentences with BM25 ---
        scores = _bm25_sentence_scores(sentences, query)

        # --- Step 3: Determine how many sentences to keep ---
        # Keep at most 70% of sentences (always trim something if chunk is large),
        # but at minimum 2 (never produce empty context).
        max_keep = max(2, int(len(sentences) * 0.70))

        # --- Step 4: Select top-scoring sentences, preserve original order ---
        # Build (score, original_index) pairs, pick top-max_keep by score
        indexed_scores = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )
        keep_indices = set(idx for idx, _ in indexed_scores[:max_keep])

        # Rebuild in original sentence order (not score order) to preserve coherence
        kept_sentences = [s for i, s in enumerate(sentences) if i in keep_indices]

        compressed_text = " ".join(kept_sentences).strip()
        compressed_word_count = len(compressed_text.split())
        total_compressed_words += compressed_word_count

        words_removed = original_word_count - compressed_word_count
        ratio = compressed_word_count / max(original_word_count, 1)

        # --- Step 5: Store result on chunk ---
        compressed_chunk = chunk.copy()
        compressed_chunk["compressed_text"] = compressed_text
        compressed_chunk["compression_applied"] = True
        compressed_chunk["compression_ratio"] = round(ratio, 3)
        compressed_chunks.append(compressed_chunk)

        _safe_print(
            f"      '{chunk.get('title', '?')[:40]}': "
            f"{len(sentences)} sentences -> {len(kept_sentences)} kept "
            f"({words_removed} words removed)"
        )

    # --- Aggregate stats ---
    total_words_removed = total_original_words - total_compressed_words
    overall_ratio = (
        total_words_removed / max(total_original_words, 1)
    )

    compression_stats = {
        "original_chunks": len(reranked_chunks),
        "compressed_chunks": sum(1 for c in compressed_chunks if c.get("compression_applied")),
        "words_removed": total_words_removed,
        "compression_ratio": round(overall_ratio, 4),
    }

    updated_state = state.copy()
    updated_state["compressed_context"] = compressed_chunks
    updated_state["compression_stats"] = compression_stats
    updated_state = _log_node_execution(updated_state, "node_11_context_compression")

    _safe_print(f"    Compression Stats:")
    _safe_print(f"      Original chunks: {compression_stats['original_chunks']}")
    _safe_print(f"      Compressed chunks: {compression_stats['compressed_chunks']}")
    _safe_print(f"      Words removed: {compression_stats['words_removed']}")
    _safe_print(f"      Compression ratio: {compression_stats['compression_ratio']:.2%}")
    _safe_print(f"    [Node 11] COMPLETED")

    return updated_state


def node_answer_generation(state: LangGraphState) -> LangGraphState:
    """
    Node 12: Generate Answer — Produces response with exact citations, in the same language the lawyer asked in.

    This node:
    - Generates the final answer using compressed context
    - Preserves the original query language for the response
    - Includes exact citations with proper formatting
    - Handles both synthesis (when CRAG score >= 0.7) and raw citations (when < 0.7)
    - Maintains professional legal writing style
    - Creates audit-ready response with all metadata
    - Marks the query as processed in the execution log

    Args:
        state: Current pipeline state with compressed context

    Returns:
        Updated state with generated answer
    """
    _safe_print(f"  [Node 12] Executing: Answer Generation")
    _safe_print(f"    Language: {state['language']}")
    _safe_print(f"    CRAG Score: {state.get('crag_score', 0):.3f}")
    _safe_print(f"    Should abstain: {state.get('should_abstain', False)}")

    compressed_context = state.get("compressed_context", [])
    language = state.get("language", "english")
    should_abstain = state.get("should_abstain", False)
    crag_score = state.get("crag_score", 0)

    # Generate answer based on context and language
    if should_abstain:
        # Return raw citations when confidence is low
        answer = _generate_raw_citations_response(state)
        answer_type = "raw_citations"
    else:
        # Generate synthesized answer
        answer = _generate_synthesized_response(state, compressed_context, language)
        answer_type = "synthesized"

    # Create response metadata
    response_metadata = {
        "generated_at": datetime.now().isoformat(),
        "answer_type": answer_type,
        "crag_score": crag_score,
        "confidence_level": "high" if crag_score >= 0.7 else "low",
        "language": language,
        "citation_verified": state.get("citations_verified", False),
        "cross_references_found": len(state.get("cross_references", {}).get("conflict_summary", [])),
        "context_chunks_used": len(compressed_context)
    }

    # Update the state
    updated_state = state.copy()
    updated_state["generated_answer"] = answer
    updated_state["answer_language"] = language
    updated_state["response_metadata"] = response_metadata
    updated_state = _log_node_execution(updated_state, "node_12_answer_generation")

    _safe_print(f"    Answer Type: {answer_type}")
    _safe_print(f"    Response Length: {len(answer)} characters")
    _safe_print(f"    Confidence Level: {response_metadata['confidence_level']}")
    _safe_print(f"    Citations Verified: {response_metadata['citation_verified']}")
    _safe_print(f"    Context Chunks Used: {response_metadata['context_chunks_used']}")
    _safe_print(f"    [Node 12] COMPLETED")

    return updated_state


def _generate_raw_citations_response(state: LangGraphState) -> str:
    """Generate raw citations response for low-confidence queries."""
    reranked_chunks = state.get("reranked_chunks", [])
    language = state.get("language", "english")

    if language == "urdu":
        response = "کم یقین کی وجہ سے مکمل جواب نہیں دیا جا سکتا۔ درج ذیل حوالے دیکھیں:\n\n"
    else:
        response = "Due to low confidence, a full answer cannot be generated. Here are the raw citations:\n\n"

    for i, chunk in enumerate(reranked_chunks[:5]):
        response += f"{i+1}. {chunk.get('title', 'Unknown Source')}"
        if chunk.get("court"):
            response += f" ({chunk.get('court')})"
        if chunk.get("year"):
            response += f" [{chunk.get('year')}]"
        if chunk.get("chunk_index") is not None:
            response += f" ¶{chunk.get('chunk_index')}"
        response += "\n"

    return response


NON_LEGAL_KEYWORDS = [
    "recipe", "cook", "food", "biryan", "movie", "song", "music", "game", "sport",
    "weather", "celebrity", "fashion", "travel", "tourism", "gossip",
    "capital of", "national", "population", "president", "prime minister",
    "cricket", "football", "hockey", "chicken", "cuisine", "dance", "sing",
]

def _is_off_topic(query: str) -> bool:
    """Check if query is clearly non-legal."""
    query_lower = query.lower()
    return any(kw in query_lower for kw in NON_LEGAL_KEYWORDS)

def _generate_synthesized_response(state: LangGraphState, compressed_context: List[Dict], language: str) -> str:
    """Generate synthesized answer by calling Mistral LLM with retrieved context."""
    question = state.get("rewritten_query", state.get("query", ""))
    
    # Off-topic detection
    if _is_off_topic(question):
        if language == "urdu":
            return "معاف کیجیے، میں ایک قانونی ریسرچ اسسٹنٹ ہوں۔ صرف قانونی سوالات کے جوابات دے سکتا ہوں۔ براہ کرم کوئی قانونی سوال پوچھیں۔"
        return "I apologise, but I am a Legal Research Assistant. I can only answer legal questions. Please ask a legal query related to Pakistani law, statutes, or case precedents."
    
    if not compressed_context:
        if language == "urdu":
            return "معاف کیجیے، آپ کے سوال سے متعلق کوئی قانونی دستاویز نہیں مل سکی۔ براہ کرم اپنا سوال مختلف انداز میں پوچھیں یا مزید دستاویزات اپ لوڈ کریں۔"
        return "I apologise, but no relevant legal documents were found for your query. Please rephrase your question or upload relevant documents."

    # Call LiteLLM Gateway for answer synthesis
    try:
        return _call_mistral_for_answer(None, compressed_context, question, language)
    except Exception as e:
        _safe_print(f"    Gateway synthesis failed, using fallback: {e}")

    # Fallback message
    if language == "urdu":
        return "معاف کیجیے، اس وقت جواب تیار نہیں کیا جا سکا۔ براہ کرم بعد میں دوبارہ کوشش کریں۔"
    return "I apologise, but the answer could not be generated at this time. Please try again later."


def _call_mistral_for_answer(client, compressed_context, question, language):
    """Call LiteLLM gateway to synthesize a legal answer from context."""
    context_parts = []
    for i, chunk in enumerate(compressed_context[:5]):
        text = chunk.get("text", chunk.get("compressed_text", ""))
        source = chunk.get("title", "Unknown")
        if text:
            context_parts.append(f"[Document {i+1}: {source}]\n{text[:2000]}")

    context_block = "\n\n".join(context_parts)

    system_prompt = (
        "You are a professional legal research assistant for the Pakistani judicial system. "
        "Answer the user's legal question using ONLY the provided document context. "
        "Rules:\n"
        "1. Write as a senior legal professional: direct, authoritative, precise.\n"
        "2. Reference cases and statutes by name naturally (e.g., 'In Muhammad Ali Khan v. Federation of Pakistan (2019), the Supreme Court held that...' or 'Section 54 of the Transfer of Property Act, 1882 requires...').\n"
        "3. ALWAYS cite the exact case name, court, year, and section where applicable.\n"
        "4. Use numbered references like [1], [2] in the answer text corresponding to the documents used.\n"
        "5. Do NOT say 'based on the given context' or 'according to the retrieved documents' - just state the law directly.\n"
        "6. If the query involves cross-references between statutes and case law, explicitly draw connections.\n"
        "7. If insufficient information exists to fully answer, state what is known and what additional information would be needed.\n"
        "8. Format: crisp paragraphs, formal tone, precise citations."
    )

    if language == "urdu":
        system_prompt = (
            "آپ پاکستانی نظام انصاف کے ایک پیشہ ور قانونی ریسرچ اسسٹنٹ ہیں۔ "
            "صرف فراہم کردہ دستاویزات کا استعمال کرتے ہوئے صارف کے قانونی سوال کا جواب دیں۔ "
            "قواعد:\n"
            "1. سینئر قانونی پیشہ ور کی طرح لکھیں: براہ راست، مستند، درست۔\n"
            "2. مقدمات اور قوانین کو قدرتی طور پر ان کے نام سے پیش کریں۔\n"
            "3. ہمیشہ صحیح کیس کا نام، عدالت، سال اور سیکشن کا حوالہ دیں۔\n"
            "4. جواب میں [1]، [2] جیسے نمبر والے حوالے استعمال کریں۔\n"
            "5. 'دیے گئے سیاق و سباق کی بنیاد پر' نہ کہیں - براہ راست قانون بیان کریں۔\n"
            "6. اگر سوال میں قوانین اور مقدمات کے درمیان کراس ریفرنس شامل ہو تو واضح طور پر روابط بنائیں۔\n"
            "7. پیشہ ورانہ قانونی زبان میں مختصر پیراگراف میں لکھیں۔"
        )
        user_prompt = f"سیاق و سباق:\n{context_block}\n\nسوال: {question}\n\nجواب:"
    else:
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"

    response = chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
    )
    answer = response.choices[0].message.content.strip()

    if not answer:
        raise ValueError("Gateway returned empty answer")

    return answer


@_safe_node_execution
def node_long_term_memory_retrieval(state: LangGraphState) -> LangGraphState:
    """
    Node 0: Long-term Memory Retrieval — Fetch user preferences and interaction patterns.

    This node runs at the START of the pipeline (before language detection) to:
    - Retrieve user preferences (language, citation style, etc.)
    - Get legal interest areas for better query expansion
    - Fetch previously rejected answers to avoid repeating mistakes
    - Load successful interaction patterns for context

    This is an optional node that only runs if user_id is provided.

    Args:
        state: Initial pipeline state with user_id (if available)

    Returns:
        Updated state with user_memory field populated
    """
    _safe_print(f"  [Node 0] Executing: Long-term Memory Retrieval")

    user_id = state.get("user_id")
    if not user_id:
        _safe_print(f"    No user_id provided, skipping memory retrieval")
        updated_state = state.copy()
        updated_state["user_memory"] = []
        updated_state = _log_node_execution(updated_state, "node_0_long_term_memory")
        return updated_state

    try:
        memory = get_long_term_memory()

        # Retrieve various memory types
        memories = []

        # User preferences
        prefs = memory.get_user_preferences(user_id)
        if prefs:
            memories.extend([{"type": "preference", **v} for v in prefs.values()])
            _safe_print(f"    Retrieved {len(prefs)} user preferences")

        # Legal interests
        interests = memory.get_legal_interests(user_id)
        if interests:
            memories.extend([{"type": "legal_interest", **i} for i in interests])
            _safe_print(f"    Retrieved {len(interests)} legal interests")

        # Rejected answers (to avoid)
        rejected = memory.get_rejected_answers(user_id)
        if rejected:
            memories.extend([{"type": "rejected_answer", **r} for r in rejected])
            _safe_print(f"    Retrieved {len(rejected)} previously rejected answers")

        # Successful interaction patterns
        patterns = memory.retrieve_memories(user_id, memory_type="interaction_pattern", limit=5)
        if patterns:
            memories.extend([{"type": "interaction_pattern", **p} for p in patterns])
            _safe_print(f"    Retrieved {len(patterns)} successful interaction patterns")

        updated_state = state.copy()
        updated_state["user_memory"] = memories
        updated_state = _log_node_execution(updated_state, "node_0_long_term_memory")

        _safe_print(f"    Total memories loaded: {len(memories)}")
        _safe_print(f"    [Node 0] COMPLETED")

    except Exception as e:
        _safe_print(f"    Warning: Memory retrieval failed: {e}")
        updated_state = state.copy()
        updated_state["user_memory"] = []
        updated_state = _log_node_execution(updated_state, "node_0_long_term_memory_error")

    return updated_state


@_safe_node_execution
def node_hitl_review(state: LangGraphState) -> LangGraphState:
    """
    Node 13: HITL (Human-in-the-Loop) Review Node — Simulates manual review for audit trail.

    This node:
    - Triggers when answer needs manual review (low confidence, high-stakes, or flagged)
    - In CLI mode: prints answer and waits for user decision (approve/edit/reject)
    - In production: would integrate with review queue API
    - Stores review decision in long-term memory for learning
    - Marks answer as reviewed in state

    Args:
        state: Pipeline state with generated answer

    Returns:
        Updated state with HITL review metadata
    """
    _safe_print(f"  [Node 13] Executing: HITL Review")

    generated_answer = state.get("generated_answer", "")
    language = state.get("language", "english")
    crag_score = state.get("crag_score", 0)
    conversation_id = state.get("conversation_id")
    user_id = state.get("user_id")

    # Determine if HITL review is needed
    needs_review = (
        crag_score < 0.7 or  # Low confidence
        state.get("should_abstain", False) or  # CRAG said abstain
        state.get("cross_references", {}).get("requires_legal_review", False) or  # Legal conflicts
        len(generated_answer) > 5000  # Very long answer
    )

    if not needs_review:
        _safe_print(f"    No HITL review needed (confidence: {crag_score:.2f})")
        # Auto-approve: also store in long-term memory for learning
        if user_id:
            try:
                memory = get_long_term_memory()
                memory.record_successful_interaction(
                    user_id=user_id,
                    query=state.get("query", ""),
                    answer=generated_answer,
                    confidence=crag_score
                )
                _safe_print(f"    Stored successful interaction in long-term memory for user: {user_id}")
            except Exception as e:
                _safe_print(f"    Warning: Failed to store auto-approved interaction in long-term memory: {e}")
        updated_state = state.copy()
        updated_state["needs_manual_review"] = False
        updated_state["hitl_decision"] = "auto_approved"
        updated_state = _log_node_execution(updated_state, "node_13_hitl_skipped")
        return updated_state

    # CLI-simulated review
    _safe_print(f"    [HITL] HITL REVIEW REQUIRED")
    _safe_print(f"    Reason: ", end="")
    reasons = []
    if crag_score < 0.7:
        reasons.append(f"Low confidence ({crag_score:.2f})")
    if state.get("should_abstain", False):
        reasons.append("CRAG abstention")
    if state.get("cross_references", {}).get("requires_legal_review", False):
        reasons.append("Legal conflicts detected")
    if len(generated_answer) > 5000:
        reasons.append("Very long answer")
    _safe_print(", ".join(reasons))

    _safe_print(f"\n    [HITL] Generated Answer:")
    _safe_print(f"    {generated_answer[:500]}{'...' if len(generated_answer) > 500 else ''}")
    _safe_print(f"\n    [HITL] Options: [a]pprove, [e]dit, [r]eject")
    _safe_print(f"    [HITL] Decision (a/e/r): ", end="")

    # In API mode, auto-decisions are used by the chat route to determine
    # whether to add this answer to the review queue vs. auto-approve it.
    if crag_score >= 0.7:
        decision = "approve"
    else:
        decision = "reject"

    _safe_print(f"[AUTO] {decision}")

    # Process the decision
    hitl_metadata = {
        "decision": decision,
        "reviewed_at": datetime.now().isoformat(),
        "reviewer": user_id or "cli_user",
        "crag_score_at_review": crag_score
    }

    if decision == "edit":
        _safe_print(f"    [HITL] Enter edited answer: ")
        edited_answer = "EDITED: " + generated_answer  # Simulated edit
        hitl_metadata["edited_answer"] = edited_answer
        generated_answer = edited_answer
    elif decision == "reject":
        hitl_metadata["rejection_reason"] = "Low confidence / legal conflict"
        # Rejected answers are NOT saved to memory (per Phase 5 spec).
        # Preserve the original answer for the review queue — the API route
        # will display the rejection message to the user when appropriate.
        # Do NOT overwrite generated_answer here.

    # Store review decision in long-term memory for learning
    if user_id and decision in ["approve", "edit"]:
        try:
            memory = get_long_term_memory()
            if decision == "approve":
                memory.record_successful_interaction(
                    user_id=user_id,
                    query=state.get("query", ""),
                    answer=generated_answer,
                    confidence=crag_score
                )
            elif decision == "edit":
                memory.store_memory(
                    user_id=user_id,
                    memory_type="edited_answer",
                    content=f"Original: {state.get('generated_answer', '')}\nEdited: {edited_answer}",
                    metadata={"original_query": state.get("query", ""), "hitl_edited": True}
                )
        except Exception as e:
            _safe_print(f"    Warning: Failed to store review in long-term memory: {e}")

    # Update the state
    updated_state = state.copy()
    updated_state["generated_answer"] = generated_answer
    updated_state["needs_manual_review"] = needs_review
    updated_state["hitl_decision"] = decision
    updated_state["hitl_metadata"] = hitl_metadata
    updated_state = _log_node_execution(updated_state, "node_13_hitl_review")

    _safe_print(f"    HITL Decision: {decision}")
    _safe_print(f"    [Node 13] COMPLETED")

    return updated_state


@_safe_node_execution
def node_short_term_memory_save(state: LangGraphState) -> LangGraphState:
    """
    Node 14: Short-term Memory Save — Saves approved/edited turns to conversation history via SqliteSaver.

    This node:
    - Saves the conversation turn (query + answer) to SqliteSaver
    - Only saves if HITL decision is approve or edit (NOT reject)
    - Associates with conversation_id for multi-turn context
    - Skips saving if answer was rejected in HITL
    - Marks the query as processed in the execution log

    Args:
        state: Pipeline state with final answer and HITL decision

    Returns:
        Updated state with memory save status
    """
    _safe_print(f"  [Node 14] Executing: Short-term Memory Save")

    conversation_id = state.get("conversation_id")
    user_id = state.get("user_id")
    query = state.get("query", "")
    answer = state.get("generated_answer", "")
    language = state.get("language", "english")
    crag_score = state.get("crag_score", 0.0)
    hitl_decision = state.get("hitl_decision", "auto_approved")

    # Skip saving if rejected in HITL
    if hitl_decision == "rejected":
        _safe_print(f"    Answer was rejected in HITL, skipping short-term memory save")
        updated_state = state.copy()
        updated_state["memory_saved"] = False
        updated_state["memory_save_reason"] = "rejected_in_hitl"
        updated_state = _log_node_execution(updated_state, "node_14_short_term_memory_skipped")
        return updated_state

    if not conversation_id:
        _safe_print(f"    No conversation_id, skipping short-term memory save")
        updated_state = state.copy()
        updated_state["memory_saved"] = False
        updated_state["memory_save_reason"] = "no_conversation_id"
        updated_state = _log_node_execution(updated_state, "node_14_short_term_memory_skipped")
        return updated_state

    # Save to short-term memory
    try:
        message_id = state.get("message_id", "")
        saved = add_to_conversation(
            conversation_id=conversation_id,
            user_id=user_id or "unknown",
            query=query,
            answer=answer,
            language=language,
            crag_score=crag_score,
            hitl_decision=hitl_decision,
            message_id=message_id,
            role="assistant"
        )

        if saved:
            _safe_print(f"    Saved to conversation: {conversation_id}")
        else:
            _safe_print(f"    Failed to save to conversation")

    except Exception as e:
        _safe_print(f"    Warning: Failed to save to short-term memory: {e}")
        saved = False

    # Update the state
    updated_state = state.copy()
    updated_state["memory_saved"] = saved
    updated_state["memory_save_reason"] = "success" if saved else "error"
    updated_state = _log_node_execution(updated_state, "node_14_short_term_memory_save")

    _safe_print(f"    [Node 14] COMPLETED")

    return updated_state


def build_pipeline() -> StateGraph:
    """
    Build and compile the complete LangGraph pipeline with all 15 nodes.

    Node order (with Node 0 running first for memory retrieval):
    0. Long-term Memory Retrieval (optional, runs if user_id provided)
    1. Language Detection
    2. Query Rewrite
    3. Multi-Query Expansion
    4. Classifier
    5. Hybrid Search
    6. Temporal Filter
    7. Reranker
    8. CRAG Grader
    9. Citation Verification
    10. Cross-Reference Analysis
    11. Context Compression
    12. Answer Generation
    13. HITL Review
    14. Short-term Memory Save

    Returns:
        Compiled StateGraph ready for execution
    """
    # Create the graph with the full state schema
    workflow = StateGraph(LangGraphState)

    # Add all nodes
    workflow.add_node("node_0_long_term_memory", node_long_term_memory_retrieval)
    workflow.add_node("node_1_language_detection", node_language_detection)
    workflow.add_node("node_2_query_rewrite", node_query_rewrite)
    workflow.add_node("node_3_multi_query_expansion", node_multi_query_expansion)
    workflow.add_node("node_4_classifier", node_classifier)
    workflow.add_node("node_5_hybrid_search", node_hybrid_search)
    workflow.add_node("node_6_temporal_filter", node_temporal_filter)
    workflow.add_node("node_7_reranker", node_reranker)
    workflow.add_node("node_8_crag_grader", node_crag_grader)
    workflow.add_node("node_9_citation_verification", node_citation_verification)
    workflow.add_node("node_10_cross_reference", node_cross_reference)
    workflow.add_node("node_11_context_compression", node_context_compression)
    workflow.add_node("node_12_answer_generation", node_answer_generation)
    workflow.add_node("node_13_hitl_review", node_hitl_review)
    workflow.add_node("node_14_short_term_memory_save", node_short_term_memory_save)

    # Define edges - sequential execution
    # NOTE: Node 9 (citation verification) must run AFTER Node 12 (answer generation)
    # because it extracts section numbers from the generated answer text.
    # The compiled graph was originally wired incorrectly (Node 9 before Node 12),
    # causing verification to always run on an empty generated_answer.
    # The run_sequential_pipeline workaround reordered this manually. This is now fixed.
    workflow.set_entry_point("node_0_long_term_memory")
    workflow.add_edge("node_0_long_term_memory", "node_1_language_detection")
    workflow.add_edge("node_1_language_detection", "node_2_query_rewrite")
    workflow.add_edge("node_2_query_rewrite", "node_3_multi_query_expansion")
    workflow.add_edge("node_3_multi_query_expansion", "node_4_classifier")
    workflow.add_edge("node_4_classifier", "node_5_hybrid_search")
    workflow.add_edge("node_5_hybrid_search", "node_6_temporal_filter")
    workflow.add_edge("node_6_temporal_filter", "node_7_reranker")
    workflow.add_edge("node_7_reranker", "node_8_crag_grader")
    workflow.add_edge("node_8_crag_grader", "node_10_cross_reference")
    workflow.add_edge("node_10_cross_reference", "node_11_context_compression")
    workflow.add_edge("node_11_context_compression", "node_12_answer_generation")
    workflow.add_edge("node_12_answer_generation", "node_9_citation_verification")
    workflow.add_edge("node_9_citation_verification", "node_13_hitl_review")
    workflow.add_edge("node_13_hitl_review", "node_14_short_term_memory_save")
    workflow.add_edge("node_14_short_term_memory_save", END)

    # Compile with memory saver for persistence
    memory_saver = _get_memory_saver()
    if memory_saver:
        compiled = workflow.compile(checkpointer=memory_saver)
    else:
        compiled = workflow.compile()

    return compiled


# Module-level compiled graph singleton — loaded once at startup, reused every request.
_COMPILED_GRAPH = None


def _get_compiled_graph():
    """Return (and lazily compile) the module-level LangGraph pipeline instance."""
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _safe_print("[Pipeline] Compiling LangGraph graph...")
        _COMPILED_GRAPH = build_pipeline()
        _safe_print("[Pipeline] LangGraph graph compiled and ready.")
    return _COMPILED_GRAPH


def _get_langfuse_handler(metadata: dict = None):
    """Initialize Langfuse CallbackHandler if credentials exist in environment."""
    pub = os.getenv("LANGFUSE_PUBLIC_KEY")
    sec = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    if not pub or not sec:
        return None
    try:
        import sys
        if "langchain.callbacks" not in sys.modules:
            import langchain_core.callbacks as _cb
            import langchain_core.agents as _ag
            import langchain_core.documents as _doc
            class _Schema:
                agent = _ag
                document = _doc
            sys.modules["langchain.callbacks"] = _cb
            sys.modules["langchain.callbacks.base"] = _cb.base
            sys.modules["langchain.schema"] = _Schema()
            sys.modules["langchain.schema.agent"] = _ag
            sys.modules["langchain.schema.document"] = _doc

        os.environ["LANGFUSE_HOST"] = host
        from langfuse.callback import CallbackHandler
        return CallbackHandler(
            public_key=pub,
            secret_key=sec,
            host=host,
            metadata=metadata or {},
        )
    except Exception as e:
        _safe_print(f"[Langfuse] Notice: CallbackHandler init skipped: {e}")
        return None


def run_compiled_pipeline(
    query: str,
    conversation_id: str = None,
    user_id: str = None,
    message_id: str = None,
) -> Dict[str, Any]:
    """
    Run the pipeline via the real compiled LangGraph graph (with SqliteSaver checkpointing).

    This is the production entry point. It uses the correct node execution order:
    0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 10 -> 11 -> 12 -> 9 -> 13 -> 14
    (Node 9 runs after Node 12 so citation verification has the generated answer to inspect.)

    Args:
        query: The user's legal query (Urdu or English)
        conversation_id: Optional conversation ID for multi-turn context
        user_id: Optional user ID for long-term memory and access scoping
        message_id: Optional message ID for correlating response messages

    Returns:
        Final pipeline state dict with all intermediate results and final answer
    """
    from src.graph.state import create_initial_state

    _safe_print("=" * 70)
    _safe_print("LANGGRAPH PIPELINE EXECUTION - COMPILED GRAPH MODE")
    _safe_print("=" * 70)

    # Prompt injection check
    from src.guardrails.checks import check_prompt_injection, redact_pii, add_disclaimer
    injection_detected, matched_pattern = check_prompt_injection(query)

    initial_state = create_initial_state(query, conversation_id, user_id, message_id)
    start_time = time.time()

    graph = _get_compiled_graph()

    # Langfuse callback handler for observability
    metadata = {
        "conversation_id": conversation_id or "default",
        "user_id": user_id or "anonymous",
        "injection_pattern_detected": injection_detected,
    }
    if matched_pattern:
        metadata["injection_matched_pattern"] = matched_pattern

    langfuse_handler = _get_langfuse_handler(metadata=metadata)

    callbacks = []
    if langfuse_handler:
        callbacks.append(langfuse_handler)

    # LangGraph requires a config dict with thread_id for SqliteSaver checkpointing.
    config = {
        "configurable": {"thread_id": conversation_id or "default"},
        "callbacks": callbacks,
    }

    try:
        final_state = graph.invoke(initial_state, config=config)
    except Exception as e:
        _safe_print(f"[Pipeline] Compiled graph execution failed: {e}")
        _safe_print(f"[Pipeline] Falling back to sequential pipeline...")
        return run_sequential_pipeline(query, conversation_id, user_id, message_id)

    final_state["processing_time"] = round(time.time() - start_time, 2)

    # Apply guardrails: PII redaction and legal disclaimer
    raw_answer = final_state.get("generated_answer", "")
    abstained = final_state.get("abstained", False) or final_state.get("should_abstain", False)

    redacted_answer, redacted_items = redact_pii(raw_answer, query)
    final_answer = add_disclaimer(redacted_answer, abstained)

    final_state["generated_answer"] = final_answer
    final_state["redacted_pii_items"] = redacted_items
    final_state["injection_pattern_detected"] = injection_detected

    # Tag trace with post-execution metadata and flush asynchronously
    if langfuse_handler:
        try:
            language = final_state.get("answer_language", final_state.get("language", "unknown"))
            tags = [f"lang:{language}", f"abstained:{abstained}"]
            if redacted_items:
                tags.append("pii_redacted:true")
            else:
                tags.append("pii_redacted:false")
            if injection_detected:
                tags.append("injection_detected:true")

            if hasattr(langfuse_handler, "trace") and langfuse_handler.trace:
                langfuse_handler.trace.update(
                    tags=tags,
                    metadata={
                        "abstained": abstained,
                        "language": language,
                        "crag_score": final_state.get("crag_score", 0.0),
                        "hitl_decision": final_state.get("hitl_decision", "unknown"),
                        "pii_redacted": bool(redacted_items),
                        "redacted_count": len(redacted_items),
                        "injection_pattern_detected": injection_detected,
                    }
                )
            langfuse_handler.flush()
        except Exception:
            pass

    _safe_print(f"\n" + "=" * 70)
    _safe_print(f"PIPELINE COMPLETED in {final_state['processing_time']:.2f}s")
    _safe_print(f"Final Answer Length: {len(final_state.get('generated_answer', ''))} chars")
    _safe_print(f"Language: {final_state.get('answer_language', final_state.get('language', 'unknown'))}")
    _safe_print(f"CRAG Score: {final_state.get('crag_score', 0):.3f}")
    _safe_print(f"HITL Decision: {final_state.get('hitl_decision', 'unknown')}")
    _safe_print(f"Memory Saved: {final_state.get('memory_saved', False)}")
    _safe_print("=" * 70)

    return final_state


def run_sequential_pipeline(query: str, conversation_id: str = None, user_id: str = None, message_id: str = None) -> Dict[str, Any]:
    """
    Run the pipeline in sequential mode (for testing/debugging without full LangGraph compilation).

    This is the primary entry point used by the API layer (Phase 6) and tests.
    It executes each node sequentially and returns the final state.

    Args:
        query: The user's legal query (Urdu or English)
        conversation_id: Optional conversation ID for multi-turn context
        user_id: Optional user ID for long-term memory and access scoping
        message_id: Optional message ID for correlating response messages

    Returns:
        Final pipeline state dict with all intermediate results and final answer
    """
    _safe_print("=" * 70)
    _safe_print("LANGGRAPH PIPELINE EXECUTION - SEQUENTIAL MODE")
    _safe_print("=" * 70)

    from src.guardrails.checks import check_prompt_injection, redact_pii, add_disclaimer
    injection_detected, _ = check_prompt_injection(query)

    # Create initial state
    from src.graph.state import create_initial_state
    state = create_initial_state(query, conversation_id, user_id, message_id)

    start_time = time.time()

    # Execute each node sequentially
    nodes = [
        ("node_0_long_term_memory", node_long_term_memory_retrieval),
        ("node_1_language_detection", node_language_detection),
        ("node_2_query_rewrite", node_query_rewrite),
        ("node_3_multi_query_expansion", node_multi_query_expansion),
        ("node_4_classifier", node_classifier),
        ("node_5_hybrid_search", node_hybrid_search),
        ("node_6_temporal_filter", node_temporal_filter),
        ("node_7_reranker", node_reranker),
        ("node_8_crag_grader", node_crag_grader),
        ("node_10_cross_reference", node_cross_reference),
        ("node_11_context_compression", node_context_compression),
        ("node_12_answer_generation", node_answer_generation),
        ("node_9_citation_verification", node_citation_verification),
        ("node_13_hitl_review", node_hitl_review),
        ("node_14_short_term_memory_save", node_short_term_memory_save),
    ]

    for node_name, node_func in nodes:
        try:
            _safe_print(f"\n======================================================================")
            _safe_print(f"EXECUTING NODE: {node_name}")
            _safe_print(f"======================================================================")
            state = node_func(state)
        except Exception as e:
            _safe_print(f"  [ERROR] Node {node_name} failed: {e}")
            state["processing_error"] = f"{node_name}: {e}"
            break

    # Add total processing time
    state["processing_time"] = round(time.time() - start_time, 2)

    # Apply guardrails
    raw_answer = state.get("generated_answer", "")
    abstained = state.get("abstained", False) or state.get("should_abstain", False)

    redacted_answer, redacted_items = redact_pii(raw_answer, query)
    final_answer = add_disclaimer(redacted_answer, abstained)

    state["generated_answer"] = final_answer
    state["redacted_pii_items"] = redacted_items
    state["injection_pattern_detected"] = injection_detected

    _safe_print(f"\n======================================================================")
    _safe_print(f"PIPELINE COMPLETED in {state['processing_time']:.2f}s")
    _safe_print(f"Final Answer Length: {len(state.get('generated_answer', ''))} chars")
    _safe_print(f"Language: {state.get('answer_language', state.get('language', 'unknown'))}")
    _safe_print(f"CRAG Score: {state.get('crag_score', 0):.3f}")
    _safe_print(f"HITL Decision: {state.get('hitl_decision', 'unknown')}")
    _safe_print(f"Memory Saved: {state.get('memory_saved', False)}")
    _safe_print("=" * 70)

    return state


if __name__ == "__main__":
    _safe_print("=" * 70)
    _safe_print("LANGGRAPH PIPELINE MODULE TEST")
    _safe_print("=" * 70)

    # Test initial state creation
    test_queries = [
        "This is an English legal judgment",
        "یہ ایک اردو قانونی دستاویز ہے",
        "Mixed query with فریق اول clause"
    ]

    for query in test_queries:
        from src.graph.state import create_initial_state
        state = create_initial_state(query)
        _safe_print(f"\nQuery: {query[:50]}...")
        _safe_print(f"  Detected Language: {state['language']}")
        _safe_print(f"  Node Executed: {state['node_executed']}")
        _safe_print(f"  Step Count: {state['step_count']}")

    # Test cross-language variants
    _safe_print("\n" + "=" * 70)
    _safe_print("Cross-Language Variant Generation")
    _safe_print("=" * 70)

    variants = create_cross_language_variants("Case law for 2015 FIR", "english")
    _safe_print(f"English query variants: {len(variants['english'])}")
    for v in variants['english']:
        _safe_print(f"  - {v}")

    variants2 = create_cross_language_variants("قانونی مقدمہ", "urdu")
    _safe_print(f"\nUrdu query variants: {len(variants2['urdu'])}")
    for v in variants2['urdu']:
        _safe_print(f"  - {v}")

    _safe_print("=" * 70)
    _safe_print("LANGGRAPH PIPELINE MODULE TEST COMPLETE")
    _safe_print("=" * 70)