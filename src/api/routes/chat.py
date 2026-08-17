"""
chat.py — Chat endpoint for legal queries.

POST /chat - Send a message and get a legal answer with citations

Uses the real Phase 4-5 LangGraph pipeline (14 nodes including memory + HITL).
"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    CrossReferenceItem,
    ErrorResponse,
    generate_conversation_id,
    generate_message_id,
)
from src.graph.pipeline import run_compiled_pipeline
from src.memory.short_term import get_short_term_memory


router = APIRouter(tags=["chat"])


def convert_pipeline_citations(reranked_chunks: list) -> list[Citation]:
    """Convert pipeline reranked chunks to API Citation objects."""
    citations = []
    for chunk in reranked_chunks[:5]:
        citations.append(Citation(
            source=chunk.get("title", "Unknown Source"),
            court=chunk.get("court"),
            year=chunk.get("year") or chunk.get("act_year"),
            paragraph=chunk.get("chunk_index"),
            text=chunk.get("text", "")[:500],
        ))
    return citations


@router.post(
    "",
    response_model=ChatResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def chat(request: ChatRequest):
    """
    Send a legal query and receive a grounded answer with citations.
    
    - conversation_id: Optional existing conversation ID (omit for new conversation)
    - message: Legal query in Urdu or English
    
    Returns: answer, citations, confidence, language, and pending_review flag
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    conversation_id = request.conversation_id or generate_conversation_id()
    message_id = generate_message_id()
    
    # Save user message FIRST (before pipeline) so it appears first in history
    memory = get_short_term_memory()
    # We need language for the user message - detect it quickly
    from src.ingestion.language_detect import detect_language
    language = detect_language(request.message.strip()) if request.message.strip() else "english"
    
    memory.save_turn(
        conversation_id=conversation_id,
        query=request.message.strip(),
        answer="",
        language=language,
        confidence=0.0,
        role="user",
        message_id=message_id,
        hitl_decision="",
    )
    
    try:
        # Run the LangGraph pipeline (14 nodes: memory + query pipeline + HITL + memory save)
        # Pipeline's Node 14 will save the assistant message with the same message_id
        # Use a default user_id to enable long-term memory features (preferences, interests, rejected answers)
        result = run_compiled_pipeline(
            query=request.message.strip(),
            conversation_id=conversation_id,
            user_id="api_user",  # Default user for Phase 6 (no auth); enables long-term memory
            message_id=message_id,
        )
        
        # Extract answer and metadata
        answer = result.get("generated_answer", "")
        language = result.get("answer_language", result.get("language", "english"))
        crag_score = result.get("crag_score", 0.0)
        should_abstain = result.get("should_abstain", False)
        hitl_decision = result.get("hitl_decision", "auto_approved")
        needs_manual_review = result.get("needs_manual_review", False)
        reranked_chunks = result.get("reranked_chunks", [])
        cross_references = result.get("cross_references", {})
        
        # Determine if answer needs HITL review
        pending_review = needs_manual_review and hitl_decision != "rejected"
        
        # If rejected in HITL, don't return the answer
        if hitl_decision == "rejected":
            answer = "This answer was rejected during review and is not available."
        
        # Convert pipeline citations to API format
        citations = convert_pipeline_citations(reranked_chunks)
        
        # Convert cross-references to API format
        cross_ref_items = []
        for item in cross_references.get("items", []):
            cross_ref_items.append({
                "type": item.get("type", "cross_reference"),
                "severity": item.get("severity", "medium"),
                "description": item.get("description", ""),
                "source_collection": item.get("source_collection"),
                "target_collection": item.get("target_collection"),
                "conflict_found": item.get("conflict_found", False),
                "analysis_method": item.get("analysis_method", "collection_pair_fallback"),
            })

        # Build response per Part E contract
        response = ChatResponse(
            conversation_id=conversation_id,
            message_id=message_id,
            answer=answer,
            language=language,
            confidence=round(crag_score, 3),
            abstained=should_abstain,
            citations=citations,
            pending_review=pending_review,
            cross_references=cross_ref_items,
        )
        
        # If pending review, store for review page using SQLite
        if pending_review:
            memory = get_short_term_memory()
            memory.save_pending_review(
                message_id=message_id,
                conversation_id=conversation_id,
                answer=answer,
                confidence=round(crag_score, 3),
                language=language,
                status="pending",
                query=request.message.strip(),
            )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")


@router.get(
    "/conversations/{conversation_id}",
    responses={404: {"model": ErrorResponse}},
)
async def get_conversation(conversation_id: str):
    """Get conversation history for a given conversation ID from SQLite."""
    memory = get_short_term_memory()
    messages = memory.get_conversation_history(conversation_id)
    
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    return {"conversation_id": conversation_id, "messages": messages}