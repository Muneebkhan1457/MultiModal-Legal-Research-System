"""
review.py — HITL review endpoints.

POST /review/{message_id}     - Submit a review decision (approve/edit/reject)
GET  /review/pending          - List pending reviews for the review page
"""

from typing import List
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from src.api.schemas import (
    ReviewRequest,
    ReviewResponse,
    PendingReviewItem,
    PendingReviewsResponse,
    ErrorResponse,
)
from src.memory.short_term import get_short_term_memory
from src.memory.long_term import get_long_term_memory


router = APIRouter(tags=["review"])


@router.post(
    "/{message_id}",
    response_model=ReviewResponse,
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
)
async def submit_review(message_id: str, request: ReviewRequest):
    """
    Submit a HITL review decision for a generated answer.
    
    Actions:
    - approve: Accept the answer as-is
    - edit: Accept with modifications (edited_answer required)
    - reject: Discard the answer entirely
    
    Returns: message_id and status
    """
    memory = get_short_term_memory()
    
    review_item = memory.get_pending_review(message_id)
    if not review_item:
        raise HTTPException(status_code=404, detail="Review item not found")
    
    if request.action == "edit" and not request.edited_answer:
        raise HTTPException(status_code=400, detail="edited_answer is required when action is 'edit'")
    
    # Process the review action
    if request.action == "approve":
        memory.update_pending_review(message_id, "approved")
        # Store successful interaction in long-term memory
        try:
            ltm = get_long_term_memory()
            ltm.record_successful_interaction(
                user_id="api_user",  # In Phase 6, no auth yet
                query=review_item.get("query", ""),
                answer=review_item["answer"],
                confidence=review_item["confidence"],
            )
        except Exception:
            pass  # Don't fail the review if memory storage fails
        
    elif request.action == "edit":
        memory.update_pending_review(message_id, "edited", request.edited_answer)
        # Store edited answer in long-term memory
        try:
            ltm = get_long_term_memory()
            ltm.store_memory(
                user_id="api_user",
                memory_type="edited_answer",
                content=f"Original: {review_item['answer']}\nEdited: {request.edited_answer}",
                metadata={"original_query": review_item.get("query", ""), "hitl_edited": True}
            )
        except Exception:
            pass
        
    elif request.action == "reject":
        memory.update_pending_review(message_id, "rejected")
        # Per Phase 5 spec: "rejected answers aren't memorized"
        # Do NOT store the rejected answer in long-term memory
    
    return ReviewResponse(
        message_id=message_id,
        status=request.action,
    )


@router.get(
    "/pending",
    response_model=PendingReviewsResponse,
    responses={500: {"model": ErrorResponse}},
)
async def get_pending_reviews():
    """
    List all pending HITL reviews for the review page.
    
    Returns array of items with message_id, conversation_id, answer, and confidence.
    """
    memory = get_short_term_memory()
    items = memory.get_pending_reviews("pending")
    
    pending = []
    for item in items:
        pending.append(PendingReviewItem(
            message_id=item["message_id"],
            conversation_id=item["conversation_id"],
            answer=item["answer"],
            confidence=item["confidence"],
            query=item.get("query"),
            language=item.get("language"),
        ))
    
    return pending