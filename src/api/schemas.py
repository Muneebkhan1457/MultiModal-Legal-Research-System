"""
schemas.py — Pydantic request/response models for the Legal RAG API.

These models MUST match the API contract in MASTER_BUILD_GUIDE_Multimodal_Legal_RAG_v2.md (Part E) exactly.
Do not change field names, types, or response shapes without updating the contract document.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from uuid import uuid4


# === Error Response (all endpoints) ===
class ErrorResponse(BaseModel):
    error: str = Field(..., description="Short machine-readable error code")
    message: str = Field(..., description="Human-readable explanation")


# === 1. Document Upload ===
class DocumentUploadResponse(BaseModel):
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    status: str = Field(..., description="Processing status: processing | indexed | needs_manual_review | failed")
    collection: str = Field(..., description="Qdrant collection: case_law | statutes | client_documents")


class DocumentStatusResponse(BaseModel):
    document_id: str
    status: str
    filename: Optional[str] = None
    language: Optional[str] = None
    needs_manual_review: Optional[bool] = None
    ocr_confidence: Optional[float] = None
    collection: Optional[str] = None
    extracted_text: Optional[str] = None


# === 2. Chat ===
class ChatRequest(BaseModel):
    conversation_id: Optional[str] = Field(None, description="Existing conversation ID, omit for new conversation")
    message: str = Field(..., description="User's legal query in Urdu or English")


class Citation(BaseModel):
    source: str = Field(..., description="Case name or document title")
    court: Optional[str] = Field(None, description="Court name (e.g., Supreme Court)")
    year: Optional[int] = Field(None, description="Year of judgment")
    paragraph: Optional[int] = Field(None, description="Paragraph number")
    text: Optional[str] = Field(None, description="Excerpt of the chunk text content")


class CrossReferenceItem(BaseModel):
    type: str = Field(..., description="Type of cross-reference: contract_statute_conflict | fir_legal_context | case_client_conflict | etc.")
    severity: str = Field(..., description="high | medium | low")
    description: str = Field(..., description="Human-readable description of the conflict or absence of conflict")
    source_collection: Optional[str] = None
    target_collection: Optional[str] = None
    conflict_found: bool = Field(False, description="True if LLM detected an actual conflict between the documents")
    analysis_method: str = Field("collection_pair_fallback", description="llm_conflict_analysis | collection_pair_fallback")


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    language: str = Field(..., description="Response language: urdu | english | mixed")
    confidence: float = Field(..., ge=0.0, le=1.0, description="CRAG confidence score")
    abstained: bool = Field(..., description="True if confidence < 0.7, answer is raw citations")
    citations: List[Citation] = Field(default_factory=list)
    pending_review: bool = Field(False, description="True if answer needs HITL review")
    cross_references: List[CrossReferenceItem] = Field(default_factory=list, description="Cross-reference analysis across all collections")


# === 3. HITL Review ===
class ReviewRequest(BaseModel):
    action: str = Field(..., pattern="^(approve|edit|reject)$", description="Review action")
    edited_answer: Optional[str] = Field(None, description="Required only if action is 'edit'")


class ReviewResponse(BaseModel):
    message_id: str
    status: str = Field(..., description="approved | edited | rejected")


# === 4. Pending Reviews ===
class PendingReviewItem(BaseModel):
    message_id: str
    conversation_id: str
    answer: str
    confidence: float
    query: Optional[str] = None
    language: Optional[str] = None


PendingReviewsResponse = List[PendingReviewItem]


# === Helper to generate IDs ===
def generate_document_id() -> str:
    return f"doc_{uuid4().hex[:8]}"


def generate_conversation_id() -> str:
    return f"conv_{uuid4().hex[:8]}"


def generate_message_id() -> str:
    return f"msg_{uuid4().hex[:8]}"


# === 5. Document Resolve ===
class DocumentResolveRequest(BaseModel):
    corrected_text: str = Field(..., description="The corrected/confirmed text for manual review resolution")


class DocumentResolveResponse(BaseModel):
    document_id: str
    status: str
    message: str


def convert_pipeline_citations(reranked_chunks: List[Dict[str, Any]]) -> List[Citation]:
    """Convert pipeline reranked chunks to Citation objects."""
    citations = []
    for chunk in reranked_chunks[:5]:  # Top 5 citations
        citations.append(Citation(
            source=chunk.get("title", "Unknown Source"),
            court=chunk.get("court"),
            year=chunk.get("year"),
            paragraph=chunk.get("chunk_index"),
            text=chunk.get("text", "")[:500],
        ))
    return citations