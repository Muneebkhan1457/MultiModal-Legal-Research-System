"""
documents.py — Document upload and status endpoints.

POST /documents/upload     - Upload a document for processing
GET  /documents/{id}/status - Get document processing status
DELETE /documents/{id}     - Delete a document from Qdrant and disk

Implements the full Phase 1-3 ingestion pipeline:
- Extract text (PDF/DOCX) or OCR (images)
- Language detection per chunk
- Chunk with 500 words / 50 overlap
- Embed via Mistral Embed API
- Store in Qdrant Cloud with metadata
"""

from pathlib import Path
import shutil
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from dotenv import load_dotenv
load_dotenv()

from src.api.schemas import (
    DocumentUploadResponse,
    DocumentStatusResponse,
    DocumentResolveRequest,
    DocumentResolveResponse,
    ErrorResponse,
    generate_document_id,
)
from src.memory.short_term import get_short_term_memory

from src.ingestion.extract_pdf import extract_text_from_pdf
from src.ingestion.extract_docx import extract_text_from_docx
from src.ingestion.ocr_scanned import ocr_scanned_image
from src.ingestion.ocr_handwritten import ocr_handwritten_image
from src.ingestion.chunker import chunk_pages
from src.ingestion.language_detect import detect_language
from src.indexing.embed import embed_chunks
from src.indexing.qdrant_store import upsert_chunks, ensure_collections_exist, delete_document_points

router = APIRouter(tags=["documents"])

# Upload directory
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Ensure Qdrant collections exist on startup
try:
    from src.indexing.qdrant_store import _ensure_collections_exist
    _ensure_collections_exist()
except Exception as e:
    print(f"[documents] Warning: Could not ensure Qdrant collections: {e}")

# Reset documents stuck at "processing" from a previous server instance
try:
    _startup_memory = get_short_term_memory()
    _startup_memory.reset_stuck_documents()
except Exception as e:
    print(f"[documents] Warning: Could not reset stuck documents: {e}")


def _detect_file_type(filename: str) -> str:
    """Determine document type from filename."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    elif ext == ".docx":
        return "docx"
    elif ext in {".jpg", ".jpeg", ".png", ".tiff", ".bmp"}:
        return "image"
    return "unknown"


def process_document_pipeline(document_id: str, file_path: Path, original_filename: str, collection: str = "client_documents"):
    """
    Full ingestion pipeline: extract -> OCR (if needed) -> chunk -> embed -> store in Qdrant.
    Runs as background task via Starlette's thread pool (sync function).
    """
    import os
    print(f"[DEBUG] process_document_pipeline started for {document_id}")
    print(f"[DEBUG] MISTRAL_API_KEY loaded: {bool(os.getenv('MISTRAL_API_KEY'))}")

    memory = get_short_term_memory()
    _set_status = lambda **kw: memory.save_document_status(
        document_id=document_id, filename=original_filename, collection=collection, **kw
    )
    try:
        file_type = _detect_file_type(original_filename)
        print(f"[DEBUG] File type: {file_type}")

        _set_status(status="processing")

        pages = []
        ocr_confidence = 1.0
        needs_manual_review = False

        if file_type == "pdf":
            pages = extract_text_from_pdf(str(file_path))
            print(f"[DEBUG] Extracted {len(pages)} pages from PDF")

        elif file_type == "docx":
            pages = extract_text_from_docx(str(file_path))

        elif file_type == "image":
            ocr_result = ocr_handwritten_image(str(file_path))
            pages = [{
                "page_number": 1,
                "text": ocr_result["text"],
                "source_file": str(file_path),
            }]
            ocr_confidence = ocr_result["confidence"]
            needs_manual_review = ocr_result.get("needs_manual_review", False)

        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        if not pages or not any(p.get("text", "").strip() for p in pages):
            _set_status(status="failed", error_message="No text extracted from document")
            return

        print(f"[DEBUG] Detecting language...")
        full_text = " ".join(p.get("text", "") for p in pages)
        detected_language = detect_language(full_text)
        print(f"[DEBUG] Language: {detected_language}")

        if needs_manual_review:
            print(f"[DEBUG] Low confidence OCR. Flagging for manual review.")
            _set_status(
                status="needs_manual_review",
                language=detected_language,
                needs_manual_review=True,
                ocr_confidence=ocr_confidence,
                extracted_text=full_text,
            )
            return

        print(f"[DEBUG] Chunking...")
        chunks = chunk_pages(pages)
        print(f"[DEBUG] Chunks: {len(chunks)}")

        if not chunks:
            _set_status(status="failed", error_message="No chunks generated from document")
            return

        print(f"[DEBUG] Embedding chunks...")
        embedded_chunks = embed_chunks(chunks)
        print(f"[DEBUG] Embedded: {len(embedded_chunks)}")

        print(f"[DEBUG] Upserting to Qdrant...")
        upsert_count = upsert_chunks(embedded_chunks, collection, user_id="api_user")
        print(f"[DEBUG] Upserted: {upsert_count}")

        final_status = "needs_manual_review" if needs_manual_review else "indexed"

        print(f"[DEBUG] Final status: status={final_status}, ocr_confidence={ocr_confidence}")
        _set_status(
            status=final_status,
            language=detected_language,
            needs_manual_review=needs_manual_review,
            ocr_confidence=ocr_confidence,
            extracted_text=full_text,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        ok = _set_status(status="failed", error_message=str(e))
        if not ok:
            print(f"[ERROR] Failed to save error status for {document_id}: {e}")


VALID_COLLECTIONS = {"case_law", "statutes", "client_documents"}

@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    collection: str = Form("client_documents"),
):
    """
    Upload a legal document for processing and indexing.
    
    Accepts: PDF, DOCX, JPG, PNG, TIFF, BMP (scanned/handwritten)
    collection: case_law | statutes | client_documents (which Qdrant collection to store in)
    Returns: document_id and initial status
    
    Processing runs in background: extract → OCR → chunk → embed → Qdrant
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    # Validate collection
    if collection not in VALID_COLLECTIONS:
        raise HTTPException(status_code=400, detail=f"Invalid collection: {collection}. Must be one of: {', '.join(VALID_COLLECTIONS)}")
    
    # Validate file type
    allowed_extensions = {".pdf", ".docx", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {', '.join(allowed_extensions)}"
        )
    
    document_id = generate_document_id()
    
    # Save file
    safe_filename = f"{document_id}_{file.filename}"
    file_path = UPLOAD_DIR / safe_filename
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Run full ingestion pipeline in background with specified collection
    background_tasks.add_task(process_document_pipeline, document_id, file_path, file.filename, collection)
    
    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        status="processing",
        collection=collection,
    )


@router.get(
    "",
    response_model=List[DocumentStatusResponse],
)
async def list_documents():
    """List all uploaded documents and their statuses from SQLite."""
    memory = get_short_term_memory()
    statuses = memory.get_all_document_status()
    
    return [
        DocumentStatusResponse(
            document_id=status.get("document_id"),
            status=status.get("status", "unknown"),
            filename=status.get("filename"),
            language=status.get("language"),
            needs_manual_review=status.get("needs_manual_review"),
            ocr_confidence=status.get("ocr_confidence"),
            collection=status.get("collection"),
            extracted_text=status.get("extracted_text"),
        )
        for status in statuses
        if status.get("status") != "deleted"
    ]


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    responses={404: {"model": ErrorResponse}},
)
async def get_document_status(document_id: str):
    """Get the processing status of an uploaded document."""
    memory = get_short_term_memory()
    status = memory.get_document_status(document_id)
    
    if not status:
        raise HTTPException(status_code=404, detail="Document not found")
    
    return DocumentStatusResponse(
        document_id=document_id,
        status=status.get("status", "unknown"),
        filename=status.get("filename"),
        language=status.get("language"),
        needs_manual_review=status.get("needs_manual_review"),
        ocr_confidence=status.get("ocr_confidence"),
        collection=status.get("collection"),
        extracted_text=status.get("extracted_text"),
    )


@router.delete(
    "/{document_id}",
    responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def delete_document(document_id: str):
    """
    Delete a document and its chunks from Qdrant.
    
    Removes:
    - All Qdrant points whose source_file matches this document
    - The uploaded file from disk
    - The document status record
    """
    memory = get_short_term_memory()
    status = memory.get_document_status(document_id)
    
    if not status:
        raise HTTPException(status_code=404, detail="Document not found")
    
    collection = status.get("collection", "client_documents")
    filename = status.get("filename", "unknown")
    
    # For source_file, we need the path. The document_id is used as prefix in filename
    source_file = str(UPLOAD_DIR / f"{document_id}_{filename}")
    
    deleted_count = 0
    try:
        deleted_count = delete_document_points(document_id, source_file, collection)
    except Exception as e:
        print(f"[documents] Warning: Failed to delete from Qdrant: {str(e)}")
    
    # Delete file from disk
    if Path(source_file).exists():
        try:
            Path(source_file).unlink()
        except Exception:
            pass
    
    # Note: We don't delete the document_status record - it stays for audit trail
    # Could add a "deleted" status instead
    memory.save_document_status(
        document_id=document_id,
        filename=filename,
        status="deleted",
        collection=collection,
    )
    
    return {
        "document_id": document_id,
        "filename": filename,
        "collection": collection,
        "chunks_deleted": deleted_count,
        "status": "deleted",
    }


def reindex_corrected_document(document_id: str, corrected_text: str, filename: str, collection: str):
    """Delete old points from Qdrant, chunk and embed corrected text, and upsert."""
    memory = get_short_term_memory()
    _set_status = lambda **kw: memory.save_document_status(
        document_id=document_id, filename=filename, collection=collection, **kw
    )
    
    source_file = str(UPLOAD_DIR / f"{document_id}_{filename}")
    
    try:
        # Step 1: Delete old points
        try:
            delete_document_points(document_id, source_file, collection)
        except Exception as de:
            print(f"[documents] Warning: failed to delete old points during resolve: {de}")
            
        # Step 2: Generate new chunks
        pages = [{
            "page_number": 1,
            "text": corrected_text,
            "source_file": source_file,
        }]
        
        detected_language = detect_language(corrected_text)
        chunks = chunk_pages(pages)
        if not chunks:
            _set_status(status="failed", error_message="No chunks generated from corrected text")
            return
            
        # Step 3: Embed and upsert
        embedded_chunks = embed_chunks(chunks)
        upsert_chunks(embedded_chunks, collection, user_id="api_user")
        
        # Step 4: Finalize status as indexed
        _set_status(
            status="indexed",
            language=detected_language,
            needs_manual_review=False,
            ocr_confidence=1.0,
            extracted_text=corrected_text,
        )
        print(f"[DEBUG] Resolve complete for {document_id}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        _set_status(status="failed", error_message=f"Re-indexing failed: {str(e)}")


@router.post(
    "/{document_id}/resolve",
    response_model=DocumentResolveResponse,
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def resolve_document_ocr(
    document_id: str,
    request: DocumentResolveRequest,
    background_tasks: BackgroundTasks,
):
    """
    Resolve a manual review document by submitting the corrected OCR text.
    """
    memory = get_short_term_memory()
    status = memory.get_document_status(document_id)
    if not status:
        raise HTTPException(status_code=404, detail="Document not found")
    
    if status.get("status") != "needs_manual_review":
        raise HTTPException(status_code=400, detail=f"Document status is {status.get('status')}, not needs_manual_review")
    
    collection = status.get("collection", "client_documents")
    filename = status.get("filename", "unknown")
    
    # Update status to processing first
    memory.save_document_status(
        document_id=document_id,
        filename=filename,
        status="processing",
        collection=collection,
        extracted_text=request.corrected_text,
    )
    
    # Run the re-indexing in the background
    background_tasks.add_task(
        reindex_corrected_document,
        document_id=document_id,
        corrected_text=request.corrected_text,
        filename=filename,
        collection=collection,
    )
    
    return DocumentResolveResponse(
        document_id=document_id,
        status="processing",
        message="Re-indexing document with corrected text has started in the background."
    )