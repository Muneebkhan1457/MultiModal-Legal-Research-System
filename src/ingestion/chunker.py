"""
chunker.py — Split extracted text into overlapping chunks with metadata.

Spec: 500 tokens, 50 token overlap.

We approximate "tokens" as whitespace-separated words. This is a reasonable
approximation for English, and for Urdu it's slightly conservative (Urdu
words tend to map to more tokens in subword tokenizers), but it keeps the
implementation simple and dependency-free as the build guide requires.

Each chunk carries metadata:
  - language: from language_detect.py
  - source_file: the original file path
  - page_number: which page (or 1 for DOCX)
  - chunk_index: sequential index within the document
  - act_name: statute name (e.g., "Pakistan Penal Code") if statute PDF
  - act_year: enactment year (e.g., 1860) if statute PDF
  - act_number: act number (e.g., "XLV") if statute PDF
  - court_name: court name (e.g., "Supreme Court of Pakistan") if judgment PDF
  - court_name_confidence: confidence score (0.0-1.0) for court extraction
  - judgment_year: judgment year (e.g., 2019) if judgment PDF
  - judgment_year_confidence: confidence score (1.0 = judgment date, 0.9 = hearing, 0.7 = case filing)
  - judgment_year_source: source of year extraction (judgment_date, hearing_date, or case_filing_year)
"""

from src.ingestion.language_detect import detect_language


# ---------------------------------------------------------------------------
# Chunking parameters (from the project spec)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 500       # target number of words per chunk
CHUNK_OVERLAP = 50     # number of words that overlap between consecutive chunks


def chunk_text(text: str, source_file: str, page_number: int = 1, 
               act_name: str = None, act_year: int = None, act_number: str = None,
               court_name: str = None, court_name_confidence: float = None,
               judgment_year: int = None, judgment_year_confidence: float = None,
               judgment_year_source: str = None) -> list[dict]:
    """Split a text string into overlapping chunks with metadata.

    Args:
        text: The full text to chunk.
        source_file: Original filename (for metadata tracking).
        page_number: Which page this text came from (1-indexed).
        act_name: Statute name (e.g., "Pakistan Penal Code") if statute PDF.
        act_year: Enactment year (e.g., 1860) if statute PDF.
        act_number: Act number (e.g., "XLV") if statute PDF.
        court_name: Court name (e.g., "Supreme Court of Pakistan") if judgment PDF.
        court_name_confidence: Confidence score for court extraction.
        judgment_year: Judgment year (e.g., 2019) if judgment PDF.
        judgment_year_confidence: Confidence score for year extraction (1.0 = judgment date, 0.9 = hearing, 0.7 = case filing).
        judgment_year_source: Source of year extraction.

    Returns:
        A list of chunk dicts with all metadata fields.
    """
    # Split text into words (whitespace-based splitting works for both
    # English and Urdu — Urdu uses spaces between words just like English)
    words = text.split()

    # If the text is shorter than one chunk, return it as a single chunk
    if len(words) <= CHUNK_SIZE:
        language = detect_language(text)
        return [
            {
                "chunk_index": 0,
                "text": text.strip(),
                "language": language,
                "source_file": source_file,
                "page_number": page_number,
                "word_count": len(words),
                "act_name": act_name,
                "act_year": act_year,
                "act_number": act_number,
                "court_name": court_name,
                "court_name_confidence": court_name_confidence,
                "judgment_year": judgment_year,
                "judgment_year_confidence": judgment_year_confidence,
                "judgment_year_source": judgment_year_source,
            }
        ]

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        # Grab CHUNK_SIZE words starting from 'start'
        end = start + CHUNK_SIZE
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        # Detect language for THIS chunk (a single document can have
        # mixed-language sections, so we detect per-chunk)
        language = detect_language(chunk_text_str)

        chunks.append({
            "chunk_index": chunk_index,
            "text": chunk_text_str,
            "language": language,
            "source_file": source_file,
            "page_number": page_number,
            "word_count": len(chunk_words),
            "act_name": act_name,
            "act_year": act_year,
            "act_number": act_number,
            "court_name": court_name,
            "court_name_confidence": court_name_confidence,
            "judgment_year": judgment_year,
            "judgment_year_confidence": judgment_year_confidence,
            "judgment_year_source": judgment_year_source,
        })

        # Move the window forward by (CHUNK_SIZE - OVERLAP) words.
        # This creates the overlap between consecutive chunks.
        start += CHUNK_SIZE - CHUNK_OVERLAP
        chunk_index += 1

    return chunks


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Chunk all pages from a document (output of extract_pdf or extract_docx).

    This is the main entry point for the chunker. Pass in the list of page
    dicts from extract_pdf.py or extract_docx.py, and get back a flat list
    of all chunks across all pages.

    Args:
        pages: List of page dicts from extract_pdf/extract_docx, each with
               keys "text", "source_file", "page_number", and optionally
               "act_name", "act_year", "act_number" for statute PDFs.

    Returns:
        Flat list of chunk dicts with metadata.
    """
    all_chunks = []
    global_index = 0  # continuous index across all pages

    for page in pages:
        page_chunks = chunk_text(
            text=page["text"],
            source_file=page["source_file"],
            page_number=page["page_number"],
            act_name=page.get("act_name"),
            act_year=page.get("act_year"),
            act_number=page.get("act_number"),
            court_name=page.get("court_name"),
            court_name_confidence=page.get("court_name_confidence"),
            judgment_year=page.get("judgment_year"),
            judgment_year_confidence=page.get("judgment_year_confidence"),
            judgment_year_source=page.get("judgment_year_source"),
        )
        # Re-number chunk_index to be globally sequential across the doc
        for chunk in page_chunks:
            chunk["chunk_index"] = global_index
            global_index += 1
            all_chunks.append(chunk)

    return all_chunks


# ---------------------------------------------------------------------------
# Quick manual test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Generate a fake long text to test chunking
    sample = "word " * 1200  # 1200 words → should produce a few chunks
    chunks = chunk_text(sample, source_file="test.pdf", page_number=1)
    print(f"Created {len(chunks)} chunks from 1200 words:")
    for c in chunks:
        print(f"  Chunk {c['chunk_index']}: {c['word_count']} words, lang={c['language']}")
