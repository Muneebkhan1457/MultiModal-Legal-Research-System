"""
extract_docx.py — Extract text from DOCX files using python-docx.

Handles Urdu paragraphs without corrupting the script. Returns structured
output matching the same format as extract_pdf.py so the chunker can
process both PDF and DOCX output identically.

This module is for TYPED DOCX files only (contracts, legal notices, etc.).
"""

from docx import Document


def extract_text_from_docx(docx_path: str) -> list[dict]:
    """Extract text from a DOCX file.

    DOCX files don't have "pages" the way PDFs do — the text is a flat
    list of paragraphs. We return a single entry with page_number = 1,
    containing all paragraphs joined by newlines. This keeps the output
    format consistent with extract_pdf.py.

    Args:
        docx_path: Path to the DOCX file.

    Returns:
        A list with one dict:
        [
            {
                "page_number": 1,
                "text": "... all paragraphs joined ...",
                "source_file": "contract.docx"
            }
        ]
    """
    doc = Document(docx_path)

    # Extract all paragraph text. python-docx handles Urdu text fine
    # as long as the DOCX was saved with proper Unicode (which modern
    # Word always does).
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:  # skip empty paragraphs
            paragraphs.append(text)

    full_text = "\n".join(paragraphs)

    return [
        {
            "page_number": 1,
            "text": full_text,
            "source_file": docx_path,
        }
    ]


# ---------------------------------------------------------------------------
# Quick manual test (run this file directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_docx.py <path_to_docx>")
        sys.exit(1)

    path = sys.argv[1]
    result = extract_text_from_docx(path)
    for page in result:
        print(f"\n--- Page {page['page_number']} ---")
        preview = page["text"][:500]
        print(preview)
        if len(page["text"]) > 500:
            print(f"  ... ({len(page['text'])} total characters)")
