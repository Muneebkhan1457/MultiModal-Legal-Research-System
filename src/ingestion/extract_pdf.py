"""
extract_pdf.py — Extract text from typed PDF files using PyMuPDF (fitz).

PyMuPDF is used instead of PyPDF2 because it handles Urdu right-to-left
text extraction much better and preserves the correct character ordering.

This module is for TYPED PDFs only (judgments, statutes, printed court orders).
Scanned/image PDFs are handled separately in ocr_scanned.py (Phase 2).
"""

import re
import fitz  # PyMuPDF — imported as "fitz" (that's the library's convention)


def _extract_statute_metadata(text: str) -> dict:
    """Extract statute metadata from the first page of a statute PDF.

    Looks for patterns like:
    - "THE PAKISTAN PENAL CODE (ACT XLV OF 1860)"
    - "ACT NO. 45 OF 1860"
    - "THE [NAME] ACT, [YEAR]"

    Returns dict with act_name, act_year, act_number if found, else empty dict.
    """
    import re
    # Normalize weird whitespace characters
    norm_text = re.sub(r'\s+', ' ', text)

    # Pattern 1: "ACT [ROMAN] OF [YEAR]" or "ACT NO. [NUMBER] OF [YEAR]"
    pattern1 = re.compile(
        r'ACT\s+(?:NO\.?\s+)?([IVXLCDM]+|\d+)\s+OF\s+(\d{4})',
        re.IGNORECASE
    )
    # Pattern 2: "THE [NAME] ACT, [YEAR]" or "THE [NAME] ACT [YEAR]"
    pattern2 = re.compile(
        r'THE\s+([A-Z\s]+?\sACT),?\s+(\d{4})',
        re.IGNORECASE
    )
    # Pattern 3: "ACT [NUMBER] OF [YEAR]" (Arabic numerals)
    pattern3 = re.compile(
        r'ACT\s+(\d+)\s+OF\s+(\d{4})',
        re.IGNORECASE
    )
    # Pattern 4: "THE [NAME] CODE (ACT [ROMAN] OF [YEAR])" - like Pakistan Penal Code
    pattern4 = re.compile(
        r'THE\s+([A-Z\s]+?)\s+CODE\s*\(ACT\s+([IVXLCDM]+|\d+)\s+OF\s+(\d{4})\)',
        re.IGNORECASE
    )

    # Try pattern 4 first (Pakistan Penal Code style)
    m = pattern4.search(norm_text)
    if m:
        act_name = m.group(1).strip().title() + " Code"
        act_number = m.group(2).upper()
        act_year = int(m.group(3))
        return {"act_name": act_name, "act_year": act_year, "act_number": act_number}

    # Try pattern 1 (Roman numerals like XLV)
    m = pattern1.search(norm_text)
    if m:
        act_number = m.group(1).upper()
        act_year = int(m.group(2))
        # Try to extract act name from surrounding text
        act_name_match = re.search(r'THE\s+([A-Z\s]+?)\s+ACT\s', norm_text, re.IGNORECASE)
        act_name = act_name_match.group(1).strip().title() if act_name_match else "Unknown Act"
        return {"act_name": act_name, "act_year": act_year, "act_number": act_number}

    # Try pattern 3 (Arabic numerals)
    m = pattern3.search(norm_text)
    if m:
        act_number = m.group(1)
        act_year = int(m.group(2))
        act_name_match = re.search(r'THE\s+([A-Z\s]+?)\s+ACT\s', norm_text, re.IGNORECASE)
        act_name = act_name_match.group(1).strip().title() if act_name_match else "Unknown Act"
        return {"act_name": act_name, "act_year": act_year, "act_number": act_number}

    # Try pattern 2 (Act name with year)
    m = pattern2.search(norm_text)
    if m:
        act_name = m.group(1).strip().title()
        act_year = int(m.group(2))
        # Try to find act number nearby
        act_num_match = re.search(r'ACT\s+(?:NO\.?\s+)?([IVXLCDM]+|\d+)\s+OF\s+\d{4}', norm_text, re.IGNORECASE)
        act_number = act_num_match.group(1).upper() if act_num_match else None
        return {"act_name": act_name, "act_year": act_year, "act_number": act_number}

    return {}


def _extract_judgment_metadata(text: str) -> dict:
    """Extract judgment metadata from the first page of a judgment PDF.

    Looks for patterns like:
    - "IN THE SUPREME COURT OF PAKISTAN"
    - "IN THE LAHORE HIGH COURT"
    - "Date of Judgment: 20th March 2019"
    - "Date of Hearing: 15th March 2019"
    - "CIVIL APPEAL NO. 1234 OF 2018" (fallback year)

    Priority for year extraction:
    1. Date of Judgment (confidence 1.0 - most authoritative)
    2. Date of Hearing (confidence 0.9 - if judgment date missing)
    3. Case number year (confidence 0.7 - last resort, risky)

    Returns dict with court_name, court_name_confidence, judgment_year,
    judgment_year_confidence, judgment_year_source if found, else empty dict.
    """
    result = {}
    norm_text = re.sub(r'\s+', ' ', text)

    # Extract court name
    # Pattern 1: Supreme Court (exact match)
    m = re.search(r'IN\s+THE\s+SUPREME\s+COURT\s+OF\s+PAKISTAN', norm_text, re.IGNORECASE)
    if m:
        result['court_name'] = 'Supreme Court of Pakistan'
        result['court_name_confidence'] = 1.0
    else:
        # Pattern 2: High Court (captures province name)
        m = re.search(r'IN\s+THE\s+([A-Z]+)\s+HIGH\s+COURT', norm_text, re.IGNORECASE)
        if m:
            province = m.group(1).strip().title()
            result['court_name'] = f'{province} High Court'
            result['court_name_confidence'] = 0.95
        else:
            # Pattern 3: Sessions Court
            m = re.search(r'IN\s+THE\s+([A-Z\s]+?)\s+SESSIONS\s+COURT', norm_text, re.IGNORECASE)
            if m:
                location = m.group(1).strip().title()
                result['court_name'] = f'{location} Sessions Court'
                result['court_name_confidence'] = 0.85
            else:
                # Pattern 4: District Court
                m = re.search(r'IN\s+THE\s+([A-Z\s]+?)\s+DISTRICT\s+COURT', norm_text, re.IGNORECASE)
                if m:
                    location = m.group(1).strip().title()
                    result['court_name'] = f'{location} District Court'
                    result['court_name_confidence'] = 0.85

    # Extract year with priority: Judgment Date > Hearing Date > Case Year
    
    # Pattern 1: Date of Judgment (highest priority, confidence 1.0)
    judgment_date_pattern = re.compile(
        r"Date\s+of\s+Judgment\s*[:;]?\s+(\d{1,2})(?:st|nd|rd|th)?\s+"
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+"
        r"(\d{4})",
        re.IGNORECASE
    )
    m = judgment_date_pattern.search(norm_text)
    if m:
        result['judgment_year'] = int(m.group(3))
        result['judgment_year_confidence'] = 1.0
        result['judgment_year_source'] = 'judgment_date'
        return result

    # Pattern 2: Date of Hearing (secondary, confidence 0.9)
    hearing_date_pattern = re.compile(
        r"Date\s+of\s+Hearing\s*[:;]?\s+(\d{1,2})(?:st|nd|rd|th)?\s+"
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+"
        r"(\d{4})",
        re.IGNORECASE
    )
    m = hearing_date_pattern.search(norm_text)
    if m:
        result['judgment_year'] = int(m.group(3))
        result['judgment_year_confidence'] = 0.9
        result['judgment_year_source'] = 'hearing_date'
        return result

    # Pattern 3: Case filing year (fallback, confidence 0.7)
    case_year_pattern = re.compile(
        r"(?:CIVIL|CRIMINAL)\s+(?:APPEAL|PETITION|SUIT)\s+NO\.?\s*[\d\-/]+\s+OF\s+(\d{4})",
        re.IGNORECASE
    )
    m = case_year_pattern.search(norm_text)
    if m:
        result['judgment_year'] = int(m.group(1))
        result['judgment_year_confidence'] = 0.7
        result['judgment_year_source'] = 'case_filing_year'

    return result


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text from each page of a typed PDF.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of dicts, one per page:
        [
            {
                "page_number": 1,
                "text": "... extracted text ...",
                "source_file": "sample.pdf",
                "act_name": "Pakistan Penal Code",  # Only on page 1 if statute
                "act_year": 1860,
                "act_number": "XLV",
                "court_name": "Supreme Court of Pakistan",  # Only on page 1 if judgment
                "court_name_confidence": 1.0,
                "judgment_year": 2019,
                "judgment_year_confidence": 1.0,
                "judgment_year_source": "judgment_date"
            },
            ...
        ]
        Returns an empty list if the file can't be opened or has no pages.
    """
    pages = []

    # Open the PDF with PyMuPDF
    doc = fitz.open(pdf_path)

    statute_meta = {}
    judgment_meta = {}

    for page_num in range(len(doc)):
        page = doc[page_num]

        # extract_text() pulls all the text from the page.
        # PyMuPDF handles RTL (Urdu) text ordering correctly.
        text = page.get_text()

        page_data = {
            "page_number": page_num + 1,   # 1-indexed for human readability
            "text": text.strip(),
            "source_file": pdf_path,
        }

        # Extract metadata from first page only (header contains this info)
        if page_num == 0:
            statute_meta = _extract_statute_metadata(text)
            judgment_meta = _extract_judgment_metadata(text)
        
        # Propagate metadata to all pages
        if statute_meta:
            page_data.update(statute_meta)
        if judgment_meta:
            page_data.update(judgment_meta)

        pages.append(page_data)

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# Quick manual test (run this file directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_pdf.py <path_to_pdf>")
        sys.exit(1)

    path = sys.argv[1]
    result = extract_text_from_pdf(path)
    for page in result:
        print(f"\n--- Page {page['page_number']} ---")
        # Show first 300 chars to avoid flooding the terminal
        preview = page["text"][:300]
        print(preview)
        if len(page["text"]) > 300:
            print(f"  ... ({len(page['text'])} total characters)")
