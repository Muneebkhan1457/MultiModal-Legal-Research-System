"""
language_detect.py — Detects whether a text block is Urdu, English, or mixed.

Two-step approach:
  1. Unicode heuristic: check what percentage of characters fall in the
     Urdu/Arabic script range (U+0600–U+06FF). This is fast and doesn't
     need any external library.
  2. langdetect library: used as a secondary check for edge cases.

The heuristic is checked first because langdetect sometimes misidentifies
short Urdu text as Arabic or Persian.
"""

from langdetect import detect, LangDetectException


# ---------------------------------------------------------------------------
# Unicode range for Urdu / Arabic script characters (U+0600 to U+06FF)
# ---------------------------------------------------------------------------
URDU_RANGE_START = 0x0600
URDU_RANGE_END = 0x06FF

# If more than this fraction of alphabetic characters are in the Urdu range,
# we consider the text "urdu". If less than this but more than a small amount,
# it's "mixed".
URDU_HIGH_THRESHOLD = 0.6   # >= 60% Urdu chars → label "urdu"
URDU_LOW_THRESHOLD = 0.1    # >= 10% Urdu chars → label "mixed"


def _is_urdu_arabic_char(ch: str) -> bool:
    """Check if a character belongs to the Arabic/Urdu Unicode blocks,
    including Presentation Forms (often produced by PDF font extraction).
    """
    val = ord(ch)
    return (
        (0x0600 <= val <= 0x06FF) or  # Arabic (Standard Urdu)
        (0x0750 <= val <= 0x077F) or  # Arabic Supplement
        (0x08A0 <= val <= 0x08FF) or  # Arabic Extended-A
        (0xFB50 <= val <= 0xFDFF) or  # Arabic Presentation Forms-A
        (0xFE70 <= val <= 0xFEFF)     # Arabic Presentation Forms-B
    )


def _urdu_char_ratio(text: str) -> float:
    """Return the fraction of alphabetic characters that are in the Urdu
    Unicode range.  Ignores digits, spaces, and punctuation so they don't
    dilute the ratio.
    """
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    urdu_count = sum(1 for ch in alpha_chars if _is_urdu_arabic_char(ch))
    return urdu_count / len(alpha_chars)



def detect_language(text: str) -> str:
    """Detect the language of a text block.

    Returns one of: "urdu", "english", or "mixed".

    Strategy:
      - First, use the Unicode heuristic (fast, reliable for Urdu).
      - If the heuristic says "english" (no Urdu chars), double-check with
        langdetect to confirm it's actually English (not French, etc.) —
        but for this project we only care about urdu vs. english, so
        anything non-Urdu is treated as "english".
    """
    # Handle empty or whitespace-only input
    if not text or not text.strip():
        return "english"  # default for empty text

    ratio = _urdu_char_ratio(text)

    # High Urdu character ratio → label "urdu"
    if ratio >= URDU_HIGH_THRESHOLD:
        return "urdu"

    # Some Urdu characters present → label "mixed"
    if ratio >= URDU_LOW_THRESHOLD:
        return "mixed"

    # No significant Urdu characters — use langdetect as a safety net.
    # If langdetect says "ur" (Urdu) we trust it; otherwise "english".
    try:
        detected = detect(text)
        if detected == "ur":
            return "urdu"
    except LangDetectException:
        # langdetect can fail on very short or unusual text — default to english
        pass

    return "english"


# ---------------------------------------------------------------------------
# Quick manual test (run this file directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    samples = [
        ("Hello, this is an English legal judgment.", "english"),
        ("یہ ایک اردو قانونی دستاویز ہے۔", "urdu"),
        ("This contract states that فریق اول agrees to pay.", "mixed"),
        ("", "english"),
    ]
    for text, expected in samples:
        result = detect_language(text)
        status = "✓" if result == expected else "✗"
        print(f"  {status}  Expected: {expected:8s}  Got: {result:8s}  Text: {text[:50]}")
