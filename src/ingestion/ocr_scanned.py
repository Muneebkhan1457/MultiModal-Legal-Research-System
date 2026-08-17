"""
ocr_scanned.py — OCR module for printed scanned documents using PaddleOCR.

Exposes a function ocr_scanned_image() which extracts text from an image
representing a printed legal document (statute, typed court order, contract).

Includes a smart mock fallback system:
  If PaddleOCR is not installed or fails, we look for a corresponding
  text file (e.g. image_path + ".txt"). If found, we read its contents
  and return them as the OCR result. This allows full testing of the RAG
  pipeline without requiring heavy OCR libraries to be compiled locally.
"""

import os
import logging

# Disable paddleocr logging noise
logging.getLogger("ppocr").setLevel(logging.ERROR)

PADDLE_AVAILABLE = False
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    pass


def ocr_scanned_image(image_path: str, lang: str = "ur") -> dict:
    """Run OCR on a scanned printed document page (image).

    Args:
        image_path: Path to the scanned image (PNG, JPG, etc.)
        lang: Primary language to run ("ur" for Urdu, "en" for English)

    Returns:
        A dict containing:
        {
            "text": str,
            "confidence": float,  # average confidence score (0.0 to 1.0)
            "source": "paddleocr" | "mock"
        }
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")

    # -----------------------------------------------------------------------
    # 1. Real PaddleOCR Extraction (if available)
    # -----------------------------------------------------------------------
    if PADDLE_AVAILABLE:
        try:
            # Initialize OCR engine. Use GPU if possible, default to CPU.
            # PaddleOCR uses 'ur' for Urdu and 'en' for English.
            ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
            
            # Run OCR
            result = ocr.ocr(image_path, cls=True)
            
            # Parse result
            # PaddleOCR returns a list of pages, each containing lists of:
            # [ [ [ [x,y],[x,y]... ], (text_str, confidence_float) ] ]
            if not result or not result[0]:
                return {
                    "text": "",
                    "confidence": 0.0,
                    "source": "paddleocr"
                }
                
            text_lines = []
            confidences = []
            
            for line in result[0]:
                text_str, conf = line[1]
                text_lines.append(text_str)
                confidences.append(conf)
                
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            full_text = "\n".join(text_lines)
            
            return {
                "text": full_text.strip(),
                "confidence": round(avg_conf, 2),
                "source": "paddleocr"
            }
            
        except Exception as e:
            # If real OCR fails, log it and fall back to mock
            print(f"  [OCR Scanned] PaddleOCR error: {e}. Falling back to mock.")
            pass

    # -----------------------------------------------------------------------
    # 2. Mock Fallback (if PaddleOCR is missing or errored)
    # -----------------------------------------------------------------------
    # Look for a .txt file next to the image with the same name.
    # e.g. "my_document.png" -> "my_document.png.txt"
    mock_txt_path = image_path + ".txt"
    if os.path.exists(mock_txt_path):
        try:
            with open(mock_txt_path, "r", encoding="utf-8") as f:
                mock_text = f.read().strip()
            
            # We mock high confidence for scanned printed documents
            return {
                "text": mock_text,
                "confidence": 0.95,
                "source": "mock"
            }
        except Exception as e:
            print(f"  [OCR Scanned] Failed to read mock file {mock_txt_path}: {e}")

    # Complete fallback if no mock file exists either
    return {
        "text": "No OCR engine available and no mock text file found.",
        "confidence": 0.0,
        "source": "mock"
    }


if __name__ == "__main__":
    # Quick sanity check
    print(f"PaddleOCR available: {PADDLE_AVAILABLE}")
