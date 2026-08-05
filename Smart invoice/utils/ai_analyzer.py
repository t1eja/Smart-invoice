"""
utils/ai_analyzer.py  (LOCAL VERSION — no API key)
===================================================
Drop-in replacement for the original Anthropic-powered analyzer.
Uses only local models / rule-based logic.

Supported OCR backends (install whichever you prefer):
  1. Tesseract   → pip install pytesseract  +  sudo apt install tesseract-ocr
  2. TrOCR       → pip install transformers torch torchvision pillow
  3. EasyOCR     → pip install easyocr
  4. None        → Rule-based parsing on filename (demo mode)
"""

import logging
from .local_ai_engine import analyze_invoice_local

logger = logging.getLogger(__name__)


def analyze_invoice(image_path: str) -> dict:
    """
    Analyze a GST invoice image.
    Returns the same dict structure the original Anthropic version returned,
    so app.py works unchanged.
    """
    logger.info(f"Analyzing invoice locally: {image_path}")
    result = analyze_invoice_local(image_path)
    logger.info(f"Analysis complete. Confidence: {result.get('confidence')}%")
    return result