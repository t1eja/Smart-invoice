"""
utils/gst_validator.py  (LOCAL VERSION — no API key)
=====================================================
GSTIN validation using the official checksum algorithm only.
No external API calls. Works offline.
"""

from .local_ai_engine import validate_gstin


def validate_gst_number(gstin: str) -> dict:
    """
    Validate a GSTIN number.
    Returns: {"valid": bool, "reason": str}
    Compatible with the original Anthropic-powered version's return format.
    """
    return validate_gstin(gstin)