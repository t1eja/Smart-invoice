"""
utils/gstin_lookup.py  (LOCAL VERSION — no API key)
====================================================
GSTIN lookup using only local data (state code map + checksum validation).
No external API, no internet needed.
"""

from .local_ai_engine import validate_gstin, GST_STATE_CODES


def lookup_gstin(gstin: str) -> dict | None:
    """
    Look up GSTIN details locally.
    Returns a dict with available info, or None if invalid.
    """
    if not gstin:
        return None

    result = validate_gstin(gstin)

    if not result["valid"]:
        return {
            "gstin": gstin.upper(),
            "valid": False,
            "status": "Invalid",
            "reason": result["reason"],
        }

    g = gstin.strip().upper()
    state_code = g[:2]

    return {
        "gstin": g,
        "valid": True,
        "status": "Active (Format Valid)",
        "state_code": state_code,
        "state": GST_STATE_CODES.get(state_code, "Unknown"),
        "pan": g[2:12],
        "entity_type": result.get("entity_type", "Registered Business"),
        "entity_number": result.get("entity_number", 1),
        "reason": result["reason"],
        "note": (
            "GSTIN format and checksum are valid. "
            "For live registration status, visit: "
            "https://services.gst.gov.in/services/searchtp"
        ),
    }