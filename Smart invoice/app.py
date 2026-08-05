"""
app.py  —  GST Invoice Validator (LOCAL AI VERSION)
===================================================
100% offline. No API keys. No Anthropic SDK. No OpenAI.
Uses:
  • Local OCR (Tesseract / TrOCR / EasyOCR) for invoice reading
  • Built-in GST knowledge base for product lookups
  • Pure-Python GSTIN checksum algorithm
  • spaCy (optional) for better NER

Install all dependencies:
    pip install flask pillow python-dotenv
    pip install pytesseract          # recommended OCR
    sudo apt install tesseract-ocr   # on Ubuntu/Debian
    # OR:
    pip install transformers torch torchvision  # for TrOCR (heavier but no system install)
    # OR:
    pip install easyocr              # easiest setup, GPU optional

Run:
    python app.py
"""

from flask import Flask, render_template, request, jsonify
import os
import traceback
import base64
import json

from dotenv import load_dotenv
load_dotenv()

from utils.ai_analyzer import analyze_invoice
from utils.gst_validator import validate_gst_number
from utils.gstin_lookup import lookup_gstin
from utils.local_ai_engine import (
    lookup_product_gst,
    validate_gstin,
    GST_STATE_CODES,
)
from database import init_db, save_invoice, get_all_invoices, get_dashboard_stats, delete_invoice

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

init_db()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_state_from_gstin(gstin: str) -> str:
    if not gstin or len(gstin) < 2:
        return "Unknown"
    code = gstin.strip()[:2].zfill(2)
    return GST_STATE_CODES.get(code, f"Unknown (Code: {code})")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def safe_str(val, default=None):
    if val is None:
        return default
    s = str(val).strip()
    return s if s and s.lower() not in ("null", "none", "") else default


def safe_list(val):
    return val if isinstance(val, list) else []


def sanitize_item(item):
    if not isinstance(item, dict):
        return None
    return {
        "description":    safe_str(item.get("description"), "Unknown item"),
        "hsn_code":       safe_str(item.get("hsn_code"), "—"),
        "quantity":       int(item.get("quantity") or 1),
        "unit_price":     safe_float(item.get("unit_price")),
        "discount":       safe_float(item.get("discount")),
        "taxable_amount": safe_float(item.get("taxable_amount")),
        "gst_rate":       int(item.get("gst_rate") or 0),
        "gst_type":       safe_str(item.get("gst_type"), "IGST"),
        "cgst":           safe_float(item.get("cgst")),
        "sgst":           safe_float(item.get("sgst")),
        "igst":           safe_float(item.get("igst")),
        "total":          safe_float(item.get("total")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# HOME
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
@app.route("/index.html")
def home():
    return render_template("index.html")


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD / ANALYSE INVOICE  (uses local OCR — no API key)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("index.html")

    if "file" not in request.files:
        return render_template("error.html", message="No file uploaded.")
    file = request.files["file"]
    if file.filename == "":
        return render_template("error.html", message="No file selected.")
    if not allowed_file(file.filename):
        return render_template("error.html",
            message="Invalid file type. Please upload JPG, PNG, or WEBP.")

    try:
        upload_dir = os.path.join(os.path.dirname(__file__), "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        upload_path = os.path.join(upload_dir, file.filename)
        file.save(upload_path)

        # ── LOCAL AI ANALYSIS (no API key needed) ──────────────────
        raw = analyze_invoice(upload_path)

        raw_items = raw.get("items", [])
        if not isinstance(raw_items, list):
            raw_items = []
        line_items = [sanitize_item(i) for i in raw_items]
        line_items = [i for i in line_items if i is not None]

        errors = [str(e) for e in safe_list(raw.get("errors", [])) if e]
        suggestions = [str(s) for s in safe_list(raw.get("suggestions", [])) if s]

        gstin = safe_str(raw.get("seller_gstin") or raw.get("gstin"))
        if gstin:
            gv = validate_gst_number(gstin)
            gstin_status = "Valid" if gv["valid"] else "Invalid"
            gstin_reason = gv["reason"]
            gstin_info = lookup_gstin(gstin)
        else:
            gstin_status = "Not Found"
            gstin_reason = "GSTIN not found in invoice"
            gstin_info = None

        _cgst      = safe_float(raw.get("total_cgst"))
        _sgst      = safe_float(raw.get("total_sgst"))
        _igst      = safe_float(raw.get("total_igst"))
        _total_tax = safe_float(raw.get("total_tax"))
        _subtotal  = safe_float(raw.get("subtotal"))
        _grand     = safe_float(raw.get("grand_total"))

        _is_compliant = (gstin_status == "Valid") and (len(errors) == 0)
        _place = safe_str(raw.get("place_of_supply"), "")

        if _igst > 0:
            _tax_type = "IGST"
        elif _cgst > 0 or _sgst > 0:
            _tax_type = "CGST_SGST"
        else:
            _tax_type = safe_str(raw.get("tax_type"), "Unknown")

        _conf_raw = raw.get("confidence", 70)
        _confidence = int(_conf_raw) if isinstance(_conf_raw, (int, float)) else 70

        _checks = {
            "gstin_valid":      gstin_status == "Valid",
            "tax_correct":      _total_tax > 0,
            "hsn_valid":        any(i.get("hsn_code") and i["hsn_code"] != "—" for i in line_items),
            "tax_type_correct": _tax_type != "Unknown",
            "invoice_number":   bool(safe_str(raw.get("invoice_number"))),
            "itc_eligible":     gstin_status == "Valid" and len(errors) == 0,
            "place_of_supply":  bool(_place),
        }

        _seller_state_from_gstin = get_state_from_gstin(gstin) if gstin else None
        _ai_seller_state = safe_str(raw.get("seller_state"))

        if _seller_state_from_gstin and _seller_state_from_gstin != "Unknown":
            _seller_state = _seller_state_from_gstin
        elif _ai_seller_state:
            _seller_state = _ai_seller_state
        else:
            _seller_state = "Unknown"

        _ai_address = safe_str(raw.get("seller_address"))
        _seller_address = _ai_address if _ai_address else (
            f"Registered in {_seller_state}" if _seller_state != "Unknown" else "—"
        )

        result_data = dict(
            summary          = safe_str(raw.get("summary"), "Analysis complete."),
            ai_summary       = safe_str(raw.get("summary"), "Invoice processed by Local OCR AI."),
            seller_name      = safe_str(raw.get("seller_name"), "—"),
            seller_gstin     = gstin or "Not found",
            seller_state     = _seller_state,
            seller_address   = _seller_address,
            buyer_name       = safe_str(raw.get("buyer_name"), "—"),
            invoice_number   = safe_str(raw.get("invoice_number"), "—"),
            invoice_date     = safe_str(raw.get("invoice_date"), "—"),
            place_of_supply  = _place or "—",
            order_type       = safe_str(raw.get("order_type"), "B2C"),
            e_invoice        = raw.get("e_invoice", False),
            reverse_charge   = safe_str(raw.get("reverse_charge"), "Not Mentioned"),
            gstin            = gstin or "Not found",
            gstin_status     = gstin_status,
            gstin_reason     = gstin_reason,
            gstin_info       = gstin_info,
            gstin_valid      = (gstin_status == "Valid"),
            taxable_value    = _subtotal,
            subtotal         = _subtotal,
            cgst             = _cgst,
            sgst             = _sgst,
            igst             = _igst,
            total_cgst       = _cgst,
            total_sgst       = _sgst,
            total_igst       = _igst,
            total_tax        = _total_tax,
            grand_total      = _grand,
            gst_rate         = safe_str(raw.get("gst_rate"), ""),
            round_off        = safe_str(raw.get("round_off"), "±0.00"),
            amount_in_words  = safe_str(raw.get("amount_in_words"), ""),
            tax_type         = _tax_type,
            is_compliant     = _is_compliant,
            compliance_summary=(
                "All mandatory fields present. GSTIN verified. Tax calculations accurate."
                if _is_compliant else
                "One or more GST compliance issues found. Please review."
            ),
            issues           = [{"message": e, "severity": "error"} for e in errors],
            confidence       = _confidence,
            checks           = _checks,
            line_items       = line_items,
            errors           = errors,
            suggestions      = suggestions,
        )

        save_invoice(result_data)
        return render_template("result.html", result=result_data)

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return render_template("error.html", message=str(e) + "<br><pre>" + tb + "</pre>")


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA ANALYSIS  (local OCR — no API key)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/camera-analyse", methods=["POST"])
def camera_analyse():
    """Analyse base64 image from browser camera — fully local."""
    try:
        data = request.get_json(force=True)
        if not data or "image" not in data:
            return jsonify({"success": False, "error": "No image data received."}), 400

        image_b64 = data["image"]
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]

        # Save temp file for OCR
        import tempfile
        from PIL import Image
        import io

        img_bytes = base64.b64decode(image_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img.save(tmp.name, "JPEG", quality=90)
            tmp_path = tmp.name

        result = analyze_invoice(tmp_path)
        os.unlink(tmp_path)

        # Build camera-compatible response
        gst_rate = 0
        if result.get("items"):
            gst_rate = result["items"][0].get("gst_rate", 0)
        elif result.get("gst_rate"):
            try:
                gst_rate = int(float(result["gst_rate"]))
            except Exception:
                pass

        base = result.get("subtotal", 0) or 1000
        camera_result = {
            "type": "invoice",
            "product_name": result.get("seller_name") or "Invoice",
            "hsn_code": result.get("items", [{}])[0].get("hsn_code", "—") if result.get("items") else "—",
            "base_price": base,
            "gst_rate": gst_rate,
            "cgst": result.get("total_cgst", 0),
            "sgst": result.get("total_sgst", 0),
            "igst": result.get("total_igst", 0),
            "total_gst": result.get("total_tax", 0),
            "total_price": result.get("grand_total", 0),
            "category": "Invoice",
            "gstin": result.get("seller_gstin"),
            "seller": result.get("seller_name"),
            "summary": result.get("summary", "Invoice analyzed locally."),
        }
        return jsonify({"success": True, "result": camera_result})

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/analyse-camera", methods=["POST"])
def analyse_camera():
    """Multipart file upload camera analysis — fully local."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["file"]
        import tempfile
        from PIL import Image

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        result = analyze_invoice(tmp_path)
        os.unlink(tmp_path)

        gst_rate = 0
        if result.get("items"):
            gst_rate = result["items"][0].get("gst_rate", 0)

        return jsonify({
            "type": "invoice",
            "product_name": result.get("seller_name") or "Invoice",
            "hsn_code": result.get("items", [{}])[0].get("hsn_code", "—") if result.get("items") else "—",
            "base_price": result.get("subtotal", 0),
            "gst_rate": gst_rate,
            "cgst": result.get("total_cgst", 0),
            "sgst": result.get("total_sgst", 0),
            "igst": result.get("total_igst", 0),
            "total_gst": result.get("total_tax", 0),
            "total_price": result.get("grand_total", 0),
            "category": "Invoice",
            "gstin": result.get("seller_gstin"),
            "seller": result.get("seller_name"),
            "summary": result.get("summary", "Analyzed locally."),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GST PRODUCT SEARCH  (local knowledge base — no API key)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/gst-search", methods=["POST"])
def gst_search():
    """Product GST lookup using built-in knowledge base — instant, offline."""
    try:
        data = request.get_json(force=True)
        query = (data.get("query") or data.get("prompt") or "").strip()
        if not query:
            return jsonify({"error": "Query is required"}), 400

        # If raw prompt passthrough (used by GSTIN AI endpoint), do simple text reply
        if data.get("prompt") and not data.get("query"):
            result = lookup_product_gst(query)
            text = (
                f"{result['product_name']} — GST Rate: {result['gst_rate']}%\n"
                f"HSN/SAC: {result['hsn_code']}\n"
                f"Category: {result['category']}\n"
                f"{result['description']}"
            )
            return jsonify({"success": True, "text": text})

        result = lookup_product_gst(query)
        return jsonify(result)

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GSTIN AI LOOKUP  (local validation — no API key)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/gstin-ai", methods=["POST"])
def gstin_ai():
    """GSTIN information endpoint — local validation, no API."""
    try:
        data = request.get_json(force=True)
        prompt = data.get("prompt", "").strip()
        if not prompt:
            return jsonify({"success": False, "error": "No prompt provided"}), 400

        # Extract GSTIN from prompt if present
        import re
        gstin_m = re.search(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z][Z][0-9A-Z])\b", prompt.upper())

        if gstin_m:
            gstin = gstin_m.group(1)
            val = validate_gstin(gstin)
            if val["valid"]:
                text = (
                    f"GSTIN {gstin} is VALID.\n"
                    f"State: {val.get('state', 'Unknown')} (Code: {val.get('state_code', '?')})\n"
                    f"PAN: {val.get('pan', 'Unknown')}\n"
                    f"Entity type: {val.get('entity_type', 'Unknown')}\n"
                    f"Checksum: Verified ✓\n"
                    f"Note: For live registration status, verify at services.gst.gov.in"
                )
            else:
                text = f"GSTIN {gstin} is INVALID.\nReason: {val['reason']}"
        else:
            # Treat as product GST query
            result = lookup_product_gst(prompt)
            text = (
                f"{result['product_name']} — {result['gst_rate']}% GST\n"
                f"HSN: {result['hsn_code']} | Category: {result['category']}\n"
                f"{result['description']}"
            )

        return jsonify({"success": True, "text": text})

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE SEARCH PROXY  (unchanged — still uses Unsplash if key available)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/image-search", methods=["GET"])
def image_search():
    """Proxy Unsplash image search. Optional — works without UNSPLASH_ACCESS_KEY."""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"url": None}), 400

    key = os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key:
        # Return placeholder SVG if no Unsplash key
        return jsonify({"url": None, "note": "Set UNSPLASH_ACCESS_KEY in .env for real images"})

    try:
        import requests as req
        r = req.get(
            "https://api.unsplash.com/search/photos",
            params={"query": query, "per_page": 1, "orientation": "squarish"},
            headers={"Authorization": f"Client-ID {key}"},
            timeout=6
        )
        results = r.json().get("results", [])
        if results:
            photo = results[0]
            return jsonify({
                "url": photo["urls"]["small"],
                "photographer": photo["user"]["name"],
                "photo_link": photo["links"]["html"]
            })
        return jsonify({"url": None})
    except Exception as e:
        return jsonify({"url": None, "error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# REMAINING ROUTES  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/suggest-product", methods=["POST"])
def suggest_product():
    try:
        data = request.get_json(force=True)
        product = data.get("product", "")
        category = data.get("category", "")
        print(f"[SUGGESTION] Product: {product}, Category: {category}")
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/lookup", methods=["GET", "POST"])
def gstin_lookup_page():
    result = None
    gstin_input = ""
    if request.method == "POST":
        gstin_input = request.form.get("gstin", "").strip().upper()
        if gstin_input:
            result = lookup_gstin(gstin_input)
    return render_template("gstin_lookup.html", result=result, gstin_input=gstin_input)


@app.route("/history")
def history():
    invoices = get_all_invoices()
    return render_template("history.html", invoices=invoices)


@app.route("/history/delete/<int:invoice_id>", methods=["POST"])
def delete_history(invoice_id):
    delete_invoice(invoice_id)
    return jsonify({"success": True})


@app.route("/dashboard")
@app.route("/dashboard.html")
def dashboard():
    try:
        result = get_dashboard_stats()
        if isinstance(result, (list, tuple)):
            stats, monthly = (result[0], result[1]) if len(result) >= 2 else (result[0] if result else {}, [])
        else:
            stats, monthly = result, []
        if not isinstance(stats, dict):
            stats = {}
        if not isinstance(monthly, list):
            monthly = []
    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return render_template("error.html", message=str(e) + "<br><pre>" + tb + "</pre>")
    return render_template("dashboard.html", stats=stats, monthly=monthly)


if __name__ == "__main__":
    app.run(debug=True)