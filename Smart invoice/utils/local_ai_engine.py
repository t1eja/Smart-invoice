"""
local_ai_engine.py
==================
Zero-API-key AI engine for the GST Invoice Validator.
Uses 100% free, open-source, locally-run models:

  • Invoice OCR / image reading  → TrOCR (Microsoft, Apache 2.0)
  • Text understanding / NER     → spaCy + custom GST rules
  • Product GST lookup           → Built-in GST knowledge base (no model needed)
  • GSTIN validation             → Pure Python checksum algorithm

Install once:
    pip install transformers torch torchvision pillow spacy
    python -m spacy download en_core_web_sm
    # Optional better OCR:
    pip install pytesseract
    # On Ubuntu/Debian: sudo apt install tesseract-ocr

No internet needed after install. No API keys. Ever.
"""

import re
import json
import math
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# GST KNOWLEDGE BASE  (hardcoded — no model needed for lookups)
# ─────────────────────────────────────────────────────────────────────────────

GST_STATE_CODES = {
    "01":"Jammu & Kashmir","02":"Himachal Pradesh","03":"Punjab","04":"Chandigarh",
    "05":"Uttarakhand","06":"Haryana","07":"Delhi","08":"Rajasthan","09":"Uttar Pradesh",
    "10":"Bihar","11":"Sikkim","12":"Arunachal Pradesh","13":"Nagaland","14":"Manipur",
    "15":"Mizoram","16":"Tripura","17":"Meghalaya","18":"Assam","19":"West Bengal",
    "20":"Jharkhand","21":"Odisha","22":"Chhattisgarh","23":"Madhya Pradesh","24":"Gujarat",
    "26":"Dadra & Nagar Haveli","27":"Maharashtra","29":"Karnataka","30":"Goa",
    "32":"Kerala","33":"Tamil Nadu","34":"Puducherry","36":"Telangana","37":"Andhra Pradesh",
    "38":"Ladakh","97":"Other Territory","99":"Centre Jurisdiction",
}

# HSN → (GST rate %, description, category)
HSN_GST_MAP = {
    # 0% Exempt
    "0101": (0,  "Live horses/donkeys",          "Animals"),
    "0201": (0,  "Meat of bovine (fresh)",        "Food"),
    "0301": (0,  "Live fish",                     "Food"),
    "0401": (0,  "Milk and cream",                "Food"),
    "0701": (0,  "Potatoes (fresh)",              "Vegetables"),
    "0702": (0,  "Tomatoes (fresh)",              "Vegetables"),
    "0801": (0,  "Coconuts/Brazil nuts (fresh)",  "Fruits"),
    "1001": (0,  "Wheat and meslin",              "Cereals"),
    "1006": (0,  "Rice",                          "Cereals"),
    "2501": (0,  "Salt (unprocessed)",            "Minerals"),
    # 5%
    "0802": (5,  "Other nuts (dried)",            "Food"),
    "0902": (5,  "Tea (processed)",               "Beverages"),
    "0901": (5,  "Coffee (roasted)",              "Beverages"),
    "0910": (5,  "Spices",                        "Food"),
    "1101": (5,  "Wheat flour",                   "Cereals"),
    "1701": (5,  "Cane sugar",                    "Food"),
    "2201": (5,  "Mineral water",                 "Beverages"),
    "2710": (5,  "Petroleum oils",                "Fuel"),
    "3005": (5,  "Bandages/dressings",            "Medical"),
    "8701": (5,  "Tractors",                      "Machinery"),
    # 12%
    "1602": (12, "Processed meat",                "Food"),
    "2009": (12, "Fruit juices",                  "Beverages"),
    "3004": (12, "Medicines/pharmaceuticals",     "Medical"),
    "3401": (12, "Soaps",                         "Personal Care"),
    "4818": (12, "Paper napkins/tissue",          "Paper"),
    "6109": (12, "T-shirts/vests",                "Apparel"),
    "8471": (12, "Computers/laptops",             "Electronics"),
    "8517": (12, "Mobile phones",                 "Electronics"),
    "9619": (12, "Sanitary napkins",              "Healthcare"),
    # 18%
    "0406": (18, "Cheese",                        "Food"),
    "1905": (18, "Bread/pastry/biscuits",         "Food"),
    "2202": (18, "Soft drinks/aerated water",     "Beverages"),
    "2402": (18, "Cigars/cigarettes",             "Tobacco"),
    "2710": (18, "Lubricants",                    "Industrial"),
    "3303": (18, "Perfumes/toilet water",         "Personal Care"),
    "3305": (18, "Shampoos/hair preparations",    "Personal Care"),
    "3401": (18, "Detergents",                    "Cleaning"),
    "3922": (18, "Plastic sanitary ware",         "Plastics"),
    "4011": (18, "Rubber tyres",                  "Automotive"),
    "7210": (18, "Flat-rolled iron/steel",        "Metals"),
    "8414": (18, "Air compressors/fans",          "Electronics"),
    "8418": (18, "Refrigerators/freezers",        "Electronics"),
    "8421": (18, "Washing machines",              "Electronics"),
    "8422": (18, "Dishwashers",                   "Electronics"),
    "8450": (18, "Washing machines (household)",  "Electronics"),
    "8516": (18, "Electric water heaters/irons",  "Electronics"),
    "9403": (18, "Furniture",                     "Furniture"),
    # 28%
    "2203": (28, "Beer",                          "Beverages"),
    "2208": (28, "Whisky/spirits",                "Beverages"),
    "2402": (28, "Cigarettes",                    "Tobacco"),
    "3303": (28, "Premium perfumes",              "Personal Care"),
    "4011": (28, "Tyres (new)",                   "Automotive"),
    "8703": (28, "Cars/automobiles",              "Automotive"),
    "8525": (28, "Cameras (digital)",             "Electronics"),
    "9504": (28, "Video games/slot machines",     "Entertainment"),
    "2523": (28, "Cement",                        "Construction"),
    "8710": (28, "Tanks/armoured vehicles",       "Defence"),
}

# Product keyword → (GST rate, HSN, category, description)
PRODUCT_KEYWORD_DB = {
    # Electronics
    "iphone":       (18, "8517", "Mobile Phones",  "Smartphones attract 18% GST under HSN 8517. Both CGST 9% + SGST 9% apply on intra-state sales."),
    "samsung":      (18, "8517", "Mobile Phones",  "Samsung phones fall under HSN 8517 at 18% GST."),
    "mobile phone": (18, "8517", "Mobile Phones",  "All mobile phones are taxed at 18% GST under HSN 8517 since July 2017."),
    "smartphone":   (18, "8517", "Mobile Phones",  "Smartphones attract 18% GST. Input Tax Credit is available for business purchases."),
    "laptop":       (18, "8471", "Computers",      "Laptops and notebooks are taxed at 18% GST under HSN 8471 (Automatic Data Processing Machines)."),
    "computer":     (18, "8471", "Computers",      "Desktop computers fall under HSN 8471 at 18% GST."),
    "tablet":       (18, "8471", "Computers",      "Tablets are classified under HSN 8471 at 18% GST."),
    "television":   (28, "8528", "Electronics",    "TVs above 32 inches attract 28% GST. Below 32 inches: 18%."),
    "tv":           (28, "8528", "Electronics",    "Televisions above 32 inches: 28% GST. 32 inches and below: 18% GST."),
    "refrigerator": (18, "8418", "Appliances",     "Refrigerators attract 18% GST under HSN 8418."),
    "fridge":       (18, "8418", "Appliances",     "Refrigerators and freezers are taxed at 18% GST under HSN 8418."),
    "washing machine": (18, "8450", "Appliances",  "Washing machines attract 18% GST under HSN 8450."),
    "air conditioner": (28, "8415", "Appliances",  "Air conditioners attract 28% GST under HSN 8415."),
    "ac":           (28, "8415", "Appliances",     "Air conditioners are in the 28% GST slab under HSN 8415."),
    "microwave":    (18, "8516", "Appliances",     "Microwave ovens attract 18% GST under HSN 8516."),
    "camera":       (28, "8525", "Electronics",    "Digital cameras attract 28% GST under HSN 8525."),
    "headphone":    (18, "8518", "Electronics",    "Headphones and earphones attract 18% GST under HSN 8518."),
    "earphone":     (18, "8518", "Electronics",    "Earbuds and earphones are taxed at 18% GST."),
    # Food & Beverages
    "rice":         (0,  "1006", "Cereals",        "Rice (unbranded) is exempt from GST (0%). Branded packaged rice attracts 5% GST."),
    "wheat":        (0,  "1001", "Cereals",        "Wheat and meslin in unpackaged form are exempt. Branded packaged wheat: 5%."),
    "milk":         (0,  "0401", "Dairy",          "Milk is exempt from GST (0%). This covers fresh, pasteurized, and UHT milk."),
    "eggs":         (0,  "0407", "Poultry",        "Eggs are completely exempt from GST (0%)."),
    "vegetables":   (0,  "0701", "Vegetables",     "Fresh vegetables are GST exempt (0%). Processed/canned vegetables: 5-12%."),
    "fruits":       (0,  "0801", "Fruits",         "Fresh fruits are GST exempt. Dried/processed fruits: 5%."),
    "sugar":        (5,  "1701", "Food",           "Sugar attracts 5% GST under HSN 1701."),
    "tea":          (5,  "0902", "Beverages",      "Tea (processed) attracts 5% GST under HSN 0902."),
    "coffee":       (5,  "0901", "Beverages",      "Coffee attracts 5% GST. Instant coffee: 12%."),
    "biscuits":     (18, "1905", "Food",           "Biscuits (all types) attract 18% GST under HSN 1905 as per 2019 amendment."),
    "bread":        (0,  "1905", "Food",           "Bread (non-sweetened) is GST exempt. Pizza bread, toast: 18%."),
    "cheese":       (18, "0406", "Dairy",          "Cheese attracts 18% GST under HSN 0406."),
    "butter":       (12, "0405", "Dairy",          "Butter attracts 12% GST under HSN 0405."),
    "soft drink":   (28, "2202", "Beverages",      "Aerated drinks and soft drinks attract 28% GST + cess under HSN 2202."),
    "cola":         (28, "2202", "Beverages",      "Cola drinks attract 28% GST as aerated beverages."),
    "beer":         (28, "2203", "Beverages",      "Beer attracts 28% GST under HSN 2203 plus additional cess."),
    "whisky":       (28, "2208", "Beverages",      "Whisky and spirits attract 28% GST plus additional cess."),
    # Clothing
    "shirt":        (12, "6205", "Apparel",        "Shirts priced above ₹1000 attract 12% GST. Below ₹1000: 5%."),
    "jeans":        (12, "6203", "Apparel",        "Jeans/trousers above ₹1000 attract 12% GST. Below ₹1000: 5%."),
    "saree":        (5,  "5007", "Textile",        "Sarees (silk/cotton) below ₹1000 attract 5% GST. Above ₹1000: 12%."),
    "shoes":        (18, "6403", "Footwear",       "Footwear above ₹1000 attracts 18% GST. Below ₹500: 5%."),
    "sneakers":     (18, "6403", "Footwear",       "Sneakers priced above ₹1000 attract 18% GST."),
    # Vehicles
    "car":          (28, "8703", "Automobiles",    "Cars attract 28% GST + cess (1-22% depending on engine size and type)."),
    "electric car": (5,  "8703", "Automobiles",    "Electric vehicles (EVs) attract only 5% GST — reduced to promote EV adoption."),
    "motorcycle":   (28, "8711", "Automobiles",    "Motorcycles attract 28% GST under HSN 8711."),
    "bicycle":      (12, "8712", "Sporting",       "Bicycles attract 12% GST under HSN 8712."),
    # Construction
    "cement":       (28, "2523", "Construction",   "Cement attracts 28% GST under HSN 2523, making it one of the highest-taxed essentials."),
    "bricks":       (5,  "6901", "Construction",   "Building bricks attract 5% GST under HSN 6901."),
    "steel":        (18, "7210", "Metals",         "Steel products attract 18% GST under Chapter 72."),
    "paint":        (18, "3209", "Construction",   "Paints attract 18% GST under HSN 3209."),
    # Personal Care
    "shampoo":      (18, "3305", "Personal Care",  "Shampoos attract 18% GST under HSN 3305."),
    "soap":         (18, "3401", "Personal Care",  "Soap (toilet/bath) attracts 18% GST under HSN 3401."),
    "toothpaste":   (18, "3306", "Personal Care",  "Toothpaste attracts 18% GST under HSN 3306."),
    "perfume":      (28, "3303", "Personal Care",  "Perfumes attract 28% GST under HSN 3303."),
    # Jewellery
    "gold":         (3,  "7108", "Precious Metals","Gold attracts 3% GST under HSN 7108. Making charges attract 5% GST separately."),
    "gold jewellery":(3, "7113", "Jewellery",      "Gold jewellery: 3% GST on metal value + 5% GST on making charges."),
    "diamond":      (3,  "7102", "Precious Stones","Diamonds attract 3% GST under HSN 7102."),
    "silver":       (3,  "7106", "Precious Metals","Silver attracts 3% GST under HSN 7106."),
    # Services (SAC codes)
    "insurance":    (18, "997137", "Financial Services", "Life and general insurance services attract 18% GST."),
    "restaurant":   (5,  "996331", "Food Services",      "Restaurant services: 5% GST (no ITC). AC restaurants: 5%."),
    "hotel":        (12, "996311", "Hospitality",        "Hotel rooms ₹1000-₹7500/night: 12% GST. Above ₹7500: 18%."),
    "flight":       (5,  "996422", "Transport",          "Economy class air travel: 5% GST. Business class: 12%."),
    "cab":          (5,  "996412", "Transport",          "Cab/taxi services attract 5% GST under SAC 996412."),
    "telecom":      (18, "998519", "Telecom",            "Telecom services (calls, data) attract 18% GST."),
    "internet":     (18, "998519", "Telecom",            "Internet services attract 18% GST under SAC 998519."),
    "education":    (0,  "999210", "Education",          "Educational services are exempt from GST (0%)."),
    "hospital":     (0,  "999311", "Healthcare",         "Healthcare/hospital services are exempt from GST (0%)."),
    "rent":         (18, "997211", "Real Estate",        "Commercial property rent attracts 18% GST if landlord is registered."),
    # Miscellaneous
    "basmati rice": (0,  "1006", "Cereals",        "Basmati rice (unbranded) is GST exempt. Branded packaged: 5%."),
    "dal":          (0,  "0713", "Pulses",         "All pulses and lentils are GST exempt (0%)."),
    "petrol":       (0,  "2710", "Fuel",           "Petrol and diesel are outside GST — taxed under central/state excise separately."),
    "diesel":       (0,  "2710", "Fuel",           "Diesel is outside the GST framework — levied under state VAT and central excise."),
    "books":        (0,  "4901", "Education",      "Printed books are fully exempt from GST (0%)."),
    "newspaper":    (0,  "4902", "Media",          "Newspapers are exempt from GST (0%)."),
    "medicines":    (12, "3004", "Pharmaceuticals","Most medicines attract 12% GST under HSN 3004. Life-saving drugs: 5%."),
    "sanitizer":    (18, "3808", "Healthcare",     "Hand sanitizers attract 18% GST under HSN 3808."),
    "mask":         (5,  "6307", "Healthcare",     "Face masks attract 5% GST under HSN 6307."),
}

SAC_COMMON = {
    "998311": (18, "IT/software services"),
    "998312": (18, "IT design services"),
    "997137": (18, "Insurance services"),
    "996331": (5,  "Restaurant (without ITC)"),
    "996311": (12, "Hotel accommodation ₹1k-₹7.5k"),
    "999210": (0,  "Educational services (exempt)"),
    "999311": (0,  "Health/hospital services (exempt)"),
    "997211": (18, "Residential renting (commercial)"),
    "996422": (5,  "Air transport (economy)"),
    "996412": (5,  "Cab/ridesharing services"),
}


# ─────────────────────────────────────────────────────────────────────────────
# GSTIN VALIDATOR  (pure math — no external service)
# ─────────────────────────────────────────────────────────────────────────────

def validate_gstin(gstin: str) -> dict:
    """
    Validate a GSTIN using the official checksum algorithm.
    Returns {"valid": bool, "reason": str, "state": str, "entity_type": str}
    """
    if not gstin:
        return {"valid": False, "reason": "GSTIN is empty"}

    g = gstin.strip().upper()

    if len(g) != 15:
        return {"valid": False, "reason": f"GSTIN must be 15 characters (got {len(g)})"}

    pattern = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z][Z][0-9A-Z]$"
    if not re.match(pattern, g):
        return {"valid": False, "reason": "GSTIN format is invalid. Expected: 2 digits + 5 alpha + 4 digits + 1 alpha + 1 alphanumeric + Z + 1 alphanumeric"}

    state_code = g[:2]
    if state_code not in GST_STATE_CODES:
        return {"valid": False, "reason": f"Invalid state code '{state_code}' in GSTIN"}

    # Luhn-like checksum for GSTIN
    CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    total = 0
    for i, ch in enumerate(g[:-1]):
        val = CHARS.index(ch)
        if i % 2 == 1:
            val *= 2
        total += val // 36 + val % 36
    check_val = (36 - (total % 36)) % 36
    expected_check = CHARS[check_val]

    if g[-1] != expected_check:
        return {
            "valid": False,
            "reason": f"Check digit mismatch: got '{g[-1]}', expected '{expected_check}'"
        }

    entity_num = int(g[12]) if g[12].isdigit() else 1
    entity_types = {1: "Proprietorship", 2: "Partnership", 4: "Private Limited",
                    5: "Public Limited", 6: "LLP", 7: "HUF", 9: "Government"}

    return {
        "valid": True,
        "reason": "GSTIN is valid — checksum verified",
        "state_code": state_code,
        "state": GST_STATE_CODES[state_code],
        "pan": g[2:12],
        "entity_number": entity_num,
        "entity_type": entity_types.get(entity_num, "Registered Business"),
        "gstin": g,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCT GST LOOKUP  (knowledge-base only — instant, no model)
# ─────────────────────────────────────────────────────────────────────────────

def lookup_product_gst(query: str) -> dict:
    """
    Look up GST rate for any product using the built-in knowledge base.
    Fuzzy keyword matching — no ML model needed.
    """
    q = query.lower().strip()

    # Direct match
    if q in PRODUCT_KEYWORD_DB:
        rate, hsn, cat, desc = PRODUCT_KEYWORD_DB[q]
        return _build_product_result(query, rate, hsn, cat, desc, base=1000)

    # Partial keyword match (longest matching key wins)
    best_key = None
    best_len = 0
    for key in PRODUCT_KEYWORD_DB:
        if key in q and len(key) > best_len:
            best_key = key
            best_len = len(key)

    if best_key:
        rate, hsn, cat, desc = PRODUCT_KEYWORD_DB[best_key]
        return _build_product_result(query, rate, hsn, cat, desc, base=1000)

    # HSN lookup
    for part in q.split():
        if part in HSN_GST_MAP:
            rate, prod_name, cat = HSN_GST_MAP[part]
            return _build_product_result(query, rate, part, cat,
                f"{prod_name} is classified under HSN {part} at {rate}% GST.", base=1000)

    # Fallback with best-guess category
    rate = _guess_rate_from_keywords(q)
    return _build_product_result(
        query, rate, "9999", "General",
        f"Based on GST rules, this product likely attracts {rate}% GST. "
        "Please verify the exact HSN code on the CBIC portal (cbic-gst.gov.in).",
        base=1000
    )


def _build_product_result(name, rate, hsn, cat, desc, base=1000):
    cgst = round(base * rate / 200, 2)
    sgst = round(base * rate / 200, 2)
    igst = round(base * rate / 100, 2)
    total = round(base + igst, 2)

    suggestions = _get_related_products(cat, name, limit=6)

    return {
        "product_name": name.title(),
        "category": cat,
        "hsn_code": hsn,
        "gst_rate": rate,
        "base_price_example": base,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "total_gst": igst,
        "total_price": total,
        "description": desc,
        "image_search_query": f"{name} product",
        "suggestions": suggestions,
        "source": "Local GST Knowledge Base",
    }


def _guess_rate_from_keywords(q: str) -> int:
    luxury = ["luxury","premium","gold","diamond","silver","car","alcohol","spirits","cigarette","tobacco","perfume","ac","air condition"]
    standard = ["service","telecom","software","insurance","hotel","restaurant","furniture","paint","steel","chemical"]
    low = ["food","grain","medicine","medical","tractor","fertilizer","agriculture"]
    exempt = ["book","newspaper","education","hospital","health","vegetable","fruit","milk","egg","meat"]
    for w in exempt:
        if w in q: return 0
    for w in low:
        if w in q: return 5
    for w in standard:
        if w in q: return 18
    for w in luxury:
        if w in q: return 28
    return 18  # most common rate


def _get_related_products(category: str, exclude: str, limit: int = 6) -> list:
    cat_lower = category.lower()
    results = []
    for key, (rate, hsn, cat, _) in PRODUCT_KEYWORD_DB.items():
        if exclude.lower() in key:
            continue
        if cat.lower() == cat_lower or any(w in cat.lower() for w in cat_lower.split()):
            results.append({"name": key.title(), "hsn": hsn, "gst_rate": rate, "category": cat})
        if len(results) >= limit:
            break
    # Fill with diverse products if not enough in category
    if len(results) < limit:
        for key, (rate, hsn, cat, _) in PRODUCT_KEYWORD_DB.items():
            if key not in [r["name"].lower() for r in results] and exclude.lower() not in key:
                results.append({"name": key.title(), "hsn": hsn, "gst_rate": rate, "category": cat})
            if len(results) >= limit:
                break
    return results[:limit]


# ─────────────────────────────────────────────────────────────────────────────
# INVOICE IMAGE ANALYZER  (local OCR + rule-based extraction)
# ─────────────────────────────────────────────────────────────────────────────

class LocalInvoiceAnalyzer:
    """
    Analyzes invoice images using local OCR (Tesseract or TrOCR).
    Falls back to rule-based text parsing if OCR is unavailable.
    """

    def __init__(self):
        self.ocr_engine = self._init_ocr()
        self.trocr_model = None
        self.trocr_processor = None

    def _init_ocr(self) -> str:
        # Try Tesseract first (fastest, best for documents)
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            logger.info("OCR engine: Tesseract")
            return "tesseract"
        except Exception:
            pass
        # Try TrOCR (transformer-based, better accuracy but slower)
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            logger.info("OCR engine: TrOCR (loading model...)")
            return "trocr"
        except Exception:
            pass
        logger.warning("No OCR engine found — using filename-only mode")
        return "none"

    def _ocr_image(self, image_path: str) -> str:
        """Extract text from image using best available OCR engine."""
        from PIL import Image
        img = Image.open(image_path).convert("RGB")

        if self.ocr_engine == "tesseract":
            import pytesseract
            # Use Indian locale config for better rupee/GST symbol handling
            custom_config = r"--oem 3 --psm 6 -l eng"
            text = pytesseract.image_to_string(img, config=custom_config)
            return text

        elif self.ocr_engine == "trocr":
            if self.trocr_model is None:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                self.trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
                self.trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
            import torch
            pixel_values = self.trocr_processor(images=img, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated_ids = self.trocr_model.generate(pixel_values)
            return self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        else:
            # No OCR available — return filename as hint
            return f"Invoice file: {Path(image_path).name}"

    def analyze(self, image_path: str) -> dict:
        """Full invoice analysis pipeline."""
        raw_text = self._ocr_image(image_path)
        logger.info(f"OCR extracted {len(raw_text)} characters")
        return extract_invoice_fields(raw_text)


def extract_invoice_fields(text: str) -> dict:
    """
    Rule-based extraction of all GST invoice fields from OCR text.
    Handles common Indian invoice formats.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    full = text.upper()

    result = {
        "seller_name": None, "seller_gstin": None, "seller_address": None,
        "buyer_name": None, "buyer_gstin": None,
        "invoice_number": None, "invoice_date": None,
        "place_of_supply": None, "order_type": "B2B",
        "e_invoice": False, "reverse_charge": "No",
        "subtotal": 0.0, "total_cgst": 0.0, "total_sgst": 0.0,
        "total_igst": 0.0, "total_tax": 0.0, "grand_total": 0.0,
        "gst_rate": "", "tax_type": "Unknown",
        "round_off": "±₹0.00", "amount_in_words": "",
        "items": [], "errors": [], "suggestions": [],
        "confidence": 72, "summary": "",
    }

    # ── GSTIN extraction ──────────────────────────────────────────
    gstin_pattern = r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z][Z][0-9A-Z])\b"
    gstins_found = re.findall(gstin_pattern, text.upper())
    if gstins_found:
        result["seller_gstin"] = gstins_found[0]
        result["gstin"] = gstins_found[0]
        if len(gstins_found) > 1:
            result["buyer_gstin"] = gstins_found[1]
    else:
        result["errors"].append("GSTIN not found in invoice")
        result["gstin"] = None

    # ── Invoice number ────────────────────────────────────────────
    inv_patterns = [
        r"(?:invoice|inv|bill)\s*(?:no|number|#|num)[.\s:]*([A-Z0-9/-]{3,20})",
        r"(?:invoice|inv)\s*([A-Z]{2,5}[/-]?[0-9]{4,10})",
        r"(?:tax invoice|gst invoice)\s*[:#]?\s*([A-Z0-9/-]{4,20})",
    ]
    for pat in inv_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            result["invoice_number"] = m.group(1).strip()
            break

    # ── Invoice date ──────────────────────────────────────────────
    date_patterns = [
        r"(?:date|dt|dated)[.\s:]*(\d{1,2}[-/. ]\w{3,9}[-/. ]\d{2,4})",
        r"(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})",
        r"(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})",
    ]
    for pat in date_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            result["invoice_date"] = m.group(1).strip()
            break

    # ── Seller name (usually first 2 lines or near GSTIN) ─────────
    for i, line in enumerate(lines[:6]):
        if len(line) > 5 and not re.match(r"^[\d\W]+$", line):
            if not any(skip in line.upper() for skip in ["INVOICE","GST","TAX","DATE","BILL"]):
                result["seller_name"] = line.title()
                break

    # ── Buyer name ────────────────────────────────────────────────
    buyer_patterns = [
        r"(?:bill\s*to|sold\s*to|buyer|customer|client)[:\s]+([A-Za-z\s&.]{3,50})",
        r"(?:to)[:\s]+([A-Za-z\s&.]{4,50})",
    ]
    for pat in buyer_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip().split("\n")[0]
            if len(candidate) > 3:
                result["buyer_name"] = candidate.title()
                break

    # ── Place of supply ───────────────────────────────────────────
    pos_m = re.search(r"place\s*of\s*supply[:\s]+([A-Za-z\s&]{3,30})", text, re.IGNORECASE)
    if pos_m:
        result["place_of_supply"] = pos_m.group(1).strip().title()
    elif result.get("seller_gstin"):
        state_code = result["seller_gstin"][:2]
        result["place_of_supply"] = GST_STATE_CODES.get(state_code, "")

    # ── Amounts extraction ────────────────────────────────────────
    def find_amount(patterns, text):
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                try:
                    return float(re.sub(r"[,\s]", "", m.group(1)))
                except Exception:
                    pass
        return 0.0

    result["total_cgst"] = find_amount([
        r"cgst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"central\s*gst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
    ], text)

    result["total_sgst"] = find_amount([
        r"sgst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"state\s*gst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
    ], text)

    result["total_igst"] = find_amount([
        r"igst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"integrated\s*gst[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
    ], text)

    result["grand_total"] = find_amount([
        r"grand\s*total[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"total\s*amount[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"net\s*amount[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
        r"total[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
    ], text)

    result["subtotal"] = find_amount([
        r"(?:taxable|sub\s*total|subtotal|basic)[^₹\d]*(?:₹|rs\.?|inr)?\s*([\d,]+\.?\d*)",
    ], text)

    # Derive totals if missing
    if result["total_cgst"] and result["total_sgst"] and not result["total_tax"]:
        result["total_tax"] = round(result["total_cgst"] + result["total_sgst"], 2)
    elif result["total_igst"]:
        result["total_tax"] = result["total_igst"]

    if not result["subtotal"] and result["grand_total"] and result["total_tax"]:
        result["subtotal"] = round(result["grand_total"] - result["total_tax"], 2)

    # Tax type
    if result["total_igst"] > 0:
        result["tax_type"] = "IGST"
    elif result["total_cgst"] > 0 or result["total_sgst"] > 0:
        result["tax_type"] = "CGST_SGST"

    # GST rate detection
    rate_m = re.search(r"(?:gst|tax)[\s@]*(?:rate|@)\s*(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
    if rate_m:
        result["gst_rate"] = rate_m.group(1)

    # E-invoice / IRN
    if re.search(r"\b(irn|e-invoice|einvoice)\b", text, re.IGNORECASE):
        result["e_invoice"] = True

    # Reverse charge
    if re.search(r"reverse\s*charge", text, re.IGNORECASE):
        result["reverse_charge"] = "Applicable"

    # Amount in words
    words_m = re.search(r"(?:rupees?|amount\s*in\s*words?)[:\s]+([A-Za-z\s,]+only)", text, re.IGNORECASE)
    if words_m:
        result["amount_in_words"] = words_m.group(1).strip().title()

    # Line items extraction
    result["items"] = extract_line_items(text)

    # Seller state from GSTIN
    if result.get("seller_gstin"):
        code = result["seller_gstin"][:2]
        result["seller_state"] = GST_STATE_CODES.get(code, "Unknown")
    else:
        result["seller_state"] = "Unknown"

    # Confidence boost based on fields found
    found = sum([
        bool(result.get("seller_gstin")),
        bool(result.get("invoice_number")),
        bool(result.get("invoice_date")),
        result["grand_total"] > 0,
        result["total_tax"] > 0,
        bool(result.get("seller_name")),
        len(result["items"]) > 0,
    ])
    result["confidence"] = min(95, 50 + found * 7)

    # Suggestions
    if not result.get("seller_gstin"):
        result["suggestions"].append("Add GSTIN of supplier on the invoice")
    if not result.get("invoice_number"):
        result["suggestions"].append("Add a unique invoice serial number")
    if not result.get("place_of_supply"):
        result["suggestions"].append("Mention place of supply to determine IGST vs CGST/SGST")

    result["summary"] = (
        f"Invoice analyzed using local OCR. "
        f"Found {len(result['items'])} line item(s). "
        f"GSTIN: {'detected' if result.get('seller_gstin') else 'not found'}. "
        f"Grand total: ₹{result['grand_total']}."
    )

    return result


def extract_line_items(text: str) -> list:
    """Extract line items from OCR text using pattern matching."""
    items = []
    lines = text.splitlines()

    # Pattern: description | qty | rate | amount (common tabular format)
    row_pattern = re.compile(
        r"^(.{5,40}?)\s{2,}"     # description
        r"(\d+(?:\.\d+)?)\s{2,}" # quantity
        r"([\d,]+(?:\.\d+)?)\s{2,}" # unit price
        r"([\d,]+(?:\.\d+)?)\s*$"   # total
    )

    hsn_pattern = re.compile(r"\b(\d{4,8})\b")

    for line in lines:
        m = row_pattern.match(line.strip())
        if m:
            desc = m.group(1).strip()
            qty_str = m.group(2)
            price_str = re.sub(r",", "", m.group(3))
            total_str = re.sub(r",", "", m.group(4))

            try:
                qty = float(qty_str)
                price = float(price_str)
                total = float(total_str)
            except ValueError:
                continue

            # Skip header rows
            if any(h in desc.upper() for h in ["DESCRIPTION","ITEM","PRODUCT","SL.","SR.","NO."]):
                continue

            # Try to find HSN code near this line
            hsn_m = hsn_pattern.search(line)
            hsn_code = hsn_m.group(1) if hsn_m else "—"

            # Try to detect GST rate
            gst_m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
            gst_rate = int(float(gst_m.group(1))) if gst_m else 18

            taxable = round(qty * price, 2)
            gst_amt = round(taxable * gst_rate / 100, 2)

            items.append({
                "description": desc,
                "hsn_code": hsn_code,
                "quantity": qty,
                "unit_price": price,
                "discount": 0.0,
                "taxable_amount": taxable,
                "gst_rate": gst_rate,
                "gst_type": "IGST",
                "cgst": round(gst_amt / 2, 2),
                "sgst": round(gst_amt / 2, 2),
                "igst": gst_amt,
                "total": total,
            })

    return items


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON  (lazy-load to avoid slow startup)
# ─────────────────────────────────────────────────────────────────────────────

_analyzer = None

def get_analyzer() -> LocalInvoiceAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = LocalInvoiceAnalyzer()
    return _analyzer


def analyze_invoice_local(image_path: str) -> dict:
    """Main entry point: analyze an invoice image without any API key."""
    return get_analyzer().analyze(image_path)