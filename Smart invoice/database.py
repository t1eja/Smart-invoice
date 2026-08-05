import sqlite3
import os
from datetime import datetime

# ─── PATH ───────────────────────────────────────────────
# invoices.db will be created automatically in your root folder
DB_PATH = os.path.join(os.path.dirname(__file__), "invoices.db")


# ─── INIT ───────────────────────────────────────────────
def init_db():
    """
    Called once when app.py starts.
    Creates the invoices table if it doesn't exist yet.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS invoices (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            seller_name   TEXT,
            buyer_name    TEXT,
            gstin         TEXT,
            gstin_valid   INTEGER,          -- 1 = valid, 0 = invalid, NULL = unknown
            invoice_number TEXT,
            invoice_date  TEXT,
            grand_total   REAL DEFAULT 0,
            total_tax     REAL DEFAULT 0,
            gst_rate      REAL DEFAULT 0,
            item_count    INTEGER DEFAULT 0,
            confidence    TEXT DEFAULT 'low',  -- high / medium / low
            summary       TEXT,
            errors        TEXT,              -- stored as comma-separated string
            suggestions   TEXT,             -- stored as comma-separated string
            created_at    TEXT              -- timestamp
        )
    """)

    conn.commit()
    conn.close()


# ─── SAVE ───────────────────────────────────────────────
def save_invoice(result: dict, gstin_valid: bool = None):
    """
    Saves one invoice scan to the database.

    Call this from app.py after Claude returns the result:
        save_invoice(result, gstin_valid=True)

    Args:
        result      : the dict returned by ai_analyzer.py
        gstin_valid : True/False/None based on gst_validator.py check
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Convert gstin_valid to 1 / 0 / None
    if gstin_valid is True:
        valid_int = 1
    elif gstin_valid is False:
        valid_int = 0
    else:
        valid_int = None

    # Flatten list fields to comma-separated strings for storage
    errors      = ", ".join(result.get("errors", []))      if isinstance(result.get("errors"), list)      else str(result.get("errors", ""))
    suggestions = ", ".join(result.get("suggestions", [])) if isinstance(result.get("suggestions"), list) else str(result.get("suggestions", ""))

    # Count line items
    items = result.get("items", result.get("line_items", []))
    item_count = len(items) if isinstance(items, list) else 0

    cursor.execute("""
        INSERT INTO invoices (
            seller_name, buyer_name, gstin, gstin_valid,
            invoice_number, invoice_date,
            grand_total, total_tax, gst_rate, item_count,
            confidence, summary, errors, suggestions, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        result.get("seller_name", "Unknown"),
        result.get("buyer_name", ""),
        result.get("gstin", ""),
        valid_int,
        result.get("invoice_number", ""),
        result.get("invoice_date", ""),
        float(result.get("grand_total", 0) or 0),
        float(result.get("total_tax",   0) or 0),
        float(result.get("gst_rate",    0) or 0),
        item_count,
        result.get("confidence", "low"),
        result.get("summary", ""),
        errors,
        suggestions,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# ─── GET ALL ─────────────────────────────────────────────
def get_all_invoices():
    """
    Returns all invoice records — newest first.
    Used by the /history page.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # lets you access columns by name: row["seller_name"]
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM invoices ORDER BY id DESC")
    rows = [dict(row) for row in cursor.fetchall()]

    conn.close()
    return rows


# ─── DELETE ONE ──────────────────────────────────────────
def delete_invoice(record_id: int):
    """
    Deletes a single invoice by its ID.
    Called when user clicks ✕ in the history table.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM invoices WHERE id = ?", (record_id,))

    conn.commit()
    conn.close()


# ─── DASHBOARD STATS ─────────────────────────────────────
def get_dashboard_stats():
    """
    Returns aggregated stats for the /dashboard page.

    Returns a dict with:
        total_invoices, total_amount, total_gst, avg_invoice,
        valid_count, invalid_count,
        conf_high, conf_med, conf_low,
        months[], monthly_totals[], monthly_gst[],
        recent  (last 5 records)
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # ── Totals ──
    cursor.execute("""
        SELECT
            COUNT(*)            AS total_invoices,
            SUM(grand_total)    AS total_amount,
            SUM(total_tax)      AS total_gst,
            AVG(grand_total)    AS avg_invoice
        FROM invoices
    """)
    totals = dict(cursor.fetchone())

    # ── GSTIN validity counts ──
    cursor.execute("SELECT COUNT(*) FROM invoices WHERE gstin_valid = 1")
    valid_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM invoices WHERE gstin_valid = 0")
    invalid_count = cursor.fetchone()[0]

    # ── Confidence counts ──
    cursor.execute("SELECT COUNT(*) FROM invoices WHERE confidence = 'high'")
    conf_high = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM invoices WHERE confidence = 'medium'")
    conf_med = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM invoices WHERE confidence = 'low'")
    conf_low = cursor.fetchone()[0]

    # ── Monthly breakdown (last 6 months) ──
    cursor.execute("""
        SELECT
            strftime('%b %Y', created_at)  AS month,
            SUM(grand_total)               AS total,
            SUM(total_tax)                 AS gst
        FROM invoices
        GROUP BY strftime('%Y-%m', created_at)
        ORDER BY strftime('%Y-%m', created_at) DESC
        LIMIT 6
    """)
    monthly_rows = cursor.fetchall()
    monthly_rows = list(reversed(monthly_rows))   # oldest → newest

    months         = [r["month"]  for r in monthly_rows]
    monthly_totals = [round(r["total"] or 0, 2) for r in monthly_rows]
    monthly_gst    = [round(r["gst"]   or 0, 2) for r in monthly_rows]

    # ── Recent 5 scans ──
    cursor.execute("SELECT * FROM invoices ORDER BY id DESC LIMIT 5")
    recent = [dict(r) for r in cursor.fetchall()]

    conn.close()

    # ── Percentage helpers for progress bars ──
    total = totals["total_invoices"] or 1   # avoid division by zero
    conf_high_pct   = round(conf_high   / total * 100)
    conf_med_pct    = round(conf_med    / total * 100)
    conf_low_pct    = round(conf_low    / total * 100)
    valid_pct       = round(valid_count / total * 100)
    invalid_pct     = round(invalid_count / total * 100)

    return {
        "total_invoices" : totals["total_invoices"] or 0,
        "total_amount"   : round(totals["total_amount"] or 0, 2),
        "total_gst"      : round(totals["total_gst"]    or 0, 2),
        "avg_invoice"    : round(totals["avg_invoice"]  or 0, 2),

        "valid_count"    : valid_count,
        "invalid_count"  : invalid_count,

        "conf_high"      : conf_high,
        "conf_med"       : conf_med,
        "conf_low"       : conf_low,
        "conf_high_pct"  : conf_high_pct,
        "conf_med_pct"   : conf_med_pct,
        "conf_low_pct"   : conf_low_pct,
        "valid_pct"      : valid_pct,
        "invalid_pct"    : invalid_pct,

        "months"         : months,
        "monthly_totals" : monthly_totals,
        "monthly_gst"    : monthly_gst,

        "recent"         : recent,
    }