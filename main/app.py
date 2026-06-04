"""
Invoice Extraction Web App
--------------------------
Localhost web app with file upload, invoice processing, and chat interface.

Run:
    ./venv/bin/python3 app.py

Then open: http://localhost:5000
"""

import os
import json
import base64
import sqlite3
import logging
import anthropic
from concurrent.futures import ThreadPoolExecutor, as_completed

from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file, Response, stream_with_context
from werkzeug.utils import secure_filename
from pdf2image import convert_from_path
from io import BytesIO
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
import text_extractor

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("invoice_app")

# ── App Setup ──────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Always resolve paths relative to this file's location, not the cwd
BASE_DIR = Path(__file__).parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

PREVIEWS_FOLDER = BASE_DIR / "static" / "previews"
PREVIEWS_FOLDER.mkdir(parents=True, exist_ok=True)

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_FILE = DATA_DIR / "results.db"

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "tiff", "bmp", "webp"}

MODEL = "claude-sonnet-4-5"



# ── Database ───────────────────────────────────────────────────────────────────

def init_db():
    """Create the invoices table if it doesn't exist."""
    with sqlite3.connect(DB_FILE) as conn:
        # WAL mode allows concurrent reads and writes from multiple threads
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS invoices (
                id                TEXT PRIMARY KEY,
                source_file       TEXT,
                invoice_number    TEXT,
                invoice_date      TEXT,
                supplier_name     TEXT,
                total_amount      REAL,
                currency          TEXT,
                currency_inferred INTEGER,
                document_type     TEXT,
                document_language TEXT,
                confidence        REAL,
                notes             TEXT,
                extraction_method TEXT,
                page_count        INTEGER,
                preview_urls      TEXT,
                processed_at      TEXT
            )
        """)
        # Indexes for common query/filter patterns
        conn.execute("CREATE INDEX IF NOT EXISTS idx_supplier ON invoices(supplier_name)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_date ON invoices(invoice_date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_currency ON invoices(currency)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_method ON invoices(extraction_method)")
        # Chat message persistence
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a sqlite3.Row to a plain dict, deserialising stored JSON fields."""
    r = dict(row)
    r["currency_inferred"] = bool(r.get("currency_inferred"))
    r["preview_urls"] = json.loads(r.get("preview_urls") or "[]")
    return r


def db_insert(result: dict):
    """Insert or replace a single invoice result."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO invoices
                (id, source_file, invoice_number, invoice_date, supplier_name,
                 total_amount, currency, currency_inferred, document_type,
                 document_language, confidence, notes, extraction_method,
                 page_count, preview_urls, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result.get("id"),
            result.get("source_file"),
            result.get("invoice_number"),
            result.get("invoice_date"),
            result.get("supplier_name"),
            result.get("total_amount"),
            result.get("currency"),
            1 if result.get("currency_inferred") else 0,
            result.get("document_type"),
            result.get("document_language"),
            result.get("confidence"),
            result.get("notes"),
            result.get("extraction_method"),
            result.get("page_count"),
            json.dumps(result.get("preview_urls", [])),
            result.get("processed_at"),
        ))
        conn.commit()


def db_get_all() -> list:
    """Return all invoices ordered by processing time (oldest first)."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM invoices ORDER BY processed_at"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def db_delete(result_id: str) -> bool:
    """Delete one invoice by id. Returns True if a row was removed."""
    with sqlite3.connect(DB_FILE) as conn:
        cur = conn.execute("DELETE FROM invoices WHERE id = ?", (result_id,))
        conn.commit()
        return cur.rowcount > 0


def db_clear():
    """Delete all invoices."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM invoices")
        conn.commit()


def db_count() -> int:
    with sqlite3.connect(DB_FILE) as conn:
        return conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]


# ── Chat DB helpers ────────────────────────────────────────────────────────────

def chat_append(role: str, content: str):
    """Persist a single chat message."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            "INSERT INTO chat_messages (role, content, created_at) VALUES (?, ?, ?)",
            (role, content, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()


def chat_get_all() -> list:
    """Return all chat messages as a list of {role, content} dicts."""
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            "SELECT role, content FROM chat_messages ORDER BY id"
        ).fetchall()
    return [{"role": r[0], "content": r[1]} for r in rows]


def chat_clear():
    """Delete all chat messages."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM chat_messages")
        conn.commit()


# ── Migration: import legacy JSON file if present ─────────────────────────────

def _migrate_json_to_db():
    legacy = DATA_DIR / "results.json"
    if not legacy.exists():
        return
    try:
        records = json.loads(legacy.read_text(encoding="utf-8"))
        for r in records:
            db_insert(r)
        legacy.rename(DATA_DIR / "results.json.bak")
        log.info("Migrated %d record(s) from results.json → SQLite.", len(records))
    except Exception as e:
        log.warning("Migration warning: %s", e)


# ── Initialise on startup ──────────────────────────────────────────────────────

init_db()
_migrate_json_to_db()


# ── Prompts ────────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are an expert invoice data extraction system.

Analyze this invoice image and extract the following fields. Return ONLY valid JSON — no explanation, no markdown, no code fences.

Fields to extract:
- invoice_number: The unique invoice/order/PO identifier
- invoice_date: The date the invoice was issued (use ISO format YYYY-MM-DD if possible)
  Date extraction rules — follow these strictly:
  1. Read the raw date string exactly as written (e.g. "3/6/2026", "06-03-2026", "March 6 2026").
  2. Identify each component: day, month, year. The 4-digit number is always the year.
  3. For short formats like D/M/YYYY or M/D/YYYY: the two 1-2 digit numbers are day and month.
     A number > 12 must be the day (since months only go to 12). If both are ≤ 12, assume D/M/YYYY
     unless the document is clearly from a US company (then M/D/YYYY).
  4. Self-check: convert back mentally — does your ISO result match the raw string you read?
     If "3/6/2026" → you write 2026-06-03, verify: day=3 ✓ month=6 ✓ year=2026 ✓.
  5. If you are uncertain about any digit (e.g. handwriting is ambiguous), write the raw string
     in the notes field and use null for invoice_date rather than guessing.
- supplier_name: The name of the company or person who issued the invoice (translated to English)
- total_amount: The final total amount due (numeric value only, no currency symbols)
- currency: The currency code (USD, EUR, GBP, CNY, etc.) — infer from context if not explicitly stated
- currency_inferred: true if currency was inferred from context, false if explicitly stated in the document
- document_type: What kind of document this is (e.g. "invoice", "purchase_order", "remittance_advice")
- document_language: The language the document is written in (e.g. "English", "Chinese", "German")
- confidence: Your confidence in the extraction from 0.0 to 1.0
- notes: Any issues, missing fields, or observations (empty string if none)

Rules:
- If a field is not found or not applicable, use null
- ALL extracted text values must be in English regardless of the document language
- For non-English documents: translate supplier names, document types, and any other text fields into English
- Never guess — if you are not sure, use null and note it

How to find total_amount (apply this reasoning for ANY language or format):
- The total is the final amount the buyer must pay. It is always AFTER all taxes have been added.
- It is typically the LARGEST single amount on the document and appears LAST in the amount summary section.
- It is NEVER a tax amount, VAT amount, GST amount, or subtotal on its own — those are components that ADD UP to the total.
- If you see a sequence of amounts (subtotal → tax → total), always take the LAST one in that sequence.
- If amounts are presented in a summary block, the total is the bottom-most or most prominently labelled final figure.
- For documents with line items: the total is NOT the sum of unit prices — it is the sum of extended/line totals, plus any tax.
- For remittance advice with multiple invoices: sum all the net payment amounts across every listed invoice row.
- When in doubt between two candidate amounts, choose the larger one and note your reasoning.

Currency inference rules (use when currency is not explicitly printed):
- US addresses (states like TX, NY, CA etc.) or US companies → USD
- UK addresses, postcodes (e.g. AB4, DH9), or GB VAT numbers → GBP
- Eurozone country addresses → EUR
- Chinese text or Chinese addresses → CNY
- Price symbols: $ → USD, £ → GBP, € → EUR, ¥ → CNY or JPY
- If you infer currency, set currency_inferred to true and mention reasoning in notes
- Only use null if there is genuinely no way to determine the currency

Return ONLY a JSON object — no markdown, no explanation."""


def build_chat_prompt(question: str, results: list) -> str:
    data_summary = json.dumps(results, indent=2, ensure_ascii=False)
    return f"""You are a helpful assistant that answers questions about extracted invoice data.

Here is the invoice data that has been extracted:

{data_summary}

Answer the user's question based on this data. Be concise and specific.
If you perform calculations, show the working briefly.
If the data doesn't contain enough information to answer, say so clearly.

User question: {question}"""


# ── Helper Functions ───────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.standard_b64encode(buffer.getvalue()).decode("utf-8")


def extract_from_images(client, images_b64: list, filename: str) -> dict:
    raw = ""
    try:
        content = []
        for i, image_b64 in enumerate(images_b64):
            if len(images_b64) > 1:
                content.append({"type": "text", "text": f"Page {i + 1} of {len(images_b64)}:"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": image_b64},
            })
        content.append({"type": "text", "text": EXTRACTION_PROMPT})

        message = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": content}],
        )

        raw = message.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        result = json.loads(raw)
        result["source_file"] = filename
        result["page_count"] = len(images_b64)
        return result

    except json.JSONDecodeError as e:
        return {
            "source_file": filename, "page_count": len(images_b64),
            "invoice_number": None, "invoice_date": None, "supplier_name": None,
            "total_amount": None, "currency": None, "currency_inferred": None,
            "document_type": None, "document_language": None,
            "confidence": 0.0, "notes": f"JSON parse error: {e} | Raw: {raw[:200]}"
        }
    except Exception as e:
        return {
            "source_file": filename, "page_count": len(images_b64),
            "invoice_number": None, "invoice_date": None, "supplier_name": None,
            "total_amount": None, "currency": None, "currency_inferred": None,
            "document_type": None, "document_language": None,
            "confidence": 0.0, "notes": f"Extraction error: {e}"
        }


def save_previews(images, filename_stem: str) -> list:
    """Save page images to static/previews and return their URLs."""
    urls = []
    for i, img in enumerate(images):
        preview_name = f"{filename_stem}_page{i+1}.png"
        preview_path = PREVIEWS_FOLDER / preview_name
        img.save(str(preview_path), format="PNG", optimize=True)
        urls.append(f"/static/previews/{preview_name}")
    return urls


def process_file(client, file_path: Path) -> dict:
    """
    Tiered extraction:
      Tier 1 — text + regex (fast, free)
      Tier 2 — Claude vision (fallback for scanned/foreign/handwritten docs)
    Always generates preview images for the UI regardless of which tier is used.
    """
    suffix = file_path.suffix.lower()
    stem = file_path.stem.replace(" ", "_")

    log.info("Processing file: %s", file_path.name)

    if suffix == ".pdf":
        images = convert_from_path(str(file_path), dpi=200)

        # ── Tier 1 ──────────────────────────────────────────────────────────
        result = text_extractor.extract(file_path)
        if result["confidence"] >= text_extractor.CONFIDENCE_THRESHOLD:
            result["extraction_method"] = "text+regex"
            result["preview_urls"] = save_previews(images, stem)
            log.info(
                "[Tier 1] %s → supplier=%s inv=%s total=%s %s conf=%.0f%%",
                file_path.name, result.get("supplier_name"), result.get("invoice_number"),
                result.get("total_amount"), result.get("currency", ""),
                (result.get("confidence") or 0) * 100,
            )
            return result

        # ── Tier 2 ──────────────────────────────────────────────────────────
        log.info(
            "[Tier 1 ✗] %s — confidence %.0f%% below threshold, escalating to AI vision",
            file_path.name, (result.get("confidence") or 0) * 100,
        )
        images_b64 = [image_to_base64(img) for img in images]
        result = extract_from_images(client, images_b64, file_path.name)
        result["extraction_method"] = "ai_vision"

    else:
        from PIL import Image
        image = Image.open(file_path)
        images = [image]
        images_b64 = [image_to_base64(image)]
        result = extract_from_images(client, images_b64, file_path.name)
        result["extraction_method"] = "ai_vision"

    log.info(
        "[Tier 2] %s → supplier=%s inv=%s total=%s %s conf=%.0f%%",
        file_path.name, result.get("supplier_name"), result.get("invoice_number"),
        result.get("total_amount"), result.get("currency", ""),
        (result.get("confidence") or 0) * 100,
    )
    result["preview_urls"] = save_previews(images, stem)
    return result


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    results = db_get_all()
    chat = chat_get_all()
    return render_template(
        "index.html",
        initial_results=json.dumps(results),
        initial_chat=json.dumps(chat),
    )


@app.route("/upload", methods=["POST"])
def upload():
    api_key = request.headers.get("X-API-Key") or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "No API key provided"}), 401

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files provided"}), 400

    saved = []
    for file in files:
        if file.filename == "" or not allowed_file(file.filename):
            continue
        filename = secure_filename(file.filename)
        save_path = UPLOAD_FOLDER / filename
        file.save(save_path)
        saved.append((filename, save_path))

    log.info("Upload request: %d file(s)", len(saved))
    client = anthropic.Anthropic(api_key=api_key)
    total = len(saved)

    # How many files to process in parallel.
    # Tier-1 is CPU-bound (pdfplumber); Tier-2 is network I/O (Anthropic API).
    # Both benefit from threading — I/O especially, since threads can overlap API wait time.
    MAX_WORKERS = min(4, total)

    def _process_one(idx: int, filename: str, save_path: Path) -> dict:
        """Process a single file and clean up the temp upload afterwards."""
        try:
            return process_file(client, save_path)
        except Exception as e:
            log.error("Error processing %s: %s", filename, e, exc_info=True)
            return {
                "source_file": filename, "confidence": 0.0,
                "notes": str(e), "extraction_method": "error"
            }
        finally:
            if save_path.exists():
                save_path.unlink()

    def generate():
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all files immediately so they start processing in parallel
            futures = {
                executor.submit(_process_one, idx, filename, save_path): idx
                for idx, (filename, save_path) in enumerate(saved)
            }

            completed = 0
            for future in as_completed(futures):
                idx = futures[future]
                result = future.result()   # exception already caught inside _process_one

                completed += 1
                result["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result["id"] = f"{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{idx}"

                db_insert(result)
                log.info("Completed %d/%d: %s", completed, total, result.get("source_file"))

                payload = json.dumps({
                    "result": result,
                    "progress": {"done": completed, "total": total}
                })
                yield payload + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson")


@app.route("/results", methods=["GET"])
def get_results():
    return jsonify({"results": db_get_all()})


@app.route("/stats", methods=["GET"])
def get_stats():
    """Aggregate statistics across all processed invoices."""
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM invoices").fetchall()

    results = [_row_to_dict(r) for r in rows]
    total_count = len(results)

    if total_count == 0:
        return jsonify({"total_invoices": 0})

    tier1 = sum(1 for r in results if r.get("extraction_method") == "text+regex")
    tier2 = total_count - tier1
    avg_confidence = round(
        sum(r.get("confidence") or 0 for r in results) / total_count, 3
    )

    return jsonify({
        "total_invoices": total_count,
        "tier1_count": tier1,
        "tier2_count": tier2,
        "tier1_pct": round(tier1 / total_count * 100, 1),
        "avg_confidence": avg_confidence,
    })


@app.route("/clear", methods=["POST"])
def clear_results():
    db_clear()
    chat_clear()
    for f in PREVIEWS_FOLDER.glob("*.png"):
        f.unlink(missing_ok=True)
    return jsonify({"status": "cleared"})


@app.route("/chat/clear", methods=["POST"])
def clear_chat():
    chat_clear()
    return jsonify({"status": "cleared"})


@app.route("/delete/<result_id>", methods=["DELETE"])
def delete_result(result_id):
    if db_delete(result_id):
        return jsonify({"status": "deleted"})
    return jsonify({"error": "Not found"}), 404


def normalise_date(raw: str) -> str:
    """Parse any date string and return a uniform DD/MM/YYYY format for Excel."""
    if not raw:
        return raw
    formats = [
        "%Y-%m-%d",          # 2026-03-06
        "%d/%m/%Y",          # 06/03/2026
        "%m/%d/%Y",          # 3/6/2026  (US)
        "%B %d, %Y",         # March 6, 2026
        "%B %d %Y",          # March 6 2026
        "%d %B %Y",          # 6 March 2026
        "%d-%m-%Y",          # 06-03-2026
        "%d.%m.%Y",          # 06.03.2026
    ]
    for fmt in formats:
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%d/%m/%Y")
        except ValueError:
            continue
    return raw  # leave unparseable values as-is


@app.route("/export/simple", methods=["GET"])
def export_excel_simple():
    """Export only the five mandatory fields — matches the assignment's expected output."""
    results = db_get_all()
    if not results:
        return jsonify({"error": "No results to export"}), 400

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted Invoices"

    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    headers = ["Invoice Number", "Invoice Date", "Supplier Name", "Total Amount", "Currency"]
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 20

    for row_idx, result in enumerate(results, start=2):
        values = [
            result.get("invoice_number"),
            normalise_date(result.get("invoice_date")),
            result.get("supplier_name"),
            result.get("total_amount"),
            result.get("currency"),
        ]
        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            cell.alignment = Alignment(vertical="center")

    for col, width in enumerate([20, 14, 28, 14, 10], start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width
    ws.freeze_panes = "A2"

    output = BytesIO()
    wb.save(output)
    output.seek(0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=f"invoices_{timestamp}.xlsx",
    )


@app.route("/export", methods=["GET"])
def export_excel():
    results = db_get_all()
    if not results:
        return jsonify({"error": "No results to export"}), 400

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted Invoices"

    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    headers = [
        "Source File", "Pages", "Method", "Language", "Document Type", "Invoice Number",
        "Invoice Date", "Supplier Name", "Total Amount", "Currency",
        "Currency Inferred", "Confidence", "Notes"
    ]
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 20

    for row_idx, result in enumerate(results, start=2):
        confidence = result.get("confidence", 0)
        if confidence >= 0.8:
            row_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        elif confidence >= 0.5:
            row_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
        else:
            row_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

        values = [
            result.get("source_file"),
            result.get("page_count", 1),
            result.get("extraction_method"),
            result.get("document_language"),
            result.get("document_type"),
            result.get("invoice_number"),
            normalise_date(result.get("invoice_date")),
            result.get("supplier_name"),
            result.get("total_amount"),
            result.get("currency"),
            "Yes" if result.get("currency_inferred") else "No",
            f"{confidence:.0%}",
            result.get("notes"),
        ]
        for col, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col, value=value)
            cell.fill = row_fill
            cell.alignment = Alignment(vertical="center", wrap_text=True)

    col_widths = [32, 7, 14, 12, 18, 18, 14, 25, 14, 10, 16, 12, 45]
    for col, width in enumerate(col_widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width
    ws.freeze_panes = "A2"

    output = BytesIO()
    wb.save(output)
    output.seek(0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"invoices_{timestamp}.xlsx"

    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=filename,
    )


@app.route("/chat", methods=["POST"])
def chat():
    api_key = request.headers.get("X-API-Key") or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "No API key provided"}), 401

    results = db_get_all()
    if not results:
        return jsonify({"answer": "No invoices have been processed yet. Please upload some invoice files first."}), 200

    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    client = anthropic.Anthropic(api_key=api_key)

    # Load full history from DB, inject the data-rich prompt only for the first message
    history = chat_get_all()
    chat_append("user", question)

    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": question})
    if messages:
        messages[0] = {"role": "user", "content": build_chat_prompt(messages[0]["content"], results)}

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=messages,
        )
        answer = response.content[0].text.strip()
        chat_append("assistant", answer)
        return jsonify({"answer": answer})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("=" * 55)
    log.info("  Invoice Extraction Web App")
    log.info("  Database: %s", DB_FILE)
    log.info("  Open: http://localhost:5000")
    log.info("=" * 55)
    app.run(debug=True, port=5000)
