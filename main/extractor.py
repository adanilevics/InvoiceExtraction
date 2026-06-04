"""
Invoice Data Extraction System
--------------------------------
Universal invoice extractor using Claude Vision API.

Approach:
  - Convert every PDF page to an image (handles scanned, handwritten, foreign-language docs)
  - Send each image to Claude with a structured prompt
  - Return clean JSON for every invoice
  - Save all results to Excel + JSON

Usage:
  python extractor.py --folder ../1lvl
  python extractor.py --folder ../2lvl
  python extractor.py --folder ../3lvl
  python extractor.py --folder ../1lvl ../2lvl ../3lvl   (all at once)
"""

import os
import sys
import json
import base64
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

import anthropic
from pdf2image import convert_from_path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
import text_extractor


# ── Configuration ─────────────────────────────────────────────────────────────

MODEL = "claude-sonnet-4-5"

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
- currency: The currency code (USD, EUR, GBP, CNY, etc.) — infer from context if not explicitly stated (see rules below)
- currency_inferred: true if currency was inferred from context, false if explicitly stated in the document
- document_type: What kind of document this is (e.g. "invoice", "purchase_order", "remittance_advice")
- document_language: The language the document is written in (e.g. "English", "Chinese", "German")
- confidence: Your confidence in the extraction from 0.0 to 1.0
- notes: Any issues, missing fields, or observations (empty string if none)

Rules:
- If a field is not found or not applicable, use null
- For total_amount use the final/grand total, not subtotals
- If the document contains multiple invoices (e.g. remittance advice), extract the overall total and note it
- ALL extracted text values must be in English regardless of the document's language
- For non-English documents: translate supplier names, document types, and any other text fields into English
- Identify the document language and set document_language accordingly
- Never guess — if you are not sure, use null and note it

Currency inference rules (use these when currency is not explicitly printed):
- US addresses (states like TX, NY, CA etc.) or US companies → USD
- UK addresses, postcodes (e.g. AB4, DH9), or GB VAT numbers → GBP
- Eurozone country addresses (Germany, France, Netherlands, etc.) → EUR
- Chinese text or Chinese addresses → CNY
- Price symbols in the document: $ → USD, £ → GBP, € → EUR, ¥ → CNY or JPY
- If you infer the currency, set currency_inferred to true and mention your reasoning in notes
- Only use null if there is genuinely no way to determine the currency

Return format (strict JSON):
{
  "invoice_number": "...",
  "invoice_date": "...",
  "supplier_name": "...",
  "total_amount": ...,
  "currency": "...",
  "document_type": "...",
  "confidence": ...,
  "notes": "..."
}"""


# ── Core Functions ─────────────────────────────────────────────────────────────

def pdf_to_images(pdf_path: Path) -> list:
    """Convert a PDF file to a list of PIL images (one per page)."""
    images = convert_from_path(str(pdf_path), dpi=200)
    return images


def image_to_base64(image) -> str:
    """Convert a PIL image to a base64-encoded PNG string."""
    from io import BytesIO
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.standard_b64encode(buffer.getvalue()).decode("utf-8")


def extract_from_images(client: anthropic.Anthropic, images_b64: list[str], filename: str) -> dict:
    """
    Send one or more pages to Claude as a single request and get structured invoice data back.
    All pages belong to the same document and are treated as one unit.
    """
    raw = ""
    try:
        # Build content: all pages as images first, then the prompt at the end
        content = []
        for i, image_b64 in enumerate(images_b64):
            if len(images_b64) > 1:
                content.append({"type": "text", "text": f"Page {i + 1} of {len(images_b64)}:"})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_b64,
                },
            })
        content.append({"type": "text", "text": EXTRACTION_PROMPT})

        message = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": content}],
        )

        raw = message.content[0].text.strip()

        # Strip markdown code fences if model adds them despite instructions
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
            "source_file": filename,
            "page_count": len(images_b64),
            "invoice_number": None,
            "invoice_date": None,
            "supplier_name": None,
            "total_amount": None,
            "currency": None,
            "currency_inferred": None,
            "document_type": None,
            "confidence": 0.0,
            "notes": f"JSON parse error: {e} | Raw response: {raw[:200]}"
        }
    except Exception as e:
        return {
            "source_file": filename,
            "page_count": len(images_b64),
            "invoice_number": None,
            "invoice_date": None,
            "supplier_name": None,
            "total_amount": None,
            "currency": None,
            "currency_inferred": None,
            "document_type": None,
            "confidence": 0.0,
            "notes": f"Extraction error: {e}"
        }


def process_file(client: anthropic.Anthropic, file_path: Path) -> Optional[dict]:
    """
    Process a single invoice file using a tiered approach:
      Tier 1 — text extraction + regex (fast, free, no API call)
      Tier 2 — Claude vision (fallback for scanned/handwritten/foreign docs)
    """
    suffix = file_path.suffix.lower()
    print(f"  Processing: {file_path.name}")

    if suffix == ".pdf":
        # ── Tier 1: try text + regex first ──────────────────────────────────
        result = text_extractor.extract(file_path)
        method = "text+regex"

        if result["confidence"] >= text_extractor.CONFIDENCE_THRESHOLD:
            print(f"    → [Tier 1 ✓] {result.get('supplier_name', 'N/A')} | "
                  f"{result.get('invoice_number', 'N/A')} | "
                  f"{result.get('total_amount', 'N/A')} {result.get('currency', '')} | "
                  f"confidence: {result.get('confidence', 0):.0%}")
            return result

        # ── Tier 2: fall back to Claude vision ──────────────────────────────
        print(f"    → [Tier 1 ✗] confidence {result.get('confidence', 0):.0%} — escalating to AI vision")
        images = pdf_to_images(file_path)
        images_b64 = [image_to_base64(img) for img in images]
        result = extract_from_images(client, images_b64, file_path.name)
        result["extraction_method"] = "ai_vision"

    elif suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        # Images go straight to Tier 2
        from PIL import Image
        image = Image.open(file_path)
        images_b64 = [image_to_base64(image)]
        result = extract_from_images(client, images_b64, file_path.name)
        result["extraction_method"] = "ai_vision"

    else:
        print(f"    → Skipped (unsupported file type: {suffix})")
        return None

    print(f"    → [Tier 2 ✓] {result.get('supplier_name', 'N/A')} | "
          f"{result.get('invoice_number', 'N/A')} | "
          f"{result.get('total_amount', 'N/A')} {result.get('currency', '')} | "
          f"confidence: {result.get('confidence', 0):.0%}")
    return result


def process_folder(client: anthropic.Anthropic, folder_path: Path) -> list[dict]:
    """Process all supported files in a folder."""
    supported = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}
    files = sorted([f for f in folder_path.iterdir() if f.suffix.lower() in supported])

    if not files:
        print(f"  No supported files found in {folder_path}")
        return []

    print(f"\n📁 Folder: {folder_path.name} ({len(files)} file(s))")
    print("─" * 60)

    all_results = []
    for file_path in files:
        result = process_file(client, file_path)
        if result is not None:
            all_results.append(result)

    return all_results


# ── Output Functions ───────────────────────────────────────────────────────────

def save_json(results: list[dict], output_path: Path):
    """Save results to a JSON file."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ JSON saved: {output_path}")


def normalise_date(raw: str) -> str:
    """Parse any date string and return a uniform DD/MM/YYYY format."""
    if not raw:
        return raw
    formats = [
        "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
        "%B %d, %Y", "%B %d %Y", "%d %B %Y",
        "%d-%m-%Y", "%d.%m.%Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%d/%m/%Y")
        except ValueError:
            continue
    return raw


def save_excel_simple(results: list[dict], output_path: Path):
    """Save only the five mandatory fields to Excel."""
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

    wb.save(output_path)
    print(f"✅ Excel (simple) saved: {output_path}")


def save_excel(results: list[dict], output_path: Path):
    """Save results to a formatted Excel file."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted Invoices"

    # Header styling
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    headers = [
        "Source File", "Pages", "Language", "Document Type", "Invoice Number", "Invoice Date",
        "Supplier Name", "Total Amount", "Currency", "Currency Inferred", "Confidence", "Notes"
    ]

    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    ws.row_dimensions[1].height = 20

    # Data rows
    for row_idx, result in enumerate(results, start=2):
        confidence = result.get("confidence", 0)

        # Color rows by confidence level
        if confidence >= 0.8:
            row_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        elif confidence >= 0.5:
            row_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
        else:
            row_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

        values = [
            result.get("source_file"),
            result.get("page_count", 1),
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

    # Column widths
    column_widths = [35, 7, 12, 18, 18, 14, 25, 14, 10, 16, 12, 45]
    for col, width in enumerate(column_widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width

    # Freeze header row
    ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"✅ Excel saved: {output_path}")


# ── Entry Point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract invoice data using Claude Vision API")
    parser.add_argument(
        "--folder", "-f",
        nargs="+",
        required=True,
        help="One or more folders containing invoice files"
    )
    parser.add_argument(
        "--output", "-o",
        default="./output",
        help="Output directory for results (default: ./output)"
    )
    parser.add_argument(
        "--api-key",
        help="Anthropic API key (or set ANTHROPIC_API_KEY environment variable)"
    )
    args = parser.parse_args()

    # API key resolution
    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("❌ No API key found. Set ANTHROPIC_API_KEY environment variable or use --api-key flag.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # Resolve folders
    folders = [Path(f) for f in args.folder]
    for folder in folders:
        if not folder.exists():
            print(f"❌ Folder not found: {folder}")
            sys.exit(1)

    # Output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Invoice Data Extraction System")
    print(f"  Model: {MODEL}")
    print(f"  Folders: {', '.join(str(f) for f in folders)}")
    print("=" * 60)

    # Process all folders
    all_results = []
    for folder in folders:
        results = process_folder(client, folder)
        all_results.extend(results)

    if not all_results:
        print("\n⚠️  No results extracted.")
        sys.exit(0)

    # Save outputs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path         = output_dir / f"invoices_{timestamp}.json"
    excel_simple_path = output_dir / f"invoices_{timestamp}.xlsx"
    excel_detail_path = output_dir / f"invoices_{timestamp}_detailed.xlsx"

    print("\n" + "=" * 60)
    print(f"  Total documents processed: {len(all_results)}")
    save_json(all_results, json_path)
    save_excel_simple(all_results, excel_simple_path)
    save_excel(all_results, excel_detail_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
