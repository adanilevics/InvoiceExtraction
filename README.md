# Invoice Data Extraction System

Automatically extracts structured data from invoice documents using a two-tier approach:
**Tier 1** — fast, free text extraction using pdfplumber + regex.
**Tier 2** — Claude Vision AI fallback for scanned, handwritten, or foreign-language documents.

Handles any format: structured PDFs, scanned images, handwritten invoices, multi-language documents (English, Chinese, German, etc.), two-column layouts, remittance advice, and purchase orders.

---

## How It Works

```
Upload invoice
     │
     ▼
[Tier 1] pdfplumber + regex + spatial layout analysis
     │  confidence ≥ 0.6? ──► Done ✓  (free, instant)
     │  confidence < 0.6?
     ▼
[Tier 2] Claude Vision API
         (converts PDF to image, sends to Claude claude-sonnet-4-5)
```

Tier 1 handles ~80% of structured PDFs at zero API cost. Only ambiguous, scanned, or complex documents escalate to Tier 2. This keeps the average cost per document well below $0.01.

---

## Options

### Option A — Web App (Recommended)

A localhost Flask app with drag-and-drop upload, live preview, conversational AI assistant, and Excel export.

**Run:**
```bash
cd main
export ANTHROPIC_API_KEY="sk-ant-..."
./venv/bin/python3 app.py
```
Then open: [http://localhost:5000](http://localhost:5000)

**Features:**
- Drag-and-drop upload (PDF, PNG, JPG, TIFF, BMP, WEBP)
- Parallel processing — multiple files processed simultaneously
- Live streaming progress indicator
- Document preview with lightbox zoom
- Detail view and table view of all extracted invoices
- Stats bar — document count, Tier 1/2 split, average confidence
- Chat assistant — ask questions about loaded invoices in natural language, with clickable links to jump directly to referenced documents
- Export to Excel with confidence colour-coded rows
- Full persistence — invoices and chat history survive page refresh (SQLite)
- Clear chat and clear all controls

### Option B — Command Line

Run batch extraction directly against invoice folders.

**Run:**
```bash
cd main
export ANTHROPIC_API_KEY="sk-ant-..."
./venv/bin/python3 extractor.py --folder ../1lvl
./venv/bin/python3 extractor.py --folder ../1lvl ../2lvl ../3lvl
```

**Output** (saved to `./output/`):
- `invoices_TIMESTAMP.json`
- `invoices_TIMESTAMP.xlsx`

---

## Setup

### 1. Install system dependency (PDF rendering)

```bash
# Mac
brew install poppler

# Ubuntu / Debian
apt-get install poppler-utils

# Windows
# Download from https://github.com/oschwartz10612/poppler-windows
# Add the bin/ folder to your PATH
```

### 2. Create virtual environment and install Python packages

```bash
cd main
python3 -m venv venv
./venv/bin/pip install anthropic pdf2image openpyxl pillow pdfplumber flask
```

### 3. Set your Anthropic API key

Get your key at: https://console.anthropic.com

```bash
# Mac / Linux
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows (Command Prompt)
set ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Run unit tests (optional)

```bash
./venv/bin/python3 -m pytest tests.py -v
```

---

## Extracted Fields

| Field | Description |
|---|---|
| `invoice_number` | Unique invoice / PO / check identifier |
| `invoice_date` | Date the invoice was issued (ISO format where possible) |
| `supplier_name` | Company or person who issued the invoice (translated to English) |
| `total_amount` | Final total amount due (numeric, no currency symbols) |
| `currency` | Currency code (USD, EUR, GBP, INR, CNY…) |
| `currency_inferred` | Whether currency was inferred from context rather than explicitly stated |
| `document_type` | invoice, purchase_order, remittance_advice, receipt, etc. |
| `document_language` | Language the document is written in |
| `extraction_method` | `text+regex` (Tier 1) or `ai_vision` (Tier 2) |
| `confidence` | Extraction confidence 0–1 |
| `notes` | Any issues, observations, or inferred values |

## Supported File Types

PDF, PNG, JPG, JPEG, TIFF, BMP, WEBP

---

## Excel Colour Coding

| Colour | Confidence | Meaning |
|---|---|---|
| 🟢 Green | ≥ 80% | High confidence — all key fields found |
| 🟡 Yellow | 50–79% | Medium — some fields missing or inferred |
| 🔴 Red | < 50% | Low — check the Notes column |

---

## Architecture

### Two-tier extraction

Most structured invoices can be extracted instantly with pdfplumber + regex at zero API cost. Only genuinely hard documents (scanned, handwritten, foreign language, complex layouts) escalate to Claude Vision. The escalation decision is based on a confidence score across five key fields: invoice number, date, supplier name, total amount, and currency.

### Spatial layout analysis (Tier 1)

For two-column invoice layouts ("BILL FROM / BILL TO", "SELLER / BUYER", etc.), standard text extraction merges both columns into a single line. Tier 1 uses pdfplumber's word-level x/y coordinates to detect column boundaries from the header row and extract only the left-column (supplier) content — with no hard-coded knowledge of specific column label terminology.

### Parallel processing

Files are processed concurrently using `ThreadPoolExecutor`. Tier 1 is CPU-bound (pdfplumber); Tier 2 is network I/O (Anthropic API). Both benefit from threading, capped at 4 workers to avoid rate limiting. Results stream back to the UI as each file completes.

### Persistence

All extracted invoices and chat history are stored in a SQLite database with WAL mode enabled for concurrent read/write safety. Results survive server restarts and page refreshes. Indexes are maintained on supplier name, invoice date, currency, and extraction method for query performance.

### Why Claude for Tier 2?

Claude's vision model handles layout variation, multiple languages (including Mandarin, German), handwriting, and complex tables without format-specific rules. A single prompt works across all document types. The prompt includes structured date extraction rules with a self-check step to prevent misreads of ambiguous handwritten dates.

### Cost

- Tier 1: free
- Tier 2: ~$0.01 per document (Claude claude-sonnet-4-5)
- Average across a mixed dataset: ~$0.002 per document

This is competitive with dedicated invoice APIs (Azure Document Intelligence, AWS Textract) which charge ~$0.01 per document for every document regardless of complexity.

---

## Testing

Unit tests cover the core Tier 1 extraction functions:

```bash
./venv/bin/python3 -m pytest tests.py -v
```

**Test coverage:**
- `find_total` — grand total extraction, component label skipping (VAT, CGST), ambiguous subtotal detection, multi-column line handling
- `find_currency` — explicit symbols/codes, address-based inference
- `extract_items_section_total` — line-item summation, summary keyword stop, remittance outlier guard
- `find_remittance_reference` — check number extraction from remittance advice
- `guess_supplier` — label patterns, fallback heuristics, generic word rejection
- `normalize_amount`, `score_result`, `_guess_doc_type`
