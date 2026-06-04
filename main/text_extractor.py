"""
text_extractor.py
-----------------
Tier 1 extraction: pull text from PDF using pdfplumber, then apply
regex patterns to find invoice fields.

Returns the same dict structure as the AI extractor so the two are
interchangeable. If confidence is below CONFIDENCE_THRESHOLD the caller
should escalate to Tier 2 (Claude vision).
"""

import re
import pdfplumber
from pathlib import Path
from typing import Optional, Tuple

# If we find fewer than this many fields, escalate to AI
CONFIDENCE_THRESHOLD = 0.6

# Minimum characters of extracted text to consider the PDF text-readable
MIN_TEXT_LENGTH = 50


# ── Regex Patterns ─────────────────────────────────────────────────────────────
# Each pattern is tried in order; first match wins.

INVOICE_NUMBER_PATTERNS = [
    # Each pattern ends in a group that must contain at least one digit (\d),
    # so we never accidentally capture a plain label word like "INVOICE" or "DATE".
    r'invoice\s*(?:number|no\.?|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'inv(?:oice)?\s*(?:no\.?|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'purchase\s*order\s*(?:no\.?|number|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'p\.?o\.?\s*(?:no\.?|number|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'order\s*(?:no\.?|number|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'receipt\s*(?:no\.?|number|#)[:\s]*([A-Z0-9\-\/]*\d[A-Z0-9\-\/]*)',
    r'(?:invoice|inv|order|po)\s*[:\s#]*([A-Z0-9]*\d[A-Z0-9\-\/]{3,})',
]

# Shared month-name fragment used in multiple patterns below
_MONTH = (
    r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
    r'Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
)

DATE_PATTERNS = [
    # Labelled numeric dates (highest priority)
    r'invoice\s*date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    r'date\s*(?:of\s*invoice)?[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    r'issued[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    r'printed\s*on[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    r'(?:date)[:\s]+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
    # Labelled word-month dates  e.g. "Date: March 6, 2026" / "Invoice Date: 6th March 2026"
    r'(?:invoice\s*)?date[:\s]*(' + _MONTH + r'\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})',
    r'(?:invoice\s*)?date[:\s]*(\d{1,2}(?:st|nd|rd|th)?\s+' + _MONTH + r'\s+\d{4})',
    # Unlabelled word-month dates  e.g. "March 6, 2026" or "6 March 2026" anywhere in the text
    r'\b(' + _MONTH + r'\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})\b',
    r'\b(\d{1,2}(?:st|nd|rd|th)?\s+' + _MONTH + r'\s+\d{4})\b',
    # Fallback: any numeric date
    r'(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4})',
]

SUPPLIER_PATTERNS = [
    # First non-empty line is often the supplier on structured invoices
    # These patterns look for known header structures
    r'^([A-Z][A-Za-z\s\.,&]+(?:Inc|Ltd|LLC|GmbH|Corp|Co|Limited|BV|AB|SA)?\.?)\s*$',
]

# Total patterns ordered by priority — most specific first.
# Subtotal lines are explicitly excluded at the extraction stage.
TOTAL_PATTERNS = [
    r'grand\s*total[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'invoice\s*value[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',           # "Invoice Value: 245.00"
    r'total\s*(?:inc(?:l|luding)?\.?\s*(?:vat|tax|gst))[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'total\s*(?:amount\s*)?due[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'total\s*amount[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'amount\s*(?:due|payable)[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'balance\s*due[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',
    r'net\s*payable[:\s]*[₹\$£€¥]?\s*([\d,]+\.?\d*)',             # Indian invoice style
    r'(?:^|\n)\s*total[:\s]+[₹\$£€¥]?\s*([\d,]+\.?\d*)',
]

CURRENCY_PATTERNS = [
    (r'\bINR\b|₹|\bRs\.?\s|\(Rs\.?\)', 'INR'),
    (r'\bUSD\b|\bUS\$', 'USD'),
    (r'\bGBP\b|£', 'GBP'),
    (r'\bEUR\b|€', 'EUR'),
    (r'\bCNY\b|¥', 'CNY'),
    (r'\bCAD\b|\bCA\$', 'CAD'),
    (r'\bAUD\b|\bA\$', 'AUD'),
    (r'\bISK\b', 'ISK'),
]

# Address-based currency inference
CURRENCY_BY_REGION = [
    (r'\bGSTIN\b|\bGST\s*Registration\b', 'INR'),       # Indian GST number
    (r'\b[A-Z]{1,2}\d{1,2}\s*\d[A-Z]{2}\b', 'GBP'),   # UK postcode e.g. AB4 1TX
    (r'\bGB\d{3}\s*\d{4}\s*\d{2}\b', 'GBP'),            # UK VAT number
    (r'\b(TX|NY|CA|FL|WA|IL|OH|PA|GA|NC)\b', 'USD'),    # US state codes
    (r'\bVAT\s*No\b', 'EUR'),                            # Generic EU VAT hint
]


# ── Helper Functions ───────────────────────────────────────────────────────────

def extract_text(pdf_path: Path) -> str:
    """Extract all text from a PDF using pdfplumber."""
    text_parts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n".join(text_parts)


def find_first(patterns: list, text: str, flags=re.IGNORECASE) -> Optional[str]:
    for pattern in patterns:
        m = re.search(pattern, text, flags | re.MULTILINE)
        if m:
            return m.group(1).strip()
    return None


def find_total(text: str) -> Optional[str]:
    """
    Extract the grand total amount, explicitly ignoring subtotals and tax lines.

    Handles lines like 'Total 1 2.98 2.98 125.00' (quantity + amounts in columns)
    by taking the LAST decimal. Skips component labels such as 'Total VAT',
    'Total CGST', 'Total Tax' which are tax breakdowns, not the grand total.
    """
    # Labels that mean the line is a tax/component amount, not the grand total
    COMPONENT_LABELS = re.compile(
        r'^\s*total\s+(vat|tax|cgst|sgst|igst|gst|rate|items|qty|quantity|'
        r'discount|rebate|due\s*date|freight|carriage)',
        re.IGNORECASE
    )

    cleaned_lines = []
    for line in text.splitlines():
        if re.match(r'^\s*sub\s*total', line, re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)

    # Lines that START with "Total" or "Grand Total" and are NOT a component label.
    # The last decimal on each such line is the amount (handles lines like
    # "Total 2.00 PCS ₹ 11,886.00" where a quantity precedes the actual amount,
    # or "Grand Total 101.000 Units ` 13,440.00" with similar structure).
    candidates = []
    for line in cleaned.splitlines():
        if re.match(r'^\s*(grand\s*total|total)\b', line, re.IGNORECASE):
            if COMPONENT_LABELS.match(line):
                continue  # skip "Total VAT 214.57", "Total Tax 50.00", etc.
            numbers = re.findall(r'[\d,]+\.\d+', line)
            if numbers:
                candidates.append(numbers[-1])

    if candidates:
        # Convert to floats for comparison
        float_candidates = []
        for c in candidates:
            try:
                float_candidates.append((float(c.replace(',', '')), c))
            except ValueError:
                pass

        if float_candidates:
            max_val = max(v for v, _ in float_candidates)
            min_val = min(v for v, _ in float_candidates)

            # If multiple candidates are close in magnitude (ratio < 3×), they are
            # likely per-item subtotals rather than a single grand total — return
            # None so the caller can escalate to AI or try a different strategy.
            if len(float_candidates) >= 2 and max_val / max(min_val, 0.01) < 3:
                return None  # per-item subtotals, not a single grand total — let AI handle
            else:
                # Return the LARGEST candidate — that is the grand total.
                # (The smaller ones are tax/summary table rows with the same "Total" label.)
                _, raw = max(float_candidates, key=lambda x: x[0])
                return raw

    # Standard patterns (handles labelled totals: "Grand Total:", "Amount Due:", etc.)
    for pattern in TOTAL_PATTERNS:
        matches = re.findall(pattern, cleaned, re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].strip()

    return None


def find_currency(text: str) -> Tuple[Optional[str], bool]:
    """
    Returns (currency_code, is_inferred).
    is_inferred=False means it was explicitly stated in the text.
    is_inferred=True means we derived it from address/context clues.
    """
    # Explicit symbols/codes
    for pattern, code in CURRENCY_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return code, False

    # Address/region inference
    for pattern, code in CURRENCY_BY_REGION:
        if re.search(pattern, text, re.IGNORECASE):
            return code, True

    return None, False


def guess_supplier(text: str) -> Optional[str]:
    """
    Extract supplier/seller name. Tries explicit label patterns first,
    then falls back to the first meaningful non-header line.
    """
    # Words that indicate the captured text is itself a label, not a company name.
    # Matches both bare labels ("Supplier") and two-word forms ("Supplier Name", "Bill From").
    GENERIC_WORDS = re.compile(
        r'^(seller(\s*name)?|supplier(\s*name)?|vendor(\s*name)?|company(\s*name)?|'
        r'from|bill\s*from|bill\s*to|name|billing\s*address|'
        r'ship\s*to|address|recipient|buyer|customer)[\s:]*$',
        re.IGNORECASE
    )

    lines = text.splitlines()

    # Lines that are purely column headers in a two-column "from / to" layout.
    # When the next line after a label is one of these, skip it and keep looking.
    HEADER_LINE = re.compile(
        r'^(bill\s*(from|to)|ship\s*(from|to)|sold\s*by|invoice\s*(no|number|date))',
        re.IGNORECASE
    )

    # Priority 1: find a line that IS a seller label, then take the NEXT line
    label_pattern = re.compile(
        r'^(sold\s*by|seller\s*name?|supplier(\s*name)?|from|bill\s*from|issued\s*by|billed?\s*by|legal\s*entity\s*name)[\s:/]+',
        re.IGNORECASE
    )
    for i, line in enumerate(lines):
        line = line.strip()
        m = label_pattern.match(line)
        if m:
            remainder = line[m.end():].strip()

            # If the remainder is itself a column header (e.g. "BILL TO Invoice number: …"),
            # estimate the column split position from where "BILL TO" (or similar) starts,
            # then apply that offset to subsequent data lines.
            col_split = None
            if remainder and HEADER_LINE.match(remainder):
                # remainder starts at m.end() in the original line; that character index
                # is our column boundary for data lines below this header.
                col_split = m.end()
                remainder = ""   # treat as no inline value

            if not remainder or GENERIC_WORDS.match(remainder) or len(remainder) < 4:
                # Look at the next non-empty, non-header lines for the company name
                for next_line in lines[i+1:i+6]:
                    raw_next = next_line          # keep original for col_split slicing
                    next_line = next_line.strip()
                    if not next_line:
                        continue
                    if GENERIC_WORDS.match(next_line) or HEADER_LINE.match(next_line):
                        continue
                    if len(next_line) <= 4 or re.match(r'^\d', next_line):
                        continue
                    # If we know the column boundary, slice there; otherwise use multi-space
                    if col_split is not None and len(raw_next) > col_split:
                        candidate = raw_next[:col_split].strip()
                    else:
                        candidate = re.split(r'\s{2,}', next_line)[0].strip()
                    if candidate and not GENERIC_WORDS.match(candidate) and len(candidate) > 3:
                        return candidate
            else:
                # Remainder looks like a real company name
                candidate = re.split(r'\s{2,}', remainder)[0].strip()
                candidate = candidate.split('\n')[0].strip()
                if not re.match(r'^\d', candidate) and not GENERIC_WORDS.match(candidate):
                    return candidate

    # Priority 2: inline "Seller Name: COMPANY NAME" style
    inline_patterns = [
        r'(?:seller\s*name|sold\s*by|supplier|legal\s*entity\s*name)[:\s]+([A-Z][A-Za-z0-9\s\.,&()\-]{3,60}?)(?:\s{2,}|\n|$)',
    ]
    for pattern in inline_patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate and not GENERIC_WORDS.match(candidate) and not re.match(r'^\d', candidate):
                return candidate

    # Priority 3: first meaningful line that isn't a document-type header
    skip_patterns = re.compile(
        r'^(tax\s*invoice|invoice|purchase\s*order|bill\s*of\s*supply|cash\s*memo|'
        r'receipt|statement|remittance|credit\s*note|debit\s*note|'
        r'original|duplicate|gstin|pan\s*:|cin\s*:|fssai|'
        r'supplier\s*name|bill\s*(from|to)|ship\s*(from|to)|sold\s*by)',
        re.IGNORECASE
    )
    for line in lines[:10]:
        line = line.strip()
        if not line or skip_patterns.match(line) or GENERIC_WORDS.match(line):
            continue
        if len(line) < 4 or line.isdigit():
            continue
        if re.match(r'^\d+\s+\w', line):  # address
            continue
        if re.match(r'^[\d\-\/\(\)]+$', line):  # pure numbers
            continue
        return line
    return None


def extract_supplier_from_page_region(pdf_path: Path) -> Optional[str]:
    """
    Extract the supplier name using spatial analysis of the first PDF page.

    The issuing company (supplier) is almost universally in the TOP-LEFT of an
    invoice, regardless of whether the layout is single-column, two-column,
    "BILL FROM / BILL TO", "SELLER / BUYER", or has no column labels at all.

    Strategy:
      1. Gather all words with their x/y positions from pdfplumber.
      2. Detect whether the page has a two-column layout by checking if words
         cluster into two x-bands (left half vs right half).
      3. If two-column: restrict candidates to the left half of the page width.
      4. Skip document-type headers (INVOICE, TAX INVOICE…) and column-label
         words (BILL, FROM, TO, SELLER, VENDOR…) — no specific phrase matching.
      5. Collect the first meaningful word run — stops at the first digit (address)
         or summary keyword.

    Requires no knowledge of specific column label terminology, so it handles any
    two-column layout without keyword hard-coding.
    """
    SKIP_WORDS = re.compile(
        r'^(tax|invoice|purchase|order|bill|from|to|seller|buyer|vendor|'
        r'supplier|customer|ship|receipt|statement|remittance|original|duplicate|'
        r'gstin|pan|cin|fssai|vat|gst|date|number|no\.?|#)$',
        re.IGNORECASE
    )
    STOP_WORDS = re.compile(
        r'^(invoice|date|due|total|sub|tax|terms|please|id|qty|price|'
        r'description|receipt|statement|amount|pay|attention|ref)$',
        re.IGNORECASE
    )

    # Words that indicate a "from" column header
    FROM_WORDS = re.compile(
        r'^(from|bill\s*from|seller|vendor|supplier|billed?\s*by|issued\s*by|sold\s*by)$',
        re.IGNORECASE
    )
    # Words that indicate a "to" column header — their x0 is the right-column boundary
    TO_WORDS = re.compile(
        r'^(to|bill\s*to|buyer|customer|ship\s*to|billed?\s*to|sold\s*to|recipient)$',
        re.IGNORECASE
    )

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if not pdf.pages:
                return None
            page = pdf.pages[0]
            words = page.extract_words()
            if not words:
                return None

            page_width = page.width

            # ── Find column boundary from a FROM/TO header row ────────────────
            # Group words by their vertical band (±4pt tolerance).
            from collections import defaultdict
            rows: dict = defaultdict(list)
            for w in words:
                row_key = round(w["top"] / 4) * 4
                rows[row_key].append(w)

            col_boundary = None
            header_top = None
            for row_top in sorted(rows):
                row_words = rows[row_top]
                # Normalise word text by stripping trailing punctuation so
                # "To:", "From:", "Seller:" etc. still match the patterns.
                def norm(w):
                    return re.sub(r'[:\.\,]+$', '', w["text"])

                has_from = any(FROM_WORDS.match(norm(w)) for w in row_words)
                has_to   = any(TO_WORDS.match(norm(w))   for w in row_words)
                if has_from and has_to:
                    from_max_x0 = max(
                        w["x0"] for w in row_words if FROM_WORDS.match(norm(w))
                    )
                    to_min_x0 = min(
                        w["x0"] for w in row_words if TO_WORDS.match(norm(w))
                    )
                    # In a genuine two-column layout the TO column must be to the
                    # RIGHT of the FROM column.  If "To:" appears left of "Seller"
                    # (as in a merged inline-label row), this is not a header row.
                    if to_min_x0 <= from_max_x0:
                        continue
                    # The right column starts at the leftmost word to the right
                    # of all FROM-type words on this header row.
                    right_col_words = [
                        w for w in row_words if w["x0"] > from_max_x0
                    ]
                    if right_col_words:
                        col_boundary = min(w["x0"] for w in right_col_words)
                    header_top = row_top
                    break

            # If no two-column FROM/TO header was found, return None and let
            # the text-based guess_supplier heuristics handle it — the 50%
            # page-width fallback was unreliable on single-column and
            # inline-label documents.
            if col_boundary is None:
                return None

            # ── Collect left-column words below the header row ────────────────
            left_words = sorted(
                [w for w in words
                 if w["x0"] < col_boundary and w["top"] > (header_top or 0) - 2],
                key=lambda w: (round(w["top"] / 5) * 5, w["x0"])
            )

            name_words = []
            found_start = False
            last_top = None

            for w in left_words:
                text = w["text"].strip()
                if not text:
                    continue

                # Stop on a vertical gap > 20pt once we've started — means we've
                # left the company name block (e.g. logo area → from-block)
                if found_start and last_top is not None and (w["top"] - last_top) > 20:
                    break

                # Stop at address numbers
                if re.match(r'^\d', text):
                    if found_start:
                        break
                    continue

                # Stop at summary/body keywords once collecting
                if found_start and STOP_WORDS.match(text):
                    break

                # Skip document-type headers and column labels
                if SKIP_WORDS.match(text):
                    continue

                found_start = True
                last_top = w["top"]
                name_words.append(text)

                if len(name_words) >= 5:
                    break

            if name_words:
                return " ".join(name_words)

    except Exception:
        pass
    return None


def extract_items_section_total(text: str) -> Optional[float]:
    """
    General line-item summation for documents that have no printed grand total.

    Strategy:
      1. Find the column header row (a line containing table-structure keywords
         like QTY, DESCRIPTION, UNIT PRICE, INVOICE NO, NET AMOUNT, etc.)
      2. Collect lines below the header until a summary keyword is hit
         (Total, Subtotal, VAT, Tax, Approved By, etc.)
      3. From each data line take the LAST decimal number — that is always the
         rightmost amount column (extended price, net payment, line total).
      4. Outlier guard: if the final collected amount is >= 10x the second-largest,
         it is a check/summary total printed as a data row — return it directly
         instead of summing it in with the individual rows.

    Works for:
      - Purchase orders with no total row (unnumbered or numbered items)
      - Remittance advice sheets listing many invoices + a check-total row
      - Any invoice whose table structure pdfplumber cannot parse but whose
        raw text is readable
    """
    HEADER_KW = re.compile(
        r'\b(qty|quantity|description|unit\s*price|extended|line\s*total|'
        r'net\s*(amount|pay)|invoice\s*(no\.?|date)|gross\s*amount|'
        r'item\s*(#|no\.?)|sched\.?\s*(date|qty)|price)\b',
        re.IGNORECASE
    )
    # Stop collecting when we enter the summary section
    SUMMARY_KW = re.compile(
        r'^\s*(sub\s*total|subtotal|vat|tax\b|cgst|sgst|igst|gst\b|'
        r'taxable\s*amount|freight|approved\s*by|round\s*off|grand\s*total|'
        r'total\b|total\s*(items|qty|amount\s*in|discount|gross)|'
        r'thank\s*you|please\s*pay|payment\s*due|amount\s*due|'
        r'balance\s*due|add\s*(cgst|sgst|igst)|vendor\s+check)',
        re.IGNORECASE
    )
    SKIP_KW = re.compile(
        r'(phone|mobile|fax|email|gstin|pan\s*:|cin\s*:|'
        r'bankgiro|plusgiro|org\s*nr|vat\s*no)',
        re.IGNORECASE
    )

    lines = text.splitlines()

    # Find the column header row
    header_idx = None
    for i, line in enumerate(lines):
        if HEADER_KW.search(line):
            header_idx = i
            break
    if header_idx is None:
        return None

    # Collect the last decimal from each data line below the header
    amounts = []
    for line in lines[header_idx + 1:]:
        s = line.strip()
        if not s:
            continue
        if SUMMARY_KW.match(s):
            break          # entered summary section — stop
        if SKIP_KW.search(s):
            continue
        decimals = re.findall(r'\b[\d,]+\.\d+\b', s)
        if not decimals:
            continue
        val = float(decimals[-1].replace(',', ''))
        if val <= 0 or val > 10_000_000:
            continue
        amounts.append(val)

    if len(amounts) < 2:
        return None

    # Outlier guard: if the LAST amount is >= 10x the second-largest,
    # it is a check/summary total printed inline (e.g. remittance advice).
    # Return it directly rather than including it in the sum.
    if len(amounts) >= 5:
        last = amounts[-1]
        second_largest = sorted(amounts[:-1])[-1]
        if second_largest > 0 and last >= 10 * second_largest:
            return round(last, 2)

    return round(sum(amounts), 2)


def find_remittance_reference(text: str) -> Optional[str]:
    """
    For remittance advice documents, extract the payment/check reference number.

    Remittance advice documents list many invoices but have their own reference
    number (the check or payment ID). This typically appears as a short numeric
    ID on the summary row just before a footer like "VENDOR CHECK DATE ...".

    Example:
        00282  03/29/2020  77570.43  0.00  77570.43
        VENDOR CHECK DATE  TOTAL GROSS  TOTAL DISCOUNT  CHECK AMOUNT
    """
    # The check row sits immediately above the "VENDOR CHECK DATE" footer line.
    # Capture the first token (the check/reference number) from that row.
    m = re.search(
        r'^(\d{3,10})\s+\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}.*\n.*\bVENDOR\b.*\bCHECK\b',
        text, re.MULTILINE | re.IGNORECASE
    )
    if m:
        return m.group(1)
    return None


def extract_amount_in_words(text: str) -> Optional[float]:
    """
    Extract totals written as words e.g.:
    'Total amount (in words): INR One Thousand, Six Hundred And Sixty-Seven Rupees Only'
    Captures the numeric equivalent that often appears nearby.
    """
    # Look for a numeric amount near the words pattern
    pattern = r'(?:total\s*amount|amount\s*in\s*words|rupees?)[^0-9₹\$£€]{0,60}([\d,]+\.?\d{0,2})'
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        return normalize_amount_str(m.group(1))
    return None


def normalize_amount_str(raw: str) -> Optional[float]:
    """Convert '1,287.40' or '1287.40' to float."""
    try:
        return float(str(raw).replace(",", ""))
    except (ValueError, AttributeError):
        return None


def normalize_amount(raw: str) -> Optional[float]:
    """Convert '1,287.40' or '1287.40' to float."""
    return normalize_amount_str(raw)


def parse_cell_amount(cell) -> Optional[float]:
    """Try to parse a table cell as a numeric amount."""
    if cell is None:
        return None
    cleaned = str(cell).strip()
    cleaned = re.sub(r'[\$£€¥,\s]', '', cleaned)
    # Must contain digits and optionally a decimal point
    if not re.match(r'^-?\d+\.?\d*$', cleaned):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def sum_table_amounts(pdf_path: Path) -> Optional[float]:
    """
    Scan all tables in the PDF and return the sum of the best amount column.

    Strategy:
    1. Look for a column whose HEADER contains amount-related keywords
       (total, amount, net, price, value) — prefer this column
    2. Skip columns whose header contains non-amount keywords
       (hsn, sac, code, qty, quantity, rate, %)
    3. Among remaining columns, prefer rightmost with highest sum
    4. Sanity check: reject sums that look like barcodes/codes (> 10 million
       without any item amount being > 10k individually)
    """
    AMOUNT_HEADERS = re.compile(r'total|amount|net|value|price|payable', re.IGNORECASE)
    SKIP_HEADERS   = re.compile(r'hsn|sac|code|qty|quantity|rate|cgst%|sgst%|cess%|sr\.?\s*no|description|upc|uqc', re.IGNORECASE)

    best_sum = None
    best_is_header_match = False

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    header_row = [str(c or '').strip() for c in table[0]]
                    num_cols = len(header_row)

                    for col_idx in range(num_cols - 1, -1, -1):
                        col_header = header_row[col_idx] if col_idx < len(header_row) else ''

                        # Skip obviously non-amount columns
                        if SKIP_HEADERS.search(col_header):
                            continue

                        is_header_match = bool(AMOUNT_HEADERS.search(col_header))

                        values = []
                        data_rows = 0
                        for row in table[1:]:
                            if col_idx >= len(row):
                                continue
                            data_rows += 1
                            val = parse_cell_amount(row[col_idx])
                            if val is not None and val > 0:
                                values.append(val)

                        if not values or data_rows == 0:
                            continue
                        if len(values) / data_rows < 0.5:
                            continue

                        col_sum = round(sum(values), 2)

                        # Sanity check: reject if sum looks like a code sum
                        # (all individual values > 100k suggest HSN codes, not prices)
                        if all(v > 100_000 for v in values):
                            continue

                        # Prefer header-matched columns over guessed ones
                        if is_header_match and not best_is_header_match:
                            best_sum = col_sum
                            best_is_header_match = True
                        elif is_header_match == best_is_header_match:
                            if best_sum is None or col_sum > best_sum:
                                best_sum = col_sum

    except Exception:
        pass

    return best_sum


def score_result(result: dict) -> float:
    """
    Calculate confidence based on how many key fields were found.
    Each field has equal weight.
    """
    fields = ["invoice_number", "invoice_date", "supplier_name", "total_amount", "currency"]
    found = sum(1 for f in fields if result.get(f) is not None)
    return round(found / len(fields), 2)


# ── Main Entry Point ───────────────────────────────────────────────────────────

def extract(pdf_path: Path) -> dict:
    """
    Attempt to extract invoice data from a PDF using text + regex.
    Returns a result dict. Check 'confidence' to decide if escalation is needed.
    """
    filename = pdf_path.name

    # Step 1: Pull text
    try:
        text = extract_text(pdf_path)
    except Exception as e:
        return _empty(filename, f"pdfplumber error: {e}")

    # Step 2: Check if there's enough text to work with
    if len(text.strip()) < MIN_TEXT_LENGTH:
        return _empty(filename, "Insufficient text — likely scanned or image-based PDF")

    # Step 3: Extract fields
    invoice_number = find_first(INVOICE_NUMBER_PATTERNS, text)

    # Try spatial extraction first — works for any multi-column layout without
    # needing to know the specific column labels ("BILL FROM", "SELLER", etc.)
    bill_col_supplier = extract_supplier_from_page_region(pdf_path)

    # For remittance advice, the meaningful reference is the check/payment number,
    # not an individual invoice number from the table.
    doc_type_hint = _guess_doc_type(text)
    if doc_type_hint == "remittance_advice":
        remittance_ref = find_remittance_reference(text)
        if remittance_ref:
            invoice_number = remittance_ref

    invoice_date   = find_first(DATE_PATTERNS, text)
    supplier_name  = bill_col_supplier or guess_supplier(text)
    total_raw      = find_total(text)
    total_amount   = normalize_amount(total_raw)
    currency, currency_inferred = find_currency(text)

    # Step 4: If no explicit total found, sum line items from tables
    table_summed = False
    if total_amount is None:
        total_amount = sum_table_amounts(pdf_path)
        if total_amount is not None:
            table_summed = True

    # Step 5: Try summing line items from the raw text
    # (handles any document whose table pdfplumber can't parse — POs, remittance, etc.)
    if total_amount is None:
        total_amount = extract_items_section_total(text)
        if total_amount is not None:
            table_summed = True

    # Step 6: Try extracting total written in words (e.g. Indian invoices)
    if total_amount is None:
        total_amount = extract_amount_in_words(text)
        if total_amount is not None:
            table_summed = False  # not from table, from words pattern

    # Step 7: If total is still missing, force escalation to AI vision
    if total_amount is None:
        return _empty(pdf_path.name, "Could not determine total — escalating to AI vision")

    result = {
        "source_file":        filename,
        "invoice_number":     invoice_number,
        "invoice_date":       invoice_date,
        "supplier_name":      supplier_name,
        "total_amount":       total_amount,
        "currency":           currency,
        "currency_inferred":  currency_inferred,
        "document_type":      _guess_doc_type(text),
        "document_language":  "English",
        "page_count":         _count_pages(pdf_path),
        "extraction_method":  "text+regex",
        "notes":              "Total calculated by summing line item extended prices." if table_summed else "",
    }

    result["confidence"] = score_result(result)

    # Sanity check: if supplier name looks like it contains extra columns
    # (e.g. "COMPANY NAME Customer Name" or "COMPANY Party Name :"),
    # lower confidence to trigger AI escalation
    if result["supplier_name"]:
        sn = result["supplier_name"]
        if re.search(r'(party\s*name|billing\s*address|ship\s*to|customer)', sn, re.IGNORECASE):
            result["confidence"] = min(result["confidence"], 0.4)
            result["notes"] = "Supplier name may contain layout artifacts — AI review recommended"
        elif re.search(r'\b[A-Z][a-z]+$', sn) and len(sn.split()) > 4:
            # Long company name ending in a single capitalised word (likely a person's name bled in)
            result["confidence"] = min(result["confidence"], 0.4)
            result["notes"] = "Supplier name may include customer name from adjacent column — AI review recommended"

    return result


def _empty(filename: str, reason: str) -> dict:
    return {
        "source_file":        filename,
        "invoice_number":     None,
        "invoice_date":       None,
        "supplier_name":      None,
        "total_amount":       None,
        "currency":           None,
        "currency_inferred":  None,
        "document_type":      None,
        "document_language":  None,
        "page_count":         None,
        "extraction_method":  "text+regex",
        "confidence":         0.0,
        "notes":              reason,
    }


def _guess_doc_type(text: str) -> str:
    t = text.lower()
    if "remittance" in t:      return "remittance_advice"
    if "purchase order" in t:  return "purchase_order"
    if "credit note" in t:     return "credit_note"
    if "receipt" in t:         return "receipt"
    if "invoice" in t:         return "invoice"
    return "unknown"


def _count_pages(pdf_path: Path) -> int:
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            return len(pdf.pages)
    except Exception:
        return 1
