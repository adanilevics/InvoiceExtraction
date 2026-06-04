"""
tests.py
--------
Unit tests for the text_extractor module.

Run:
    cd main
    ./venv/bin/python3 -m pytest tests.py -v
  or:
    ./venv/bin/python3 tests.py
"""

import unittest
from text_extractor import (
    find_total,
    find_currency,
    extract_items_section_total,
    find_remittance_reference,
    guess_supplier,
    normalize_amount,
    score_result,
    _guess_doc_type,
)


# ── find_total ─────────────────────────────────────────────────────────────────

class TestFindTotal(unittest.TestCase):

    def test_grand_total_basic(self):
        text = "Subtotal  1,000.00\nGrand Total  1,200.00"
        self.assertEqual(find_total(text), "1,200.00")

    def test_total_skips_subtotal_line(self):
        """Lines starting with 'Sub Total' must be ignored."""
        text = "Sub Total  500.00\nTotal  1,287.40"
        self.assertEqual(find_total(text), "1,287.40")

    def test_total_vat_skipped(self):
        """'Total VAT' is a component, not the grand total."""
        text = "Total VAT  214.57\nTotal  1,287.40"
        self.assertEqual(find_total(text), "1,287.40")

    def test_total_cgst_skipped(self):
        text = "Total CGST  50.00\nTotal SGST  50.00\nTotal  1,100.00"
        self.assertEqual(find_total(text), "1,100.00")

    def test_returns_largest_when_multiple_total_lines(self):
        """If two 'Total' lines have very different magnitudes, return the larger."""
        text = "Total  1,344.88\nTotal  11,886.00"
        result = find_total(text)
        # largest candidate should win (ratio >> 3×)
        self.assertEqual(float(result.replace(",", "")), 11886.00)

    def test_ambiguous_per_item_totals_returns_none(self):
        """Similar-magnitude 'Total' lines are per-item — should return None."""
        text = "Total  125.00\nTotal  198.00"
        self.assertIsNone(find_total(text))

    def test_grand_total_with_units(self):
        """'Grand Total 101.000 Units 13,440.00' — last decimal is the amount."""
        text = "Grand Total 101.000 Units 13,440.00"
        self.assertEqual(find_total(text), "13,440.00")

    def test_invoice_value_pattern(self):
        text = "Invoice Value: 2,345.00"
        self.assertEqual(find_total(text), "2,345.00")

    def test_total_amount_due(self):
        text = "Total Amount Due: $999.50"
        self.assertEqual(float(find_total(text).replace(",", "")), 999.50)

    def test_no_total_returns_none(self):
        text = "Some text without any amounts"
        self.assertIsNone(find_total(text))


# ── find_currency ──────────────────────────────────────────────────────────────

class TestFindCurrency(unittest.TestCase):

    def test_explicit_gbp_symbol(self):
        currency, inferred = find_currency("Total £1,200.00")
        self.assertEqual(currency, "GBP")
        self.assertFalse(inferred)

    def test_explicit_usd_code(self):
        currency, inferred = find_currency("Amount USD 450.00")
        self.assertEqual(currency, "USD")
        self.assertFalse(inferred)

    def test_explicit_eur_symbol(self):
        currency, inferred = find_currency("Betrag €350,00")
        self.assertEqual(currency, "EUR")
        self.assertFalse(inferred)

    def test_explicit_inr_symbol(self):
        currency, inferred = find_currency("Total ₹11,886.00")
        self.assertEqual(currency, "INR")
        self.assertFalse(inferred)

    def test_inferred_from_uk_postcode(self):
        currency, inferred = find_currency("123 High Street\nAB4 1TX\nUnited Kingdom")
        self.assertEqual(currency, "GBP")
        self.assertTrue(inferred)

    def test_inferred_from_us_state(self):
        currency, inferred = find_currency("Austin, TX 78701")
        self.assertEqual(currency, "USD")
        self.assertTrue(inferred)

    def test_inferred_from_gstin(self):
        currency, inferred = find_currency("GSTIN: 07AABCS1429B1ZB")
        self.assertEqual(currency, "INR")
        self.assertTrue(inferred)

    def test_no_currency_returns_none(self):
        currency, inferred = find_currency("Some generic text without currency clues")
        self.assertIsNone(currency)
        self.assertFalse(inferred)


# ── extract_items_section_total ────────────────────────────────────────────────

class TestExtractItemsSectionTotal(unittest.TestCase):

    def test_basic_purchase_order(self):
        text = (
            "ITEM  QTY  UNIT PRICE  EXTENDED\n"
            "Widget A  2  150.00  300.00\n"
            "Widget B  1  250.00  250.00\n"
            "Widget C  3  100.00  300.00\n"
            "Subtotal  850.00\n"
        )
        result = extract_items_section_total(text)
        self.assertAlmostEqual(result, 850.00, places=2)

    def test_stops_at_summary_keyword(self):
        """Should not include the 'Total' row in the sum."""
        text = (
            "QTY  DESCRIPTION  NET AMOUNT\n"
            "5  Item A  200.00\n"
            "3  Item B  150.00\n"
            "Total  350.00\n"
        )
        result = extract_items_section_total(text)
        self.assertAlmostEqual(result, 350.00, places=2)

    def test_remittance_outlier_guard(self):
        """Last amount >> all others → return it directly (check row)."""
        text = (
            "INVOICE NO  DATE  GROSS  DISCOUNT  NET PAY\n"
            "1001  01/01/2020  100.00  0.00  100.00\n"
            "1002  02/01/2020  200.00  0.00  200.00\n"
            "1003  03/01/2020  300.00  0.00  300.00\n"
            "1004  04/01/2020  250.00  0.00  250.00\n"
            "1005  05/01/2020  150.00  0.00  150.00\n"
            "00282  03/29/2020  77570.43  0.00  77570.43\n"
            "VENDOR CHECK DATE  TOTAL GROSS  TOTAL DISCOUNT  CHECK AMOUNT\n"
        )
        result = extract_items_section_total(text)
        self.assertAlmostEqual(result, 77570.43, places=2)

    def test_returns_none_when_no_header(self):
        text = "This text has no table header at all.\n100.00\n200.00"
        self.assertIsNone(extract_items_section_total(text))

    def test_returns_none_for_single_item(self):
        """Need at least 2 data lines to form a meaningful sum."""
        text = "QTY  DESCRIPTION  PRICE\nWidget  1  99.99\nTotal  99.99\n"
        self.assertIsNone(extract_items_section_total(text))


# ── find_remittance_reference ──────────────────────────────────────────────────

class TestFindRemittanceReference(unittest.TestCase):

    def test_finds_check_number(self):
        text = (
            "1001  01/01/2020  100.00  0.00  100.00\n"
            "00282  03/29/2020  77570.43  0.00  77570.43\n"
            "VENDOR CHECK DATE  TOTAL GROSS  TOTAL DISCOUNT  CHECK AMOUNT\n"
        )
        self.assertEqual(find_remittance_reference(text), "00282")

    def test_no_match_for_normal_invoice(self):
        text = (
            "Invoice Number: INV-001\n"
            "Supplier: ACME Corp\n"
            "Total: 1,200.00\n"
        )
        self.assertIsNone(find_remittance_reference(text))

    def test_longer_check_number(self):
        text = (
            "501739001  06/15/2021  5000.00  0.00  5000.00\n"
            "VENDOR CHECK DATE  TOTAL GROSS  TOTAL DISCOUNT  CHECK AMOUNT\n"
        )
        self.assertEqual(find_remittance_reference(text), "501739001")


# ── guess_supplier ─────────────────────────────────────────────────────────────

class TestGuessSupplier(unittest.TestCase):

    def test_sold_by_label(self):
        text = "Sold By: ACME Corporation\nAddress: 123 Main St"
        self.assertEqual(guess_supplier(text), "ACME Corporation")

    def test_first_meaningful_line(self):
        text = "Invoice\nAcme Corp\nDate: 2026-01-01"
        self.assertEqual(guess_supplier(text), "Acme Corp")

    def test_skips_invoice_header(self):
        text = "TAX INVOICE\nKansal Medical Store\nGSTIN: 07AABCS1429B1ZB"
        self.assertEqual(guess_supplier(text), "Kansal Medical Store")

    def test_label_then_next_line(self):
        text = "Seller Name:\nGlobal Supplies Ltd\nCity: London"
        self.assertEqual(guess_supplier(text), "Global Supplies Ltd")

    def test_returns_none_for_empty_text(self):
        result = guess_supplier("")
        self.assertIsNone(result)

    def test_does_not_return_generic_label(self):
        """'SUPPLIER' alone is not a company name."""
        text = "SUPPLIER\n\n"
        result = guess_supplier(text)
        self.assertIsNone(result)


# ── normalize_amount ───────────────────────────────────────────────────────────

class TestNormalizeAmount(unittest.TestCase):

    def test_plain_number(self):
        self.assertEqual(normalize_amount("1234.56"), 1234.56)

    def test_comma_separated(self):
        self.assertEqual(normalize_amount("1,234.56"), 1234.56)

    def test_large_number(self):
        self.assertEqual(normalize_amount("77,570.43"), 77570.43)

    def test_integer_string(self):
        self.assertEqual(normalize_amount("500"), 500.0)

    def test_invalid_returns_none(self):
        self.assertIsNone(normalize_amount("N/A"))

    def test_none_input(self):
        self.assertIsNone(normalize_amount(None))


# ── score_result ───────────────────────────────────────────────────────────────

class TestScoreResult(unittest.TestCase):

    def test_all_fields_present(self):
        result = {
            "invoice_number": "INV-001",
            "invoice_date": "2026-01-15",
            "supplier_name": "ACME Corp",
            "total_amount": 1200.0,
            "currency": "USD",
        }
        self.assertEqual(score_result(result), 1.0)

    def test_three_of_five_fields(self):
        result = {
            "invoice_number": "INV-001",
            "invoice_date": None,
            "supplier_name": "ACME Corp",
            "total_amount": 1200.0,
            "currency": None,
        }
        self.assertEqual(score_result(result), 0.6)

    def test_no_fields_found(self):
        result = {
            "invoice_number": None,
            "invoice_date": None,
            "supplier_name": None,
            "total_amount": None,
            "currency": None,
        }
        self.assertEqual(score_result(result), 0.0)


# ── _guess_doc_type ────────────────────────────────────────────────────────────

class TestGuessDocType(unittest.TestCase):

    def test_remittance(self):
        self.assertEqual(_guess_doc_type("REMITTANCE ADVICE\nVENDOR CHECK"), "remittance_advice")

    def test_purchase_order(self):
        self.assertEqual(_guess_doc_type("PURCHASE ORDER\nDate: 2026-01-01"), "purchase_order")

    def test_invoice(self):
        self.assertEqual(_guess_doc_type("TAX INVOICE\nSupplier: ACME"), "invoice")

    def test_receipt(self):
        self.assertEqual(_guess_doc_type("RECEIPT\nAmount paid: 100"), "receipt")

    def test_unknown(self):
        self.assertEqual(_guess_doc_type("Some generic document"), "unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
