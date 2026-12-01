from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from ap_agent.domain import normalize_document_number
from ap_agent.normalize import InvoiceFormatError, normalize_invoice, parse_amount, parse_date

from conftest import sample


def test_parses_amounts_with_separators_and_numbers() -> None:
    assert parse_amount("1,234.50", "x") == Decimal("1234.50")
    assert parse_amount(" 42 ", "x") == Decimal(42)
    assert parse_amount(2.5, "x") == Decimal("2.5")
    with pytest.raises(InvoiceFormatError):
        parse_amount("ten", "x")
    with pytest.raises(InvoiceFormatError):
        parse_amount(True, "x")


def test_parses_iso_and_european_dates() -> None:
    assert parse_date("2026-10-20", "d") == date(2026, 10, 20)
    assert parse_date("20.10.2026", "d") == date(2026, 10, 20)
    with pytest.raises(InvoiceFormatError):
        parse_date("next tuesday", "d")


def test_normalizes_sample_invoice() -> None:
    invoice = normalize_invoice(sample("price_variance"))
    assert invoice.invoice_number_norm == "BL20260102"
    assert invoice.po_number == "PO-1001"
    assert invoice.lines[0].sku == "CH-ERGO-01"
    assert invoice.total == Decimal("4980.00")


def test_blank_po_number_becomes_none_and_vat_is_cleaned() -> None:
    raw = sample("clean_match") | {"po_number": "  ", "supplier_vat_id": "gb 100 000 001"}
    invoice = normalize_invoice(raw)
    assert invoice.po_number is None
    assert invoice.supplier_vat_id == "GB100000001"


def test_missing_amount_is_computed_from_quantity_and_price() -> None:
    raw = sample("clean_match")
    del raw["lines"][0]["amount"]
    assert normalize_invoice(raw).lines[0].amount == Decimal("1890.00")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"lines": []}, "at least one line"),
        ({"invoice_number": ""}, "invoice_number"),
        ({"invoice_date": "soon"}, "invoice_date"),
        ({"total": "n/a"}, "total"),
    ],
)
def test_rejects_malformed_invoices(change: dict[str, object], message: str) -> None:
    with pytest.raises(InvoiceFormatError, match=message):
        normalize_invoice(sample("clean_match") | change)


def test_document_number_normalization() -> None:
    assert normalize_document_number("bl/2026/0102") == normalize_document_number("BL-2026-0102")
    assert normalize_document_number("BL 2026 0042 ") == "BL20260042"
