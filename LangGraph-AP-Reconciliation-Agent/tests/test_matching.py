from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from ap_agent.domain import (
    Discrepancy,
    DiscrepancyCode,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    LinePair,
    POLine,
    PurchaseOrder,
    ReceiptLine,
    RegisteredInvoice,
    Supplier,
)
from ap_agent.matching import (
    accept_llm_pairing,
    check_arithmetic,
    check_documents,
    find_duplicates,
    match_lines,
    pair_by_rules,
    received_quantities,
)
from ap_agent.policy import Policy

PO = PurchaseOrder(
    po_number="PO-1",
    supplier_id="S1",
    currency="EUR",
    status="open",
    lines=(
        POLine(
            line_no=1, sku="A", description="Widget", quantity=Decimal(10), unit_price=Decimal(100)
        ),
        POLine(
            line_no=2, sku="B", description="Gadget", quantity=Decimal(5), unit_price=Decimal(20)
        ),
    ),
)
SUPPLIER = Supplier(supplier_id="S1", name="Supplier One", vat_id="X1")
RECEIPT = GoodsReceipt(
    receipt_id="GR-1",
    po_number="PO-1",
    received_on=date(2026, 10, 1),
    lines=(
        ReceiptLine(po_line_no=1, quantity=Decimal(10)),
        ReceiptLine(po_line_no=2, quantity=Decimal(5)),
    ),
)


def make_invoice(
    *lines: InvoiceLine, number: str = "INV-1", total: Decimal | None = None
) -> Invoice:
    subtotal = sum((ln.amount for ln in lines), Decimal(0))
    return Invoice(
        invoice_number=number,
        invoice_date=date(2026, 10, 20),
        supplier_name="Supplier One",
        supplier_vat_id="X1",
        po_number="PO-1",
        currency="EUR",
        lines=lines,
        subtotal=subtotal,
        tax=Decimal(0),
        total=total if total is not None else subtotal,
    )


def ln(qty: str, price: str, sku: str | None = "A", desc: str = "Widget") -> InvoiceLine:
    return InvoiceLine(
        description=desc,
        sku=sku,
        quantity=Decimal(qty),
        unit_price=Decimal(price),
        amount=(Decimal(qty) * Decimal(price)).quantize(Decimal("0.01")),
    )


def codes(found: list[Discrepancy]) -> set[tuple[str, bool]]:
    return {(d.code.value, d.blocking) for d in found}


def run_match(
    invoice: Invoice, policy: Policy, invoiced: dict[int, Decimal] | None = None
) -> set[tuple[str, bool]]:
    pairs, unresolved = pair_by_rules(invoice, PO)
    assert not unresolved
    return codes(
        match_lines(
            invoice, PO, pairs, received_quantities([RECEIPT]), invoiced or {}, policy.matching
        )
    )


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        ("100.00", set()),
        ("99.00", set()),  # undercharges are not discrepancies
        ("101.50", {("price_variance", False)}),  # +1.5 %, +15.00
        ("102.00", {("price_variance", False)}),  # +2.0 % exactly: inclusive boundary
        ("102.01", {("price_variance", True)}),  # just over the percentage tolerance
    ],
)
def test_price_tolerance(policy: Policy, price: str, expected: set[tuple[str, bool]]) -> None:
    assert run_match(make_invoice(ln("10", price)), policy) == expected


def test_absolute_cap_applies_even_within_percentage(policy: Policy) -> None:
    big_po_line = make_invoice(ln("10", "101.50"))
    assert run_match(big_po_line, policy) == {("price_variance", False)}
    # 1.5 % on 40 units is 60.00 on the line, above the 50.00 cap.
    many = make_invoice(ln("40", "101.50"))
    found = run_match(many, policy)
    assert ("price_variance", True) in found


def test_quantity_above_receipt_is_blocking(policy: Policy) -> None:
    assert run_match(make_invoice(ln("11", "100")), policy) == {("quantity_exceeds_receipt", True)}


def test_previously_invoiced_quantity_is_subtracted(policy: Policy) -> None:
    invoice = make_invoice(ln("4", "100"))
    assert run_match(invoice, policy, {1: Decimal(6)}) == set()
    assert run_match(invoice, policy, {1: Decimal(7)}) == {("quantity_exceeds_receipt", True)}


def test_split_lines_are_aggregated_per_po_line(policy: Policy) -> None:
    invoice = make_invoice(ln("6", "100"), ln("6", "100"))
    assert run_match(invoice, policy) == {("quantity_exceeds_receipt", True)}


def test_pairing_by_reference_sku_and_unresolved() -> None:
    referenced = ln("1", "20", sku=None, desc="Something").model_copy(update={"po_line_no": 2})
    invoice = make_invoice(ln("1", "100", sku="A"), referenced, ln("1", "5", sku=None, desc="Misc"))
    pairs, unresolved = pair_by_rules(invoice, PO)
    assert [(p.invoice_line, p.po_line_no, p.method) for p in pairs] == [
        (1, 1, "sku"),
        (2, 2, "reference"),
    ]
    assert unresolved == [3]


def test_unpaired_line_is_blocking(policy: Policy) -> None:
    invoice = make_invoice(ln("1", "5", sku=None, desc="Misc"))
    found = match_lines(
        invoice,
        PO,
        [LinePair(invoice_line=1, po_line_no=None, method="none")],
        received_quantities([RECEIPT]),
        {},
        policy.matching,
    )
    assert codes(found) == {("unmatched_line", True)}


def test_llm_pairing_acceptance_is_validated(policy: Policy) -> None:
    assert accept_llm_pairing(PO, 1, 0.9, policy.matching)
    assert not accept_llm_pairing(PO, 1, 0.5, policy.matching)  # low confidence
    assert not accept_llm_pairing(PO, 99, 0.99, policy.matching)  # invented PO line
    assert not accept_llm_pairing(PO, None, 0.99, policy.matching)


def test_arithmetic_checks(policy: Policy) -> None:
    good = make_invoice(ln("2", "100"))
    assert check_arithmetic(good, policy.matching) == []
    bad_total = make_invoice(ln("2", "100"), total=Decimal("210"))
    assert codes(check_arithmetic(bad_total, policy.matching)) == {("total_mismatch", True)}
    rounding = make_invoice(ln("2", "100"), total=Decimal("200.04"))
    assert check_arithmetic(rounding, policy.matching) == []


def test_document_checks() -> None:
    invoice = make_invoice(ln("1", "100"))
    assert check_documents(invoice, SUPPLIER, PO, [RECEIPT]) == []
    assert {d.code for d in check_documents(invoice, None, PO, [RECEIPT])} == {
        DiscrepancyCode.UNKNOWN_SUPPLIER
    }
    other = SUPPLIER.model_copy(update={"supplier_id": "S2"})
    assert {d.code for d in check_documents(invoice, other, PO, [])} == {
        DiscrepancyCode.SUPPLIER_MISMATCH,
        DiscrepancyCode.MISSING_RECEIPT,
    }
    closed = PO.model_copy(update={"status": "closed", "currency": "USD"})
    assert {d.code for d in check_documents(invoice, SUPPLIER, closed, [RECEIPT])} == {
        DiscrepancyCode.PO_NOT_OPEN,
        DiscrepancyCode.CURRENCY_MISMATCH,
    }
    assert {d.code for d in check_documents(invoice, SUPPLIER, None, [])} == {
        DiscrepancyCode.MISSING_PO
    }


def test_duplicates_exact_and_suspected() -> None:
    invoice = make_invoice(ln("1", "100"), number="inv 1")
    prior = RegisteredInvoice(
        supplier_id="S1",
        invoice_number="INV-1",
        invoice_number_norm="INV1",
        invoice_date=date(2026, 10, 20),
        total=Decimal(100),
        currency="EUR",
        status="approved",
        run_id="r0",
    )
    exact, suspects = find_duplicates(invoice, "S1", [prior], suspect_same_amount_and_date=True)
    assert exact == prior
    assert suspects == []

    renamed = prior.model_copy(update={"invoice_number": "INV-9", "invoice_number_norm": "INV9"})
    exact, suspects = find_duplicates(invoice, "S1", [renamed], suspect_same_amount_and_date=True)
    assert exact is None
    assert suspects == [renamed]

    rejected = prior.model_copy(update={"status": "rejected"})
    exact, _ = find_duplicates(invoice, "S1", [rejected], suspect_same_amount_and_date=True)
    assert exact is None  # a rejected invoice may be resubmitted after correction

    exact, suspects = find_duplicates(invoice, "S2", [prior], suspect_same_amount_and_date=True)
    assert (exact, suspects) == (None, [])
