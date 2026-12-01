"""Deterministic three-way match rules: invoice vs purchase order vs goods receipt.

Every function here is pure. All arithmetic, tolerance and routing-relevant decisions are
made in this module; the LLM only proposes line pairings (validated here) and explains
discrepancies to the reviewer.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal

from ap_agent.domain import (
    Discrepancy,
    DiscrepancyCode,
    GoodsReceipt,
    Invoice,
    LinePair,
    PurchaseOrder,
    RegisteredInvoice,
    Supplier,
)
from ap_agent.policy import MatchingPolicy

_CENT = Decimal("0.01")
_HUNDRED = Decimal(100)


def _money(value: Decimal) -> str:
    return str(value.quantize(_CENT))


# ----------------------------------------------------------------------------- duplicates


def find_duplicates(
    invoice: Invoice,
    supplier_id: str,
    registered: Iterable[RegisteredInvoice],
    *,
    suspect_same_amount_and_date: bool,
) -> tuple[RegisteredInvoice | None, list[RegisteredInvoice]]:
    """Return (exact duplicate already approved, suspected duplicates)."""
    exact: RegisteredInvoice | None = None
    suspects: list[RegisteredInvoice] = []
    for prior in registered:
        if prior.supplier_id != supplier_id:
            continue
        if prior.invoice_number_norm == invoice.invoice_number_norm:
            if prior.status == "approved":
                exact = prior
        elif (
            suspect_same_amount_and_date
            and prior.total == invoice.total
            and prior.invoice_date == invoice.invoice_date
        ):
            suspects.append(prior)
    return exact, suspects


# ----------------------------------------------------------------------------- documents


def check_arithmetic(invoice: Invoice, policy: MatchingPolicy) -> list[Discrepancy]:
    tol = policy.total_tolerance_abs
    found: list[Discrepancy] = []
    for index, line in enumerate(invoice.lines, start=1):
        computed = (line.quantity * line.unit_price).quantize(_CENT)
        if abs(computed - line.amount) > tol:
            found.append(
                Discrepancy(
                    code=DiscrepancyCode.TOTAL_MISMATCH,
                    blocking=True,
                    message=f"Line {index}: quantity x unit price is {_money(computed)}, "
                    f"line amount is {_money(line.amount)}.",
                    invoice_line=index,
                    expected=_money(computed),
                    actual=_money(line.amount),
                    variance_amount=line.amount - computed,
                )
            )
    line_sum = sum((ln.amount for ln in invoice.lines), Decimal(0))
    if abs(line_sum - invoice.subtotal) > tol:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.TOTAL_MISMATCH,
                blocking=True,
                message=f"Lines add up to {_money(line_sum)}, subtotal is "
                f"{_money(invoice.subtotal)}.",
                expected=_money(line_sum),
                actual=_money(invoice.subtotal),
                variance_amount=invoice.subtotal - line_sum,
            )
        )
    if abs(invoice.subtotal + invoice.tax - invoice.total) > tol:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.TOTAL_MISMATCH,
                blocking=True,
                message=f"Subtotal plus tax is {_money(invoice.subtotal + invoice.tax)}, "
                f"total is {_money(invoice.total)}.",
                expected=_money(invoice.subtotal + invoice.tax),
                actual=_money(invoice.total),
                variance_amount=invoice.total - invoice.subtotal - invoice.tax,
            )
        )
    return found


def check_documents(
    invoice: Invoice,
    supplier: Supplier | None,
    po: PurchaseOrder | None,
    receipts: Sequence[GoodsReceipt],
) -> list[Discrepancy]:
    found: list[Discrepancy] = []
    if supplier is None:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.UNKNOWN_SUPPLIER,
                blocking=True,
                message=f"No supplier with VAT id {invoice.supplier_vat_id} in master data.",
                actual=invoice.supplier_vat_id,
            )
        )
    elif supplier.status == "blocked":
        found.append(
            Discrepancy(
                code=DiscrepancyCode.SUPPLIER_BLOCKED,
                blocking=True,
                message=f"Supplier {supplier.supplier_id} is blocked for payment.",
                actual=supplier.supplier_id,
            )
        )

    if po is None:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.MISSING_PO,
                blocking=True,
                message=(
                    f"Purchase order {invoice.po_number} was not found."
                    if invoice.po_number
                    else "The invoice does not reference a purchase order."
                ),
                actual=invoice.po_number,
            )
        )
        return found

    if po.status != "open":
        found.append(
            Discrepancy(
                code=DiscrepancyCode.PO_NOT_OPEN,
                blocking=True,
                message=f"Purchase order {po.po_number} is {po.status}.",
                actual=po.status,
            )
        )
    if supplier is not None and po.supplier_id != supplier.supplier_id:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.SUPPLIER_MISMATCH,
                blocking=True,
                message=f"Purchase order {po.po_number} belongs to supplier {po.supplier_id}, "
                f"the invoice was issued by {supplier.supplier_id}.",
                expected=po.supplier_id,
                actual=supplier.supplier_id,
            )
        )
    if po.currency != invoice.currency:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.CURRENCY_MISMATCH,
                blocking=True,
                message=f"Purchase order is in {po.currency}, invoice is in {invoice.currency}.",
                expected=po.currency,
                actual=invoice.currency,
            )
        )
    if not receipts:
        found.append(
            Discrepancy(
                code=DiscrepancyCode.MISSING_RECEIPT,
                blocking=True,
                message=f"No goods receipt has been posted for {po.po_number}.",
            )
        )
    return found


# ----------------------------------------------------------------------------- line pairing


def pair_by_rules(invoice: Invoice, po: PurchaseOrder) -> tuple[list[LinePair], list[int]]:
    """Pair invoice lines with PO lines by explicit reference or SKU.

    Returns the pairs found and the 1-based indexes of lines that need judgement.
    """
    by_sku = {ln.sku: ln.line_no for ln in po.lines if ln.sku}
    pairs: list[LinePair] = []
    unresolved: list[int] = []
    for index, line in enumerate(invoice.lines, start=1):
        if line.po_line_no is not None and po.line(line.po_line_no) is not None:
            pairs.append(
                LinePair(invoice_line=index, po_line_no=line.po_line_no, method="reference")
            )
        elif line.sku and line.sku in by_sku:
            pairs.append(LinePair(invoice_line=index, po_line_no=by_sku[line.sku], method="sku"))
        else:
            unresolved.append(index)
    return pairs, unresolved


def accept_llm_pairing(
    po: PurchaseOrder,
    proposed_po_line: int | None,
    confidence: float,
    policy: MatchingPolicy,
) -> bool:
    """A model proposal is only accepted if it names a real PO line with enough confidence."""
    return (
        proposed_po_line is not None
        and po.line(proposed_po_line) is not None
        and confidence >= policy.description_min_confidence
    )


# ----------------------------------------------------------------------------- line matching


def received_quantities(receipts: Iterable[GoodsReceipt]) -> dict[int, Decimal]:
    totals: dict[int, Decimal] = defaultdict(Decimal)
    for receipt in receipts:
        for line in receipt.lines:
            totals[line.po_line_no] += line.quantity
    return dict(totals)


def match_lines(
    invoice: Invoice,
    po: PurchaseOrder,
    pairs: Sequence[LinePair],
    received: Mapping[int, Decimal],
    previously_invoiced: Mapping[int, Decimal],
    policy: MatchingPolicy,
) -> list[Discrepancy]:
    found: list[Discrepancy] = []
    billed: dict[int, Decimal] = defaultdict(Decimal)

    for pair in sorted(pairs, key=lambda p: p.invoice_line):
        line = invoice.lines[pair.invoice_line - 1]
        po_line = po.line(pair.po_line_no) if pair.po_line_no is not None else None
        if po_line is None:
            found.append(
                Discrepancy(
                    code=DiscrepancyCode.UNMATCHED_LINE,
                    blocking=True,
                    message=f"Line {pair.invoice_line} ({line.description!r}) does not match "
                    f"any line on {po.po_number}.",
                    invoice_line=pair.invoice_line,
                )
            )
            continue

        billed[po_line.line_no] += line.quantity

        variance = line.unit_price - po_line.unit_price
        if variance > 0:
            pct = (variance / po_line.unit_price * _HUNDRED) if po_line.unit_price else _HUNDRED
            amount = (variance * line.quantity).quantize(_CENT)
            within = (
                pct <= policy.price_tolerance_pct and amount <= policy.price_tolerance_abs_per_line
            )
            found.append(
                Discrepancy(
                    code=DiscrepancyCode.PRICE_VARIANCE,
                    blocking=not within,
                    message=f"Line {pair.invoice_line}: unit price {line.unit_price} vs PO "
                    f"{po_line.unit_price} (+{pct.quantize(_CENT)} %, {_money(amount)} on the "
                    f"line); {'within' if within else 'beyond'} tolerance.",
                    invoice_line=pair.invoice_line,
                    po_line_no=po_line.line_no,
                    expected=str(po_line.unit_price),
                    actual=str(line.unit_price),
                    variance_amount=amount,
                )
            )

    if not received:
        # No receipt at all is reported once, as `missing_receipt`, by `check_documents`.
        return found
    for po_line_no, quantity in sorted(billed.items()):
        po_line = po.line(po_line_no)
        assert po_line is not None  # noqa: S101 - billed only holds lines that exist
        available = received.get(po_line_no, Decimal(0)) - previously_invoiced.get(
            po_line_no, Decimal(0)
        )
        if quantity > available + policy.quantity_tolerance_units:
            excess = quantity - available
            found.append(
                Discrepancy(
                    code=DiscrepancyCode.QUANTITY_EXCEEDS_RECEIPT,
                    blocking=True,
                    message=f"PO line {po_line_no} ({po_line.description}): invoiced {quantity}, "
                    f"received and not yet invoiced {available}.",
                    po_line_no=po_line_no,
                    expected=str(available),
                    actual=str(quantity),
                    variance_amount=(excess * po_line.unit_price).quantize(_CENT),
                )
            )
    return found


def has_blocking(discrepancies: Iterable[Discrepancy]) -> bool:
    return any(d.blocking for d in discrepancies)
