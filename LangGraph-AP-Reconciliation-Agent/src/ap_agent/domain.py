"""Domain model: master data, documents, discrepancies and review decisions.

Money and quantities are `Decimal` in code. Graph state holds these models dumped to JSON
(`model_dump(mode="json")`), so checkpoints contain plain JSON and never pickled objects.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ----------------------------------------------------------------------------- master data


class Supplier(Frozen):
    supplier_id: str
    name: str
    vat_id: str
    status: Literal["active", "blocked"] = "active"


class POLine(Frozen):
    line_no: int
    sku: str | None
    description: str
    quantity: Decimal
    unit_price: Decimal


class PurchaseOrder(Frozen):
    po_number: str
    supplier_id: str
    currency: str
    status: Literal["open", "closed"]
    lines: tuple[POLine, ...]

    def line(self, line_no: int) -> POLine | None:
        return next((ln for ln in self.lines if ln.line_no == line_no), None)


class ReceiptLine(Frozen):
    po_line_no: int
    quantity: Decimal


class GoodsReceipt(Frozen):
    receipt_id: str
    po_number: str
    received_on: date
    lines: tuple[ReceiptLine, ...]


class RegisteredInvoice(Frozen):
    """An invoice that already reached a final decision (used for duplicate detection)."""

    supplier_id: str
    invoice_number: str
    invoice_number_norm: str
    invoice_date: date
    total: Decimal
    currency: str
    status: Literal["approved", "rejected"]
    run_id: str


# ----------------------------------------------------------------------------- the invoice


class InvoiceLine(Frozen):
    description: str
    sku: str | None = None
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal
    po_line_no: int | None = None
    """Set only when the supplier printed a PO line reference or a reviewer assigned one."""


class Invoice(Frozen):
    invoice_number: str
    invoice_date: date
    supplier_name: str
    supplier_vat_id: str
    po_number: str | None
    currency: str
    lines: tuple[InvoiceLine, ...] = Field(min_length=1)
    subtotal: Decimal
    tax: Decimal
    total: Decimal

    @property
    def invoice_number_norm(self) -> str:
        return normalize_document_number(self.invoice_number)


def normalize_document_number(value: str) -> str:
    """`bl-2024/0042 ` and `BL 2024 0042` are the same document number."""
    return re.sub(r"[^0-9A-Z]", "", value.upper())


# ----------------------------------------------------------------------------- matching


class DiscrepancyCode(StrEnum):
    DUPLICATE_INVOICE = "duplicate_invoice"
    SUSPECTED_DUPLICATE = "suspected_duplicate"
    UNKNOWN_SUPPLIER = "unknown_supplier"
    SUPPLIER_BLOCKED = "supplier_blocked"
    MISSING_PO = "missing_po"
    PO_NOT_OPEN = "po_not_open"
    SUPPLIER_MISMATCH = "supplier_mismatch"
    CURRENCY_MISMATCH = "currency_mismatch"
    MISSING_RECEIPT = "missing_receipt"
    UNMATCHED_LINE = "unmatched_line"
    PRICE_VARIANCE = "price_variance"
    QUANTITY_EXCEEDS_RECEIPT = "quantity_exceeds_receipt"
    TOTAL_MISMATCH = "total_mismatch"


class Discrepancy(Frozen):
    code: DiscrepancyCode
    blocking: bool
    """Blocking discrepancies stop auto-approval; non-blocking ones are recorded only."""
    message: str
    invoice_line: int | None = None
    po_line_no: int | None = None
    expected: str | None = None
    actual: str | None = None
    variance_amount: Decimal | None = None


class LinePair(Frozen):
    invoice_line: int
    po_line_no: int | None
    method: Literal["sku", "reference", "reviewer", "llm", "none"]
    confidence: float | None = None
    rationale: str | None = None


# ----------------------------------------------------------------------------- review


class LineEdit(Frozen):
    invoice_line: int
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    po_line_no: int | None = None


class InvoiceEdits(Frozen):
    """Corrections a reviewer may apply before the invoice is matched again."""

    po_number: str | None = None
    lines: tuple[LineEdit, ...] = ()


class ReviewAction(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


class ReviewDecision(Frozen):
    """The value a reviewer resumes the interrupted graph with."""

    action: ReviewAction
    reviewer: str = Field(min_length=1)
    comment: str | None = None
    edits: InvoiceEdits | None = None


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


TERMINAL_STATUSES = frozenset({RunStatus.APPROVED, RunStatus.REJECTED, RunStatus.FAILED})
