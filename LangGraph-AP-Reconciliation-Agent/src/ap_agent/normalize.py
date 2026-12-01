"""Turn an extracted supplier invoice (loosely typed JSON) into a validated `Invoice`.

Upstream extraction (OCR or e-invoice parsing) is out of scope; its output is modelled as a
JSON object whose values may be strings with thousands separators, European dates or blank
optional fields. Anything that cannot be parsed is a hard failure, not something to guess.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import ValidationError

from ap_agent.domain import Invoice, InvoiceLine

_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y")


class InvoiceFormatError(ValueError):
    """The extracted invoice is malformed or incomplete."""


def parse_amount(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise InvoiceFormatError(f"{field}: expected a number, got a boolean")
    if isinstance(value, int | Decimal):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        cleaned = re.sub(r"[\s,]", "", value)
        try:
            return Decimal(cleaned)
        except InvalidOperation:
            pass
    raise InvoiceFormatError(f"{field}: {value!r} is not a valid amount")


def parse_date(value: Any, field: str) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(value.strip(), fmt).date()  # noqa: DTZ007
            except ValueError:
                continue
    raise InvoiceFormatError(f"{field}: {value!r} is not a recognised date")


def _text(raw: Mapping[str, Any], key: str, *, required: bool = True) -> str | None:
    value = raw.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise InvoiceFormatError(f"{key}: missing")
        return None
    if not isinstance(value, str | int):
        raise InvoiceFormatError(f"{key}: expected text")
    return str(value).strip()


def normalize_invoice(raw: Mapping[str, Any]) -> Invoice:
    raw_lines = raw.get("lines")
    if not isinstance(raw_lines, list) or not raw_lines:
        raise InvoiceFormatError("lines: an invoice needs at least one line")

    lines: list[InvoiceLine] = []
    for index, item in enumerate(raw_lines, start=1):
        if not isinstance(item, Mapping):
            raise InvoiceFormatError(f"lines[{index}]: expected an object")
        quantity = parse_amount(item.get("quantity"), f"lines[{index}].quantity")
        unit_price = parse_amount(item.get("unit_price"), f"lines[{index}].unit_price")
        amount = (
            parse_amount(item["amount"], f"lines[{index}].amount")
            if item.get("amount") is not None
            else (quantity * unit_price).quantize(Decimal("0.01"))
        )
        po_line = item.get("po_line_no")
        lines.append(
            InvoiceLine(
                description=_text(item, "description") or "",
                sku=(_text(item, "sku", required=False) or "").upper() or None,
                quantity=quantity,
                unit_price=unit_price,
                amount=amount,
                po_line_no=int(po_line) if po_line not in (None, "") else None,
            )
        )

    try:
        return Invoice(
            invoice_number=_text(raw, "invoice_number") or "",
            invoice_date=parse_date(raw.get("invoice_date"), "invoice_date"),
            supplier_name=_text(raw, "supplier_name") or "",
            supplier_vat_id=re.sub(r"\s", "", (_text(raw, "supplier_vat_id") or "").upper()),
            po_number=(_text(raw, "po_number", required=False) or "").upper() or None,
            currency=(_text(raw, "currency") or "").upper(),
            lines=tuple(lines),
            subtotal=parse_amount(raw.get("subtotal"), "subtotal"),
            tax=parse_amount(raw.get("tax", "0"), "tax"),
            total=parse_amount(raw.get("total"), "total"),
        )
    except ValidationError as exc:
        raise InvoiceFormatError(str(exc)) from exc
