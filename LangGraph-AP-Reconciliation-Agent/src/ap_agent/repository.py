"""SQLite repository standing in for the ERP: master data, documents and AP side effects.

Side effects (payment release, rejection with supplier query) are idempotent by key: a node
that is re-executed after a crash or a resume writes nothing twice. A unique constraint on
(supplier, normalised invoice number) for approved invoices is the last line of defence
against paying the same invoice from two concurrent runs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ap_agent.domain import (
    GoodsReceipt,
    Invoice,
    LinePair,
    POLine,
    PurchaseOrder,
    ReceiptLine,
    RegisteredInvoice,
    Supplier,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    vat_id TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS purchase_orders (
    po_number TEXT PRIMARY KEY,
    supplier_id TEXT NOT NULL REFERENCES suppliers(supplier_id),
    currency TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS po_lines (
    po_number TEXT NOT NULL REFERENCES purchase_orders(po_number),
    line_no INTEGER NOT NULL,
    sku TEXT,
    description TEXT NOT NULL,
    quantity TEXT NOT NULL,
    unit_price TEXT NOT NULL,
    PRIMARY KEY (po_number, line_no)
);
CREATE TABLE IF NOT EXISTS goods_receipts (
    receipt_id TEXT PRIMARY KEY,
    po_number TEXT NOT NULL REFERENCES purchase_orders(po_number),
    received_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS receipt_lines (
    receipt_id TEXT NOT NULL REFERENCES goods_receipts(receipt_id),
    po_line_no INTEGER NOT NULL,
    quantity TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS registered_invoices (
    supplier_id TEXT NOT NULL,
    invoice_number TEXT NOT NULL,
    invoice_number_norm TEXT NOT NULL,
    invoice_date TEXT NOT NULL,
    total TEXT NOT NULL,
    currency TEXT NOT NULL,
    status TEXT NOT NULL,
    run_id TEXT NOT NULL,
    po_number TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_registered_approved
    ON registered_invoices (supplier_id, invoice_number_norm) WHERE status = 'approved';
CREATE TABLE IF NOT EXISTS invoiced_quantities (
    run_id TEXT NOT NULL,
    po_number TEXT NOT NULL,
    po_line_no INTEGER NOT NULL,
    quantity TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payments (
    idempotency_key TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    supplier_id TEXT NOT NULL,
    invoice_number TEXT NOT NULL,
    amount TEXT NOT NULL,
    currency TEXT NOT NULL,
    approved_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rejections (
    idempotency_key TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    supplier_id TEXT,
    invoice_number TEXT NOT NULL,
    reason TEXT NOT NULL,
    rejected_by TEXT NOT NULL,
    supplier_query TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    invoice_number TEXT,
    supplier_vat_id TEXT,
    total TEXT,
    currency TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class DuplicatePaymentError(RuntimeError):
    """Another run already approved this supplier invoice number."""


class PaymentRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    idempotency_key: str
    run_id: str
    supplier_id: str
    invoice_number: str
    amount: Decimal
    currency: str
    approved_by: str
    created_at: str


class RejectionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    idempotency_key: str
    run_id: str
    supplier_id: str | None
    invoice_number: str
    reason: str
    rejected_by: str
    supplier_query: str | None
    created_at: str


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    status: str
    invoice_number: str | None
    supplier_vat_id: str | None
    total: Decimal | None
    currency: str | None
    created_at: str
    updated_at: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Repository:
    def __init__(self, path: Path | str) -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.RLock()
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def _query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    # ------------------------------------------------------------------------- seeding

    def is_seeded(self) -> bool:
        return bool(self._query("SELECT 1 FROM suppliers LIMIT 1"))

    def seed(self, data: dict[str, Any]) -> None:
        with self._tx() as conn:
            for s in data.get("suppliers", []):
                conn.execute(
                    "INSERT INTO suppliers VALUES (?, ?, ?, ?)",
                    (s["supplier_id"], s["name"], s["vat_id"], s.get("status", "active")),
                )
            for po in data.get("purchase_orders", []):
                conn.execute(
                    "INSERT INTO purchase_orders VALUES (?, ?, ?, ?)",
                    (po["po_number"], po["supplier_id"], po["currency"], po["status"]),
                )
                for ln in po["lines"]:
                    conn.execute(
                        "INSERT INTO po_lines VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            po["po_number"],
                            ln["line_no"],
                            ln.get("sku"),
                            ln["description"],
                            str(ln["quantity"]),
                            str(ln["unit_price"]),
                        ),
                    )
            for gr in data.get("goods_receipts", []):
                conn.execute(
                    "INSERT INTO goods_receipts VALUES (?, ?, ?)",
                    (gr["receipt_id"], gr["po_number"], gr["received_on"]),
                )
                for ln in gr["lines"]:
                    conn.execute(
                        "INSERT INTO receipt_lines VALUES (?, ?, ?)",
                        (gr["receipt_id"], ln["po_line_no"], str(ln["quantity"])),
                    )
            for inv in data.get("registered_invoices", []):
                conn.execute(
                    "INSERT INTO registered_invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        inv["supplier_id"],
                        inv["invoice_number"],
                        inv["invoice_number_norm"],
                        inv["invoice_date"],
                        str(inv["total"]),
                        inv["currency"],
                        inv["status"],
                        inv["run_id"],
                        inv.get("po_number"),
                    ),
                )
                for ln in inv.get("lines", []):
                    conn.execute(
                        "INSERT INTO invoiced_quantities VALUES (?, ?, ?, ?)",
                        (inv["run_id"], inv["po_number"], ln["po_line_no"], str(ln["quantity"])),
                    )

    def seed_from_file(self, path: Path) -> None:
        self.seed(json.loads(path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------------- reads (tools)

    def get_supplier_by_vat(self, vat_id: str) -> Supplier | None:
        rows = self._query("SELECT * FROM suppliers WHERE vat_id = ?", (vat_id,))
        return Supplier.model_validate(dict(rows[0])) if rows else None

    def get_purchase_order(self, po_number: str) -> PurchaseOrder | None:
        rows = self._query("SELECT * FROM purchase_orders WHERE po_number = ?", (po_number,))
        if not rows:
            return None
        lines = self._query(
            "SELECT * FROM po_lines WHERE po_number = ? ORDER BY line_no", (po_number,)
        )
        return PurchaseOrder(
            po_number=rows[0]["po_number"],
            supplier_id=rows[0]["supplier_id"],
            currency=rows[0]["currency"],
            status=rows[0]["status"],
            lines=tuple(
                POLine(
                    line_no=r["line_no"],
                    sku=r["sku"],
                    description=r["description"],
                    quantity=Decimal(r["quantity"]),
                    unit_price=Decimal(r["unit_price"]),
                )
                for r in lines
            ),
        )

    def get_goods_receipts(self, po_number: str) -> list[GoodsReceipt]:
        receipts = self._query(
            "SELECT * FROM goods_receipts WHERE po_number = ? ORDER BY receipt_id", (po_number,)
        )
        result: list[GoodsReceipt] = []
        for r in receipts:
            lines = self._query(
                "SELECT * FROM receipt_lines WHERE receipt_id = ?", (r["receipt_id"],)
            )
            result.append(
                GoodsReceipt(
                    receipt_id=r["receipt_id"],
                    po_number=r["po_number"],
                    received_on=date.fromisoformat(r["received_on"]),
                    lines=tuple(
                        ReceiptLine(po_line_no=ln["po_line_no"], quantity=Decimal(ln["quantity"]))
                        for ln in lines
                    ),
                )
            )
        return result

    def get_invoiced_quantities(self, po_number: str, *, exclude_run_id: str) -> dict[int, Decimal]:
        """Quantities already billed on approved invoices, per PO line."""
        rows = self._query(
            "SELECT po_line_no, quantity FROM invoiced_quantities "
            "WHERE po_number = ? AND run_id != ?",
            (po_number, exclude_run_id),
        )
        totals: dict[int, Decimal] = {}
        for r in rows:
            totals[r["po_line_no"]] = totals.get(r["po_line_no"], Decimal(0)) + Decimal(
                r["quantity"]
            )
        return totals

    def find_registered_invoices(self, supplier_id: str) -> list[RegisteredInvoice]:
        rows = self._query(
            "SELECT supplier_id, invoice_number, invoice_number_norm, invoice_date, total, "
            "currency, status, run_id FROM registered_invoices WHERE supplier_id = ?",
            (supplier_id,),
        )
        return [RegisteredInvoice.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------------------------- side effects

    def release_payment(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        supplier_id: str,
        invoice: Invoice,
        line_pairs: Sequence[LinePair],
        approved_by: str,
    ) -> PaymentRecord:
        """Register the invoice as approved and queue its payment, exactly once per key."""
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM payments WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                return PaymentRecord.model_validate(dict(existing))
            try:
                conn.execute(
                    "INSERT INTO registered_invoices VALUES (?, ?, ?, ?, ?, ?, 'approved', ?, ?)",
                    (
                        supplier_id,
                        invoice.invoice_number,
                        invoice.invoice_number_norm,
                        invoice.invoice_date.isoformat(),
                        str(invoice.total),
                        invoice.currency,
                        run_id,
                        invoice.po_number,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicatePaymentError(
                    f"Invoice {invoice.invoice_number} from {supplier_id} is already approved."
                ) from exc
            if invoice.po_number:
                for pair in line_pairs:
                    if pair.po_line_no is None:
                        continue
                    conn.execute(
                        "INSERT INTO invoiced_quantities VALUES (?, ?, ?, ?)",
                        (
                            run_id,
                            invoice.po_number,
                            pair.po_line_no,
                            str(invoice.lines[pair.invoice_line - 1].quantity),
                        ),
                    )
            record = PaymentRecord(
                idempotency_key=idempotency_key,
                run_id=run_id,
                supplier_id=supplier_id,
                invoice_number=invoice.invoice_number,
                amount=invoice.total,
                currency=invoice.currency,
                approved_by=approved_by,
                created_at=_now(),
            )
            conn.execute(
                "INSERT INTO payments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.idempotency_key,
                    record.run_id,
                    record.supplier_id,
                    record.invoice_number,
                    str(record.amount),
                    record.currency,
                    record.approved_by,
                    record.created_at,
                ),
            )
            return record

    def record_rejection(
        self,
        *,
        idempotency_key: str,
        run_id: str,
        supplier_id: str | None,
        invoice: Invoice,
        reason: str,
        rejected_by: str,
        supplier_query: str | None,
    ) -> RejectionRecord:
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM rejections WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                return RejectionRecord.model_validate(dict(existing))
            record = RejectionRecord(
                idempotency_key=idempotency_key,
                run_id=run_id,
                supplier_id=supplier_id,
                invoice_number=invoice.invoice_number,
                reason=reason,
                rejected_by=rejected_by,
                supplier_query=supplier_query,
                created_at=_now(),
            )
            conn.execute(
                "INSERT INTO rejections VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.idempotency_key,
                    record.run_id,
                    record.supplier_id,
                    record.invoice_number,
                    record.reason,
                    record.rejected_by,
                    record.supplier_query,
                    record.created_at,
                ),
            )
            if supplier_id is not None:
                conn.execute(
                    "INSERT INTO registered_invoices VALUES (?, ?, ?, ?, ?, ?, 'rejected', ?, ?)",
                    (
                        supplier_id,
                        invoice.invoice_number,
                        invoice.invoice_number_norm,
                        invoice.invoice_date.isoformat(),
                        str(invoice.total),
                        invoice.currency,
                        run_id,
                        invoice.po_number,
                    ),
                )
            return record

    def payments(self, run_id: str | None = None) -> list[PaymentRecord]:
        rows = (
            self._query("SELECT * FROM payments WHERE run_id = ?", (run_id,))
            if run_id is not None
            else self._query("SELECT * FROM payments")
        )
        return [PaymentRecord.model_validate(dict(r)) for r in rows]

    def rejections(self, run_id: str | None = None) -> list[RejectionRecord]:
        rows = (
            self._query("SELECT * FROM rejections WHERE run_id = ?", (run_id,))
            if run_id is not None
            else self._query("SELECT * FROM rejections")
        )
        return [RejectionRecord.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------------------------- run registry

    def upsert_run(
        self,
        run_id: str,
        status: str,
        *,
        invoice_number: str | None = None,
        supplier_vat_id: str | None = None,
        total: Decimal | None = None,
        currency: str | None = None,
    ) -> None:
        now = _now()
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET status = excluded.status, "
                "invoice_number = COALESCE(excluded.invoice_number, runs.invoice_number), "
                "supplier_vat_id = COALESCE(excluded.supplier_vat_id, runs.supplier_vat_id), "
                "total = COALESCE(excluded.total, runs.total), "
                "currency = COALESCE(excluded.currency, runs.currency), "
                "updated_at = excluded.updated_at",
                (
                    run_id,
                    status,
                    invoice_number,
                    supplier_vat_id,
                    str(total) if total is not None else None,
                    currency,
                    now,
                    now,
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        rows = self._query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return RunRecord.model_validate(dict(rows[0])) if rows else None

    def list_runs(
        self, status: Literal["running", "awaiting_review", "approved", "rejected", "failed"]
    ) -> list[RunRecord]:
        rows = self._query("SELECT * FROM runs WHERE status = ? ORDER BY created_at", (status,))
        return [RunRecord.model_validate(dict(r)) for r in rows]
