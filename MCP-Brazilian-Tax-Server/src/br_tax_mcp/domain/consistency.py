"""NF-e internal consistency: recompute item values and totals and compare with what is declared.

These are arithmetic checks in the spirit of the SEFAZ authorization rules (item value,
tax = base x rate, ICMSTot = sum of items, vNF formula, access key vs. ide fields). They
do not replace schema validation, signature verification or the full rule set of the MOC.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from br_tax_mcp.domain.access_key import parse_access_key
from br_tax_mcp.domain.documents import validate_cnpj, validate_cpf
from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.nfe_xml import Item, NFeDocument, Party
from br_tax_mcp.domain.taxes import ZERO, apply_rate, money

DEFAULT_TOLERANCE = Decimal("0.01")


class Finding(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    location: str
    message: str
    declared: str | None = None
    computed: str | None = None


class ComputedTotals(BaseModel):
    products: Decimal
    discount: Decimal
    freight: Decimal
    insurance: Decimal
    other_expenses: Decimal
    icms_base: Decimal
    icms: Decimal
    icms_desonerated: Decimal
    st_base: Decimal
    st: Decimal
    ipi: Decimal
    pis: Decimal
    cofins: Decimal
    invoice_total: Decimal = Field(description="vNF recomputed from the item sums.")


class ConsistencyReport(BaseModel):
    access_key: str | None
    consistent: bool = Field(description="True when there are no error findings.")
    error_count: int
    warning_count: int
    items_checked: int
    tolerance: Decimal
    findings: list[Finding]
    computed_totals: ComputedTotals
    scope_note: str


def _invoice_total(  # noqa: PLR0913 - one argument per term of the vNF formula
    *,
    products: Decimal,
    discount: Decimal,
    icms_desonerated: Decimal,
    st: Decimal,
    fcp_st: Decimal,
    freight: Decimal,
    insurance: Decimal,
    other: Decimal,
    import_tax: Decimal,
    ipi: Decimal,
    ipi_returned: Decimal,
) -> Decimal:
    """vNF for goods: vProd - vDesc - vICMSDeson + vST + vFCPST + vFrete + vSeg + vOutro
    + vII + vIPI + vIPIDevol."""
    return money(
        products
        - discount
        - icms_desonerated
        + st
        + fcp_st
        + freight
        + insurance
        + other
        + import_tax
        + ipi
        + ipi_returned
    )


class _Checker:
    def __init__(self, tolerance: Decimal) -> None:
        self.tolerance = tolerance
        self.findings: list[Finding] = []

    def compare(
        self, code: str, location: str, label: str, declared: Decimal, computed: Decimal
    ) -> None:
        if abs(declared - computed) > self.tolerance:
            self.findings.append(
                Finding(
                    severity="error",
                    code=code,
                    location=location,
                    message=f"{label}: declared {declared} but recomputed {computed} "
                    f"(difference {declared - computed}).",
                    declared=str(declared),
                    computed=str(computed),
                )
            )

    def add(
        self, severity: Literal["error", "warning"], code: str, location: str, msg: str
    ) -> None:
        self.findings.append(Finding(severity=severity, code=code, location=location, message=msg))


def _check_item(check: _Checker, item: Item) -> None:
    loc = f"det[nItem={item.number}]"
    check.compare(
        "ITEM_GROSS_VALUE",
        f"{loc}/prod/vProd",
        "Item value (qCom x vUnCom)",
        item.gross_value,
        money(item.quantity * item.unit_price),
    )
    if item.icms is None:
        check.add("warning", "ITEM_NO_ICMS", loc, "Item has no ICMS group.")
    elif item.icms.rate > 0 or item.icms.amount > 0:
        check.compare(
            "ITEM_ICMS",
            f"{loc}/imposto/ICMS/{item.icms.group}",
            "ICMS (vBC x pICMS)",
            item.icms.amount,
            apply_rate(item.icms.base, item.icms.rate),
        )
    taxes = (("IPI", item.ipi), ("PIS", item.pis), ("COFINS", item.cofins))
    for name, tax in taxes:
        if tax is not None and (tax.rate > 0 or tax.amount > 0):
            check.compare(
                f"ITEM_{name}",
                f"{loc}/imposto/{name}/{tax.group}",
                f"{name} (vBC x p{name})",
                tax.amount,
                apply_rate(tax.base, tax.rate),
            )


def _sum(items: list[Item], get: Callable[[Item], Decimal]) -> Decimal:
    return sum((get(i) for i in items), ZERO)


def _computed_totals(doc: NFeDocument) -> ComputedTotals:
    items = doc.items

    def icms(i: Item) -> Decimal:
        return i.icms.amount if i.icms else ZERO

    totals = ComputedTotals(
        products=_sum(items, lambda i: i.gross_value),
        discount=_sum(items, lambda i: i.discount),
        freight=_sum(items, lambda i: i.freight),
        insurance=_sum(items, lambda i: i.insurance),
        other_expenses=_sum(items, lambda i: i.other_expenses),
        icms_base=_sum(items, lambda i: i.icms.base if i.icms else ZERO),
        icms=_sum(items, icms),
        icms_desonerated=_sum(items, lambda i: i.icms.desonerated_amount if i.icms else ZERO),
        st_base=_sum(items, lambda i: i.icms.st_base if i.icms else ZERO),
        st=_sum(items, lambda i: i.icms.st_amount if i.icms else ZERO),
        ipi=_sum(items, lambda i: i.ipi.amount if i.ipi else ZERO),
        pis=_sum(items, lambda i: i.pis.amount if i.pis else ZERO),
        cofins=_sum(items, lambda i: i.cofins.amount if i.cofins else ZERO),
        invoice_total=ZERO,
    )
    declared = doc.totals
    totals.invoice_total = _invoice_total(
        products=totals.products,
        discount=totals.discount,
        icms_desonerated=totals.icms_desonerated,
        st=totals.st,
        fcp_st=declared.fcp_st,
        freight=totals.freight,
        insurance=totals.insurance,
        other=totals.other_expenses,
        import_tax=declared.import_tax,
        ipi=totals.ipi,
        ipi_returned=declared.ipi_returned,
    )
    return totals


def _check_party(check: _Checker, party: Party | None, location: str) -> None:
    if party is None or party.document is None or party.document_type == "foreign":
        return
    validator = validate_cnpj if party.document_type == "CNPJ" else validate_cpf
    result = validator(party.document)
    if not result.valid:
        check.add(
            "error",
            f"{location.upper()}_DOCUMENT",
            f"{location}/{party.document_type}",
            f"{party.document_type} {party.document} is invalid: {result.reason}",
        )


def _check_access_key(check: _Checker, doc: NFeDocument) -> None:
    if doc.access_key is None:
        check.add("warning", "ACCESS_KEY_MISSING", "infNFe/@Id", "infNFe has no Id attribute.")
        return
    try:
        key = parse_access_key(doc.access_key)
    except FiscalInputError as exc:
        check.add("error", "ACCESS_KEY_FORMAT", "infNFe/@Id", str(exc))
        return
    for issue in key.issues:
        check.add("error", "ACCESS_KEY_INVALID", "infNFe/@Id", issue)
    expected = {
        "ide/cUF": (doc.uf_code, key.uf_code),
        "ide/mod": (doc.model, key.model),
        "ide/serie": (doc.series, str(key.series)),
        "ide/nNF": (doc.number, str(key.number)),
        "ide/tpEmis": (doc.emission_type, key.emission_type),
        "ide/cNF": (doc.numeric_code, key.numeric_code),
        "ide/cDV": (doc.check_digit, str(key.check_digit)),
        "emit/CNPJ|CPF": (doc.emitter.document, key.emitter_document),
    }
    for location, (declared, in_key) in expected.items():
        if declared is not None and declared.lstrip("0") != in_key.lstrip("0"):
            check.add(
                "error",
                "ACCESS_KEY_MISMATCH",
                location,
                f"{location} is {declared} but the access key says {in_key}.",
            )


def check_consistency(
    doc: NFeDocument, tolerance: Decimal = DEFAULT_TOLERANCE
) -> ConsistencyReport:
    if not Decimal(0) <= tolerance <= Decimal(1):
        raise FiscalInputError("Tolerance must be between 0 and 1 (BRL).")
    check = _Checker(tolerance)

    _check_access_key(check, doc)
    _check_party(check, doc.emitter, "emit")
    _check_party(check, doc.recipient, "dest")
    for item in doc.items:
        _check_item(check, item)

    computed = _computed_totals(doc)
    declared = doc.totals
    pairs: list[tuple[str, str, Decimal, Decimal]] = [
        ("vProd", "Products", declared.products, computed.products),
        ("vDesc", "Discount", declared.discount, computed.discount),
        ("vFrete", "Freight", declared.freight, computed.freight),
        ("vSeg", "Insurance", declared.insurance, computed.insurance),
        ("vOutro", "Other expenses", declared.other_expenses, computed.other_expenses),
        ("vBC", "ICMS base", declared.icms_base, computed.icms_base),
        ("vICMS", "ICMS", declared.icms, computed.icms),
        ("vICMSDeson", "Desonerated ICMS", declared.icms_desonerated, computed.icms_desonerated),
        ("vBCST", "ICMS ST base", declared.st_base, computed.st_base),
        ("vST", "ICMS ST", declared.st, computed.st),
        ("vIPI", "IPI", declared.ipi, computed.ipi),
        ("vPIS", "PIS", declared.pis, computed.pis),
        ("vCOFINS", "COFINS", declared.cofins, computed.cofins),
        ("vNF", "Invoice total from items", declared.invoice_total, computed.invoice_total),
    ]
    for tag, label, declared_value, computed_value in pairs:
        check.compare(
            f"TOTAL_{tag.upper()}", f"total/ICMSTot/{tag}", label, declared_value, computed_value
        )

    from_declared = _invoice_total(
        products=declared.products,
        discount=declared.discount,
        icms_desonerated=declared.icms_desonerated,
        st=declared.st,
        fcp_st=declared.fcp_st,
        freight=declared.freight,
        insurance=declared.insurance,
        other=declared.other_expenses,
        import_tax=declared.import_tax,
        ipi=declared.ipi,
        ipi_returned=declared.ipi_returned,
    )
    check.compare(
        "TOTAL_VNF_FORMULA",
        "total/ICMSTot/vNF",
        "Invoice total from the declared totals",
        declared.invoice_total,
        from_declared,
    )

    errors = sum(1 for f in check.findings if f.severity == "error")
    return ConsistencyReport(
        access_key=doc.access_key,
        consistent=errors == 0,
        error_count=errors,
        warning_count=len(check.findings) - errors,
        items_checked=len(doc.items),
        tolerance=tolerance,
        findings=check.findings,
        computed_totals=computed,
        scope_note=(
            "Arithmetic and identification checks only. Schema (XSD) validation, the "
            "digital signature, SEFAZ authorization status and tax-rule correctness "
            "(CST/CFOP/rates) are not verified."
        ),
    )
