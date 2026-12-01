"""NF-e XML (layout 4.00) parsing into typed models.

Security: parsing goes through `defusedxml` with DTDs forbidden, so entity expansion
("billion laughs"), external entities (XXE) and external DTD fetches are rejected before
any element is built. Input size is checked before parsing.

Scope: the fields needed for auditing goods invoices - identification, emitter, recipient,
items with ICMS, IPI, PIS and COFINS, and the ICMSTot totals group. ISSQN, transport,
payment, the new IBS/CBS groups (NT 2025.002) and the signature are not extracted, and the
digital signature is not verified.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Literal
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring
from pydantic import BaseModel, Field

from br_tax_mcp.domain.errors import FiscalInputError

NFE_NAMESPACE = "http://www.portalfiscal.inf.br/nfe"
DEFAULT_MAX_XML_BYTES = 1_000_000
MAX_ITEMS = 990  # layout limit for det/@nItem
ZERO = Decimal("0.00")


class Party(BaseModel):
    document: str | None
    document_type: Literal["CNPJ", "CPF", "foreign", "none"]
    name: str | None
    state_registration: str | None = Field(description="Inscrição Estadual (IE).")
    city: str | None
    uf: str | None
    tax_regime_code: str | None = Field(
        default=None, description="CRT (emitter only): 1 Simples Nacional, 3 regime normal."
    )


class IcmsInfo(BaseModel):
    group: str = Field(description="XML group, e.g. ICMS00 or ICMSSN102.")
    origin: str | None
    cst: str | None = Field(description="CST, or CSOSN for Simples Nacional groups.")
    base: Decimal
    rate: Decimal
    amount: Decimal
    st_base: Decimal
    st_amount: Decimal
    desonerated_amount: Decimal


class IpiInfo(BaseModel):
    group: str = Field(description="IPITrib (taxed) or IPINT (not taxed).")
    cst: str | None
    base: Decimal
    rate: Decimal
    amount: Decimal


class ContributionInfo(BaseModel):
    """PIS or COFINS."""

    group: str = Field(description="e.g. PISAliq, PISNT, COFINSAliq.")
    cst: str | None
    base: Decimal
    rate: Decimal
    amount: Decimal


class Item(BaseModel):
    number: int
    code: str | None
    description: str | None
    ncm: str | None
    cfop: str | None
    unit: str | None
    quantity: Decimal
    unit_price: Decimal
    gross_value: Decimal = Field(description="vProd.")
    discount: Decimal
    freight: Decimal
    insurance: Decimal
    other_expenses: Decimal
    icms: IcmsInfo | None
    ipi: IpiInfo | None
    pis: ContributionInfo | None
    cofins: ContributionInfo | None


class Totals(BaseModel):
    """Declared totals from total/ICMSTot."""

    icms_base: Decimal
    icms: Decimal
    icms_desonerated: Decimal
    fcp: Decimal
    st_base: Decimal
    st: Decimal
    fcp_st: Decimal
    products: Decimal
    freight: Decimal
    insurance: Decimal
    discount: Decimal
    import_tax: Decimal
    ipi: Decimal
    ipi_returned: Decimal
    pis: Decimal
    cofins: Decimal
    other_expenses: Decimal
    invoice_total: Decimal = Field(description="vNF.")
    approximate_tax_total: Decimal | None = Field(description="vTotTrib, when declared.")


class NFeDocument(BaseModel):
    access_key: str | None = Field(description="From infNFe/@Id without the 'NFe' prefix.")
    layout_version: str | None
    authorized: bool = Field(description="True when an nfeProc with protNFe status 100 wraps it.")
    uf_code: str | None
    numeric_code: str | None
    check_digit: str | None
    operation_nature: str | None
    model: str | None
    series: str | None
    number: str | None
    issued_at: str | None
    operation_type: str | None = Field(description="tpNF: 0 entrada, 1 saída.")
    emission_type: str | None
    emitter: Party
    recipient: Party | None
    items: list[Item]
    totals: Totals


def _strip_namespaces(root: Element) -> None:
    for element in root.iter():
        if isinstance(element.tag, str) and element.tag.startswith("{"):
            element.tag = element.tag.split("}", 1)[1]


def _text(parent: Element | None, path: str) -> str | None:
    if parent is None:
        return None
    node = parent.find(path)
    if node is None or node.text is None:
        return None
    return node.text.strip() or None


def _decimal(parent: Element | None, path: str, *, where: str) -> Decimal:
    value = _text(parent, path)
    if value is None:
        return ZERO
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise FiscalInputError(f"{where}/{path} is not a decimal number: {value!r}.") from None
    if not number.is_finite():
        raise FiscalInputError(f"{where}/{path} is not a finite number: {value!r}.")
    return number


def parse_xml_safely(xml: str, *, max_bytes: int = DEFAULT_MAX_XML_BYTES) -> Element:
    size = len(xml.encode("utf-8"))
    if size > max_bytes:
        raise FiscalInputError(
            f"XML is {size} bytes, above the {max_bytes}-byte limit. Send one NF-e at a time."
        )
    if not xml.strip():
        raise FiscalInputError("XML is empty.")
    try:
        root: Element = fromstring(xml, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise FiscalInputError(
            f"XML rejected for security reasons ({type(exc).__name__}): DTDs, entity "
            "declarations and external references are not allowed in NF-e documents."
        ) from None
    except ParseError as exc:
        raise FiscalInputError(f"XML is not well-formed: {exc}.") from None
    _strip_namespaces(root)
    return root


def _party(node: Element | None, address_tag: str) -> Party | None:
    if node is None:
        return None
    document_type: Literal["CNPJ", "CPF", "foreign", "none"] = "none"
    document = None
    for tag, kind in (("CNPJ", "CNPJ"), ("CPF", "CPF"), ("idEstrangeiro", "foreign")):
        value = _text(node, tag)
        if value is not None:
            document, document_type = value, kind  # type: ignore[assignment]
            break
    address = node.find(address_tag)
    return Party(
        document=document,
        document_type=document_type,
        name=_text(node, "xNome"),
        state_registration=_text(node, "IE"),
        city=_text(address, "xMun"),
        uf=_text(address, "UF"),
        tax_regime_code=_text(node, "CRT"),
    )


def _first_child(node: Element | None) -> Element | None:
    if node is None:
        return None
    return next(iter(node), None)


def _icms(tax: Element | None, where: str) -> IcmsInfo | None:
    group = _first_child(tax.find("ICMS") if tax is not None else None)
    if group is None:
        return None
    w = f"{where}/ICMS/{group.tag}"
    return IcmsInfo(
        group=group.tag,
        origin=_text(group, "orig"),
        cst=_text(group, "CST") or _text(group, "CSOSN"),
        base=_decimal(group, "vBC", where=w),
        rate=_decimal(group, "pICMS", where=w),
        amount=_decimal(group, "vICMS", where=w),
        st_base=_decimal(group, "vBCST", where=w),
        st_amount=_decimal(group, "vICMSST", where=w),
        desonerated_amount=_decimal(group, "vICMSDeson", where=w),
    )


def _ipi(tax: Element | None, where: str) -> IpiInfo | None:
    ipi = tax.find("IPI") if tax is not None else None
    if ipi is None:
        return None
    group = ipi.find("IPITrib")
    if group is None:
        group = ipi.find("IPINT")
    if group is None:
        return None
    w = f"{where}/IPI/{group.tag}"
    return IpiInfo(
        group=group.tag,
        cst=_text(group, "CST"),
        base=_decimal(group, "vBC", where=w),
        rate=_decimal(group, "pIPI", where=w),
        amount=_decimal(group, "vIPI", where=w),
    )


def _contribution(tax: Element | None, name: str, where: str) -> ContributionInfo | None:
    group = _first_child(tax.find(name) if tax is not None else None)
    if group is None:
        return None
    w = f"{where}/{name}/{group.tag}"
    return ContributionInfo(
        group=group.tag,
        cst=_text(group, "CST"),
        base=_decimal(group, "vBC", where=w),
        rate=_decimal(group, f"p{name}", where=w),
        amount=_decimal(group, f"v{name}", where=w),
    )


def _item(det: Element) -> Item:
    raw_number = det.get("nItem", "0")
    where = f"det[nItem={raw_number}]"
    try:
        number = int(raw_number)
    except ValueError:
        raise FiscalInputError(f"{where} has a non-numeric nItem.") from None
    prod = det.find("prod")
    if prod is None:
        raise FiscalInputError(f"{where} has no <prod> element.")
    tax = det.find("imposto")
    pw = f"{where}/prod"
    return Item(
        number=number,
        code=_text(prod, "cProd"),
        description=_text(prod, "xProd"),
        ncm=_text(prod, "NCM"),
        cfop=_text(prod, "CFOP"),
        unit=_text(prod, "uCom"),
        quantity=_decimal(prod, "qCom", where=pw),
        unit_price=_decimal(prod, "vUnCom", where=pw),
        gross_value=_decimal(prod, "vProd", where=pw),
        discount=_decimal(prod, "vDesc", where=pw),
        freight=_decimal(prod, "vFrete", where=pw),
        insurance=_decimal(prod, "vSeg", where=pw),
        other_expenses=_decimal(prod, "vOutro", where=pw),
        icms=_icms(tax, where),
        ipi=_ipi(tax, where),
        pis=_contribution(tax, "PIS", where),
        cofins=_contribution(tax, "COFINS", where),
    )


def _totals(inf: Element) -> Totals:
    tot = inf.find("total/ICMSTot")
    if tot is None:
        raise FiscalInputError("NF-e has no total/ICMSTot group.")
    w = "total/ICMSTot"

    def d(tag: str) -> Decimal:
        return _decimal(tot, tag, where=w)

    return Totals(
        icms_base=d("vBC"),
        icms=d("vICMS"),
        icms_desonerated=d("vICMSDeson"),
        fcp=d("vFCP"),
        st_base=d("vBCST"),
        st=d("vST"),
        fcp_st=d("vFCPST"),
        products=d("vProd"),
        freight=d("vFrete"),
        insurance=d("vSeg"),
        discount=d("vDesc"),
        import_tax=d("vII"),
        ipi=d("vIPI"),
        ipi_returned=d("vIPIDevol"),
        pis=d("vPIS"),
        cofins=d("vCOFINS"),
        other_expenses=d("vOutro"),
        invoice_total=d("vNF"),
        approximate_tax_total=d("vTotTrib") if _text(tot, "vTotTrib") else None,
    )


def parse_nfe(xml: str, *, max_bytes: int = DEFAULT_MAX_XML_BYTES) -> NFeDocument:
    """Parse an NF-e (`<NFe>` or an authorized `<nfeProc>`) into an `NFeDocument`."""
    root = parse_xml_safely(xml, max_bytes=max_bytes)
    if root.tag == "nfeProc":
        nfe = root.find("NFe")
    elif root.tag == "NFe":
        nfe = root
    else:
        raise FiscalInputError(
            f"Root element is <{root.tag}>; expected <NFe> or <nfeProc> "
            f"(namespace {NFE_NAMESPACE})."
        )
    inf = nfe.find("infNFe") if nfe is not None else None
    if inf is None:
        raise FiscalInputError("No <infNFe> element found.")

    ide = inf.find("ide")
    emitter = _party(inf.find("emit"), "enderEmit")
    if emitter is None:
        raise FiscalInputError("NF-e has no <emit> (emitter) group.")
    dets = inf.findall("det")
    if not dets:
        raise FiscalInputError("NF-e has no <det> items.")
    if len(dets) > MAX_ITEMS:
        raise FiscalInputError(f"NF-e has {len(dets)} items; the layout allows {MAX_ITEMS}.")

    element_id = inf.get("Id")
    status = _text(root, "protNFe/infProt/cStat") if root.tag == "nfeProc" else None
    return NFeDocument(
        access_key=element_id.removeprefix("NFe") if element_id else None,
        layout_version=inf.get("versao"),
        authorized=status == "100",
        uf_code=_text(ide, "cUF"),
        numeric_code=_text(ide, "cNF"),
        check_digit=_text(ide, "cDV"),
        operation_nature=_text(ide, "natOp"),
        model=_text(ide, "mod"),
        series=_text(ide, "serie"),
        number=_text(ide, "nNF"),
        issued_at=_text(ide, "dhEmi"),
        operation_type=_text(ide, "tpNF"),
        emission_type=_text(ide, "tpEmis"),
        emitter=emitter,
        recipient=_party(inf.find("dest"), "enderDest"),
        items=[_item(det) for det in dets],
        totals=_totals(inf),
    )
