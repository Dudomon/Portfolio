from __future__ import annotations

from decimal import Decimal

import pytest

from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.nfe_xml import parse_nfe


def test_parses_synthetic_sample(valid_xml: str) -> None:
    doc = parse_nfe(valid_xml)
    assert doc.layout_version == "4.00"
    assert doc.access_key is not None
    assert len(doc.access_key) == 44
    assert doc.model == "55"
    assert doc.number == "4521"
    assert not doc.authorized
    assert doc.emitter.document_type == "CNPJ"
    assert doc.emitter.uf == "SP"
    assert doc.emitter.tax_regime_code == "3"
    assert doc.recipient is not None
    assert doc.recipient.uf == "PE"
    assert [i.number for i in doc.items] == [1, 2, 3]

    drill = doc.items[0]
    assert drill.ncm == "84672100"
    assert drill.gross_value == Decimal("2899.00")
    assert drill.icms is not None
    assert drill.icms.group == "ICMS00"
    assert drill.icms.rate == Decimal("7.00")
    assert drill.ipi is not None
    assert drill.ipi.group == "IPITrib"
    assert drill.pis is not None
    assert drill.pis.group == "PISAliq"
    assert doc.items[1].discount == Decimal("9.50")
    assert doc.items[2].freight == Decimal("45.00")
    assert doc.totals.invoice_total == Decimal("4318.48")


def test_works_without_namespace() -> None:
    xml = (
        "<NFe><infNFe Id='NFe1' versao='4.00'><emit><CNPJ>11222333000181</CNPJ></emit>"
        "<det nItem='1'><prod><qCom>1</qCom><vUnCom>10</vUnCom><vProd>10.00</vProd></prod>"
        "</det><total><ICMSTot><vProd>10.00</vProd><vNF>10.00</vNF></ICMSTot></total>"
        "</infNFe></NFe>"
    )
    doc = parse_nfe(xml)
    assert doc.items[0].icms is None
    assert doc.totals.products == Decimal("10.00")


XXE = """<?xml version="1.0"?>
<!DOCTYPE NFe [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<NFe><infNFe><emit><xNome>&xxe;</xNome></emit></infNFe></NFe>"""

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;">]>
<NFe>&lol2;</NFe>"""

PLAIN_DTD = """<?xml version="1.0"?><!DOCTYPE NFe SYSTEM "http://example.invalid/nfe.dtd"><NFe/>"""


@pytest.mark.parametrize("payload", [XXE, BILLION_LAUGHS, PLAIN_DTD])
def test_rejects_dtd_and_entities(payload: str) -> None:
    with pytest.raises(FiscalInputError, match="security reasons"):
        parse_nfe(payload)


def test_size_limit_is_checked_before_parsing(valid_xml: str) -> None:
    with pytest.raises(FiscalInputError, match="byte limit"):
        parse_nfe(valid_xml, max_bytes=1_000)


@pytest.mark.parametrize(
    ("xml", "fragment"),
    [
        ("", "empty"),
        ("<NFe><infNFe>", "not well-formed"),
        ("<CTe/>", "expected <NFe> or <nfeProc>"),
        ("<NFe/>", "No <infNFe>"),
        ("<NFe><infNFe/></NFe>", "no <emit>"),
        ("<NFe><infNFe><emit/></infNFe></NFe>", "no <det>"),
        (
            "<NFe><infNFe><emit/><det nItem='1'><prod><vProd>abc</vProd></prod></det>"
            "</infNFe></NFe>",
            "det[nItem=1]/prod/vProd is not a decimal",
        ),
        ("<NFe><infNFe><emit/><det nItem='1'><prod/></det></infNFe></NFe>", "no total/ICMSTot"),
    ],
)
def test_actionable_errors(xml: str, fragment: str) -> None:
    with pytest.raises(FiscalInputError) as excinfo:
        parse_nfe(xml)
    assert fragment in str(excinfo.value)


def test_nfeproc_wrapper_marks_authorized(valid_xml: str) -> None:
    body = valid_xml.split("-->", 1)[1].strip()
    wrapped = (
        '<nfeProc xmlns="http://www.portalfiscal.inf.br/nfe" versao="4.00">'
        + body
        + "<protNFe><infProt><cStat>100</cStat></infProt></protNFe></nfeProc>"
    )
    assert parse_nfe(wrapped).authorized
