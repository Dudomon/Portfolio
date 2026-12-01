from __future__ import annotations

from decimal import Decimal

import pytest

from br_tax_mcp.domain.consistency import check_consistency
from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.nfe_xml import parse_nfe


def test_valid_sample_is_consistent(valid_xml: str) -> None:
    report = check_consistency(parse_nfe(valid_xml))
    assert report.consistent
    assert report.findings == []
    assert report.items_checked == 3
    assert report.computed_totals.invoice_total == Decimal("4318.48")


def test_planted_errors_are_found(inconsistent_xml: str) -> None:
    report = check_consistency(parse_nfe(inconsistent_xml))
    assert not report.consistent
    codes = {(f.code, f.location) for f in report.findings}
    assert codes == {
        ("ITEM_GROSS_VALUE", "det[nItem=1]/prod/vProd"),
        ("ITEM_ICMS", "det[nItem=3]/imposto/ICMS/ICMS00"),
        ("TOTAL_VIPI", "total/ICMSTot/vIPI"),
        ("TOTAL_VNF", "total/ICMSTot/vNF"),  # the vIPI error carries into vNF
    }
    ipi = next(f for f in report.findings if f.code == "TOTAL_VIPI")
    assert ipi.declared == "265.48"
    assert ipi.computed == "260.48"


def test_tolerance(valid_xml: str) -> None:
    off_by_half = valid_xml.replace("<vNF>4318.48</vNF>", "<vNF>4318.98</vNF>")
    strict = check_consistency(parse_nfe(off_by_half))
    assert {f.code for f in strict.findings} == {"TOTAL_VNF", "TOTAL_VNF_FORMULA"}
    assert check_consistency(parse_nfe(off_by_half), tolerance=Decimal("0.50")).consistent
    with pytest.raises(FiscalInputError, match="between 0 and 1"):
        check_consistency(parse_nfe(valid_xml), tolerance=Decimal("2"))


def test_access_key_mismatch_and_invalid_documents(valid_xml: str) -> None:
    tampered = valid_xml.replace("<nNF>4521</nNF>", "<nNF>4522</nNF>").replace(
        "<CNPJ>56473829000166</CNPJ>", "<CNPJ>56473829000167</CNPJ>"
    )
    report = check_consistency(parse_nfe(tampered))
    by_code = {f.code: f for f in report.findings}
    assert by_code["ACCESS_KEY_MISMATCH"].location == "ide/nNF"
    assert "DEST_DOCUMENT" in by_code
    assert not report.consistent
