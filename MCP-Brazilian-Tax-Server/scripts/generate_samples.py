"""Generate the synthetic NF-e samples bundled with the server.

Everything here is fictitious: company names are invented and the CNPJs are generated
from made-up roots with valid check digits (any match with a real registration is
accidental). Item taxes are computed with the project's own engine, so the "valid" sample
is consistent by construction; the "inconsistent" sample plants three known errors.

    uv run python scripts/generate_samples.py          # write the files
    uv run python scripts/generate_samples.py --check  # fail if the files are stale
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

from br_tax_mcp.domain.access_key import build_access_key
from br_tax_mcp.domain.documents import cnpj_check_digits
from br_tax_mcp.domain.rates import bundled_rate_table
from br_tax_mcp.domain.taxes import ItemTaxInput, TaxLine, calculate_item_taxes, money

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "br_tax_mcp" / "data" / "samples"
NS = "http://www.portalfiscal.inf.br/nfe"

EMITTER_CNPJ = "98765432" + "0001" + cnpj_check_digits("987654320001")
RECIPIENT_CNPJ = "56473829" + "0001" + cnpj_check_digits("564738290001")


@dataclass(frozen=True)
class SampleItem:
    code: str
    description: str
    ncm: str
    quantity: Decimal
    unit_price: Decimal
    discount: Decimal = Decimal("0.00")
    freight: Decimal = Decimal("0.00")


ITEMS = (
    SampleItem(
        "FUR-750",
        "Furadeira de impacto 750W (amostra sintética)",
        "84672100",
        Decimal("10.0000"),
        Decimal("289.9000"),
    ),
    SampleItem(
        "PAR-M8",
        "Parafuso sextavado M8 x 40 (amostra sintética)",
        "73181500",
        Decimal("500.0000"),
        Decimal("0.4590"),
        discount=Decimal("9.50"),
    ),
    SampleItem(
        "ALI-08",
        "Alicate universal 8 pol. (amostra sintética)",
        "82032010",
        Decimal("24.0000"),
        Decimal("37.2500"),
        freight=Decimal("45.00"),
    ),
)


def _sub(parent: ET.Element, tag: str, text: str | None = None) -> ET.Element:
    element = ET.SubElement(parent, tag)
    if text is not None:
        element.text = text
    return element


def _fill(parent: ET.Element, tag: str, values: dict[str, str]) -> ET.Element:
    group = _sub(parent, tag)
    for key, value in values.items():
        _sub(group, key, value)
    return group


def _line(lines: list[TaxLine], tax: str) -> TaxLine:
    return next(line for line in lines if line.tax == tax)


def build(*, inconsistent: bool) -> str:  # noqa: PLR0915 - a flat document builder
    table = bundled_rate_table()
    number, series, numeric_code = 4521, 1, "73920184"
    key = build_access_key(
        uf_code=35,
        year=2026,
        month=11,
        cnpj=EMITTER_CNPJ,
        model="55",
        series=series,
        number=number,
        emission_type="1",
        numeric_code=numeric_code,
    )

    root = ET.Element("NFe", xmlns=NS)
    inf = _sub(root, "infNFe")
    inf.set("versao", "4.00")
    inf.set("Id", f"NFe{key}")
    _fill(
        inf,
        "ide",
        {
            "cUF": "35",
            "cNF": numeric_code,
            "natOp": "Venda de produção do estabelecimento",
            "mod": "55",
            "serie": str(series),
            "nNF": str(number),
            "dhEmi": "2026-11-16T10:30:00-03:00",
            "tpNF": "1",
            "idDest": "2",
            "cMunFG": "3509502",
            "tpImp": "1",
            "tpEmis": "1",
            "cDV": key[-1],
            "tpAmb": "2",
            "finNFe": "1",
            "indFinal": "0",
            "indPres": "0",
            "procEmi": "0",
            "verProc": "synthetic-sample-1.0",
        },
    )
    emit = _sub(inf, "emit")
    _sub(emit, "CNPJ", EMITTER_CNPJ)
    _sub(emit, "xNome", "Indústria de Ferramentas Exemplo Sintético Ltda")
    _fill(
        emit,
        "enderEmit",
        {
            "xLgr": "Rua Fictícia",
            "nro": "100",
            "xBairro": "Distrito Exemplo",
            "cMun": "3509502",
            "xMun": "Campinas",
            "UF": "SP",
            "CEP": "13000000",
        },
    )
    _sub(emit, "IE", "000000000000")
    _sub(emit, "CRT", "3")
    dest = _sub(inf, "dest")
    _sub(dest, "CNPJ", RECIPIENT_CNPJ)
    _sub(dest, "xNome", "Comércio Fictício do Nordeste S.A.")
    _fill(
        dest,
        "enderDest",
        {
            "xLgr": "Avenida Inventada",
            "nro": "2000",
            "xBairro": "Bairro Exemplo",
            "cMun": "2611606",
            "xMun": "Recife",
            "UF": "PE",
            "CEP": "50000000",
        },
    )
    _sub(dest, "indIEDest", "1")
    _sub(dest, "IE", "000000000")

    sums = {
        k: Decimal("0.00") for k in ("prod", "desc", "frete", "bc", "icms", "ipi", "pis", "cofins")
    }
    for index, item in enumerate(ITEMS, start=1):
        gross = money(item.quantity * item.unit_price)
        result = calculate_item_taxes(
            ItemTaxInput(
                product_value=gross,
                discount=item.discount,
                freight=item.freight,
                origin_uf="SP",
                destination_uf="PE",
                ncm=item.ncm,
                regime="lucro_real",
            ),
            table,
        )
        icms, ipi = _line(result.taxes, "ICMS"), _line(result.taxes, "IPI")
        pis, cofins = _line(result.taxes, "PIS"), _line(result.taxes, "COFINS")

        unit_price = item.unit_price
        icms_amount = icms.amount
        if inconsistent and index == 1:
            unit_price += Decimal("1.0000")  # planted: vProd no longer equals qCom x vUnCom
        if inconsistent and index == 3:
            icms_amount += Decimal("2.00")  # planted: vICMS no longer equals vBC x pICMS

        det = _sub(inf, "det")
        det.set("nItem", str(index))
        prod = _fill(
            det,
            "prod",
            {
                "cProd": item.code,
                "cEAN": "SEM GTIN",
                "xProd": item.description,
                "NCM": item.ncm,
                "CFOP": "6101",
                "uCom": "UN",
                "qCom": f"{item.quantity}",
                "vUnCom": f"{unit_price}",
                "vProd": f"{gross}",
                "cEANTrib": "SEM GTIN",
                "uTrib": "UN",
                "qTrib": f"{item.quantity}",
                "vUnTrib": f"{unit_price}",
            },
        )
        if item.freight:
            _sub(prod, "vFrete", f"{item.freight}")
        if item.discount:
            _sub(prod, "vDesc", f"{item.discount}")
        _sub(prod, "indTot", "1")

        tax = _sub(det, "imposto")
        _fill(
            _sub(tax, "ICMS"),
            "ICMS00",
            {
                "orig": "0",
                "CST": "00",
                "modBC": "3",
                "vBC": f"{icms.base}",
                "pICMS": f"{icms.rate:.2f}",
                "vICMS": f"{icms_amount}",
            },
        )
        ipi_group = _sub(tax, "IPI")
        _sub(ipi_group, "cEnq", "999")
        _fill(
            ipi_group,
            "IPITrib",
            {
                "CST": "50",
                "vBC": f"{ipi.base}",
                "pIPI": f"{ipi.rate:.2f}",
                "vIPI": f"{ipi.amount}",
            },
        )
        _fill(
            _sub(tax, "PIS"),
            "PISAliq",
            {
                "CST": "01",
                "vBC": f"{pis.base}",
                "pPIS": f"{pis.rate:.2f}",
                "vPIS": f"{pis.amount}",
            },
        )
        _fill(
            _sub(tax, "COFINS"),
            "COFINSAliq",
            {
                "CST": "01",
                "vBC": f"{cofins.base}",
                "pCOFINS": f"{cofins.rate:.2f}",
                "vCOFINS": f"{cofins.amount}",
            },
        )

        sums["prod"] += gross
        sums["desc"] += item.discount
        sums["frete"] += item.freight
        sums["bc"] += icms.base
        sums["icms"] += icms_amount
        sums["ipi"] += ipi.amount
        sums["pis"] += pis.amount
        sums["cofins"] += cofins.amount

    declared_ipi = sums["ipi"] + (Decimal("5.00") if inconsistent else 0)  # planted: vIPI
    v_nf = sums["prod"] - sums["desc"] + sums["frete"] + declared_ipi
    zero = "0.00"
    _fill(
        _sub(inf, "total"),
        "ICMSTot",
        {
            "vBC": f"{sums['bc']}",
            "vICMS": f"{sums['icms']}",
            "vICMSDeson": zero,
            "vFCP": zero,
            "vBCST": zero,
            "vST": zero,
            "vFCPST": zero,
            "vFCPSTRet": zero,
            "vProd": f"{sums['prod']}",
            "vFrete": f"{sums['frete']}",
            "vSeg": zero,
            "vDesc": f"{sums['desc']}",
            "vII": zero,
            "vIPI": f"{declared_ipi}",
            "vIPIDevol": zero,
            "vPIS": f"{sums['pis']}",
            "vCOFINS": f"{sums['cofins']}",
            "vOutro": zero,
            "vNF": f"{v_nf}",
        },
    )
    _fill(inf, "transp", {"modFrete": "0"})
    _sub(inf, "infAdic").append(
        _make_text(
            "infCpl",
            "DOCUMENTO SINTETICO PARA DEMONSTRACAO - SEM VALOR FISCAL. Empresas e CNPJs ficticios.",
        )
    )

    ET.indent(root)
    comment = (
        "<!-- Synthetic NF-e for br-tax-mcp demos. Fictitious companies, generated CNPJs, "
        "homologation environment (tpAmb=2), unsigned. Not a real fiscal document. -->\n"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        + comment
        + ET.tostring(root, encoding="unicode")
        + "\n"
    )


def _make_text(tag: str, text: str) -> ET.Element:
    element = ET.Element(tag)
    element.text = text
    return element


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if files are out of date")
    args = parser.parse_args()
    outputs = {
        OUT_DIR / "nfe-synthetic-valid.xml": build(inconsistent=False),
        OUT_DIR / "nfe-synthetic-inconsistent.xml": build(inconsistent=True),
    }
    stale = [p for p, text in outputs.items() if not p.exists() or p.read_text("utf-8") != text]
    if args.check:
        for path in stale:
            print(f"stale: {path}")
        sys.exit(1 if stale else 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
